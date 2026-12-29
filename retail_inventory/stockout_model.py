"""A trained model for one question: "if we place THIS order today (or none), will a sale be lost in the planning window?"

The decision tool uses it for the risk check (the chance of running out) instead of the simulation's own estimate.

Why: the M5 data has real sales AFTER the cutoff day (days 1914-1941), so every series has a real outcome we can score against.
On items the models never saw, the simulation was too optimistic (it said 51% on average, the real rate was 59%); a trained model was better
calibrated. See docs/STOCKOUT_MODEL.md.

How it learns: for every training series we build several hypothetical orders (none, and orders of 0.25x to 3x the window's usual sales, standard or
fast delivery, with 4 to 14 days between orders) and check what REALLY happened to the stock with the real sales that followed. The model sees only facts
known on the cutoff day: stock, order size, recent sales, sales variability, supplier, window. Stock levels are synthetic; sales are real.
"""
import hashlib
import json
import threading
import math
import zlib

import numpy as np
import pandas as pd

from . import config, supplier_terms
from .tools import forecast as demand

REVIEW_DAYS = 7
REVIEW_RANGE = (4, 14)               # the model was trained for 4 to 14 days between orders (windows up to 28 days: all the real future we have)
MIN_HISTORY = 112
K_LEVELS = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3)       # order size as a multiple of the window's usual sales
SCORED_K = (0, 0.5, 1, 2)
MODEL_FILE = config.PROCESSED_DIR / 'stockout_model.json'
SCORES_FILE = config.PROCESSED_DIR / 'stockout_backtest.csv'

BASE_FEATURES = ['cover7', 'cover28', 'cover91', 'log_cover28', 'log_position', 'log_demand_window', 'log_trend', 'cv28', 'zero_share91', 'window_days',
                 'lead_mean', 'lead_std', 'on_time', 'has_on_order', 'on_order_share', 'is_foods', 'is_hobbies']
ORDER_FEATURES = ['order_cover', 'total_cover', 'log_total_cover', 'expedite', 'eff_lead', 'arrival_frac']
FEATURES = BASE_FEATURES + ORDER_FEATURES
SIM_NAME = 'simulation (2,000 imagined futures)'
LOGISTIC_NAME = 'trained: logistic regression'
BOOST_NAME = 'trained: gradient boosting'
MONOTONE = {'order_cover': -1, 'total_cover': -1, 'log_total_cover': -1, 'expedite': -1, 'eff_lead': 1, 'arrival_frac': 1,
            'cover7': -1, 'cover28': -1, 'cover91': -1, 'log_cover28': -1, 'log_position': -1, 'log_demand_window': 1, 'lead_mean': 1, 'lead_std': 1, 'on_time': -1}


# ---------- the real outcome

def realized_stockout(future, on_hand, on_order, arrives, window, extra_qty=None, extra_arrives=None):
    """The real outcome. future: (n, days) real sales after the cutoff. A stockout means that on some day of the window the cumulative real
    sales beat the stock by at least one unit. Stock = on hand, plus the order already on its way once it has arrived, plus (optionally) a new order
    of extra_qty units that arrives on day extra_arrives."""
    days = np.arange(1, future.shape[1] + 1)[None, :]
    cumulative = np.cumsum(future, axis=1)
    arrived = (days >= np.maximum(arrives, 1)[:, None]) & (on_order > 0)[:, None]
    stock = on_hand[:, None] + on_order[:, None] * arrived
    if extra_qty is not None:
        stock = stock + np.asarray(extra_qty, float)[:, None] * (days >= np.asarray(extra_arrives)[:, None])
    lost = (cumulative - stock >= 1) & (days <= window[:, None])
    return lost.any(axis=1)


def sample_delivery_days(rng, lead_mean, lead_std, on_time, expedite):
    """A real-looking delivery time for an order placed today: the supplier's usual spread, sometimes 5 days late; fast delivery halves it."""
    from .tools.decision import LATE_DAYS
    lead = np.maximum(1, np.round(rng.normal(lead_mean, lead_std))).astype(int) + np.where(rng.random(len(lead_mean)) > on_time, LATE_DAYS, 0)
    return np.maximum(1, np.ceil(lead / 2)).astype(int) if expedite else lead


# ---------- features

def make_features(history, on_hand, on_order, arrives, lead_mean, lead_std, on_time, window, category):
    """The numbers describing the situation today (no order yet). history: (n, days) real sales up to the cutoff, at least the last 91 days."""
    m7, m28, m91 = history[:, -7:].mean(1), history[:, -28:].mean(1), history[:, -91:].mean(1)
    position = on_hand + on_order

    def cover(m):                    # stock relative to what the window needs at that sales rate (6 = plenty)
        return np.clip(position / np.maximum(m * window, 0.5), 0, 6)

    f = pd.DataFrame({
        'cover7': cover(m7), 'cover28': cover(m28), 'cover91': cover(m91),
        'log_cover28': np.clip(np.log(position / np.maximum(m28 * window, 0.5) + 0.05), -3, 3),
        'log_position': np.log1p(position), 'log_demand_window': np.log1p(m28 * window),
        'log_trend': np.log(np.clip((m28 + 0.05) / (m91 + 0.05), 0.25, 4.0)),
        'cv28': np.clip(history[:, -28:].std(1) / (m28 + 0.05), 0, 6), 'zero_share91': (history[:, -91:] == 0).mean(1),
        'window_days': window, 'lead_mean': lead_mean, 'lead_std': lead_std, 'on_time': on_time,
        'has_on_order': (on_order > 0).astype(float), 'on_order_share': np.clip(on_order / np.maximum(position, 1), 0, 1),
        'is_foods': (np.asarray(category) == 'FOODS').astype(float), 'is_hobbies': (np.asarray(category) == 'HOBBIES').astype(float),
    })
    return f[BASE_FEATURES]


def add_order(base, qty, expedite):
    """Add the facts about the order being considered: its size relative to the window's usual sales, and how early it arrives."""
    out = base.copy()
    demand_window = np.maximum(np.expm1(base['log_demand_window'].to_numpy()), 0.5)
    position = np.expm1(base['log_position'].to_numpy())
    qty = np.broadcast_to(np.asarray(qty, float), len(base))
    expedite = np.broadcast_to(np.asarray(expedite, float), len(base))
    lead = base['lead_mean'].to_numpy()
    eff_lead = np.where(expedite > 0, np.maximum(1, np.ceil(lead / 2)), lead)
    out['order_cover'] = np.clip(qty / demand_window, 0, 6)
    out['total_cover'] = np.clip((position + qty) / demand_window, 0, 6)
    out['log_total_cover'] = np.clip(np.log((position + qty) / demand_window + 0.05), -3, 3)
    out['expedite'] = expedite
    out['eff_lead'] = eff_lead
    out['arrival_frac'] = np.clip(eff_lead / np.maximum(base['window_days'].to_numpy(), 1), 0, 2)
    return out[FEATURES]


# ---------- the data

def load_arrays(cutoff=None):
    """Everything per series that had at least 112 days of history on the cutoff day, as arrays (last 91 days of sales, the real next 28 days, stock, supplier).
    cutoff: an earlier date can be asked for (time validation). Stock only exists for the default date, so for another date it is scaled by how the
    series' sales differed then, keeping the same days of cover. That is an assumption about made-up stock, not data."""
    data = demand._load()
    cutoff = demand.DEFAULT_CUTOFF if cutoff is None else cutoff
    inventory = pd.read_csv(config.SYNTHETIC_DIR / 'inventory_snapshot.csv')
    suppliers = pd.read_csv(config.SYNTHETIC_DIR / 'suppliers.csv').set_index('supplier_id')
    inventory['key'] = inventory['item_id'] + '_' + inventory['store_id']
    inventory = inventory[inventory['key'].isin(data['row_of_key'])].reset_index(drop=True)
    rows = np.array([data['row_of_key'][k] for k in inventory['key']])
    keep = data['first_sale'][rows] <= cutoff - MIN_HISTORY
    inventory, rows = inventory[keep].reset_index(drop=True), rows[keep]
    sup = suppliers.loc[inventory['supplier_id']]
    wait = np.array([supplier_terms.ship_wait_days(supplier_terms.terms(s)['order_every_days'], cutoff) for s in inventory['supplier_id']])
    on_hand, on_order = inventory['on_hand'].to_numpy(float), inventory['on_order_units'].to_numpy(float)
    if cutoff != demand.DEFAULT_CUTOFF:
        base = demand.DEFAULT_CUTOFF
        ratio = (data['values'][rows, cutoff - 28:cutoff].mean(1) + 0.05) / (data['values'][rows, base - 28:base].mean(1) + 0.05)
        on_hand, on_order = np.round(on_hand * ratio), np.round(on_order * ratio)
    return {'ids': inventory[['item_id', 'store_id']], 'category': inventory['cat_id'].to_numpy(),
            'history': data['values'][rows, cutoff - 91:cutoff].astype(float), 'future': data['values'][rows, cutoff:cutoff + demand.HORIZON].astype(float),
            'on_hand': on_hand, 'on_order': on_order,
            'arrives': inventory['on_order_arrives_in_days'].to_numpy(), 'lead_mean': sup['mean_lead_time_days'].to_numpy() + wait,
            'lead_std': sup['lead_time_std_days'].to_numpy(), 'on_time': sup['on_time_rate'].to_numpy()}


def subset(arrays, mask):
    return {k: (v.iloc[mask].reset_index(drop=True) if isinstance(v, pd.DataFrame) else v[mask]) for k, v in arrays.items()}


def window_for(lead_mean, review_days):
    return np.minimum(demand.HORIZON, np.ceil(lead_mean) + review_days).astype(int)


def base_features(a, window):
    return make_features(a['history'], a['on_hand'], a['on_order'], a['arrives'], a['lead_mean'], a['lead_std'], a['on_time'], window, a['category'])


def build_table(review_days=REVIEW_DAYS):
    """No-order table, one row per series: features, real outcome and ids (used for base rates and quick checks)."""
    a = load_arrays()
    window = window_for(a['lead_mean'], review_days)
    X = add_order(base_features(a, window), 0.0, 0)
    table = pd.concat([a['ids'], X], axis=1)
    table['stockout'] = realized_stockout(a['future'], a['on_hand'], a['on_order'], a['arrives'], window).astype(int)
    return table


def is_test_item(item_id):
    """About 10% of items are held out for scoring, chosen by a fixed hash so the split never changes."""
    return zlib.crc32(item_id.encode()) % 10 == 0


def hypothetical_orders(a, k, expedite, rng, review_days=None):
    """For every series: the situation if we ordered k x the window's usual sales (fast or standard delivery), the real outcome, and the order size.
    review_days None = a random 4 to 14 per series (training); a number = that value for all (scoring)."""
    n = len(a['on_hand'])
    rd = rng.integers(REVIEW_RANGE[0], REVIEW_RANGE[1] + 1, size=n) if review_days is None else np.full(n, review_days)
    window = window_for(a['lead_mean'], rd)
    base = base_features(a, window)
    qty = k * np.maximum(np.expm1(base['log_demand_window'].to_numpy()), 0.5)
    arrival = sample_delivery_days(rng, a['lead_mean'], a['lead_std'], a['on_time'], expedite)
    label = realized_stockout(a['future'], a['on_hand'], a['on_order'], a['arrives'], window, qty, arrival)
    return add_order(base, qty, expedite), label.astype(int), qty


def build_training(a, seed=1):
    """Training rows: every series x every order size x (standard, fast), each with its real outcome."""
    rng = np.random.default_rng(seed)
    parts, labels = [], []
    for k in K_LEVELS:
        for expedite in ((0,) if k == 0 else (0, 1)):
            X, y, _ = hypothetical_orders(a, k, expedite, rng)
            parts.append(X)
            labels.append(y)
    return pd.concat(parts, ignore_index=True), np.concatenate(labels)


# ---------- models: a plain logistic regression (saved as numbers, no extra library) and, for comparison, gradient boosting

def fit_logistic(X, y, ridge=1.0, iterations=40):
    """Logistic regression on standardized features with a small ridge penalty (Newton steps). Returns a dict that can be saved as JSON."""
    mean, std = X.mean(), X.std().replace(0, 1.0)
    Z = np.column_stack([np.ones(len(X)), ((X - mean) / std).to_numpy()])
    y = np.asarray(y, float)
    beta = np.zeros(Z.shape[1])
    penalty = np.eye(Z.shape[1]) * ridge
    penalty[0, 0] = 0.0                                    # the intercept is not penalized
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ beta, -30, 30)))
        gradient = Z.T @ (y - p) - penalty @ beta
        hessian = Z.T @ (Z * (p * (1 - p))[:, None]) + penalty + 1e-9 * np.eye(Z.shape[1])
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.abs(step).max() < 1e-7:
            break
    return {'features': list(X.columns), 'mean': mean.to_dict(), 'std': std.to_dict(), 'intercept': float(beta[0]), 'coef': beta[1:].tolist(),
            'trained_rows': int(len(y)), 'review_range': list(REVIEW_RANGE)}


def predict_logistic(model, X):
    names = model['features']
    Z = (X[names].to_numpy() - np.array([model['mean'][n] for n in names])) / np.array([model['std'][n] for n in names])
    return 1.0 / (1.0 + np.exp(-np.clip(model['intercept'] + Z @ np.asarray(model['coef']), -30, 30)))


def fit_boosting(X, y, rounds=250):
    """Gradient boosting (LightGBM). Monotone constraints build in common sense: a bigger order, or an earlier delivery, can never raise the predicted risk.
    (They cost nothing in accuracy: the Brier score is 0.153 with or without them.)"""
    import lightgbm as lgb
    params = {'objective': 'binary', 'learning_rate': 0.05, 'num_leaves': 31, 'min_data_in_leaf': 100, 'feature_fraction': 0.8,
              'bagging_fraction': 0.8, 'bagging_freq': 1, 'lambda_l2': 5.0, 'verbose': -1, 'seed': 1,
              'monotone_constraints': [MONOTONE.get(f, 0) for f in X.columns]}
    return lgb.train(params, lgb.Dataset(X, label=np.asarray(y)), num_boost_round=rounds)


_BOOSTERS = {}
_lock = threading.Lock()          # the API answers in several threads


# ---------- calibration: turn a model score into a probability that matches how often it really happens

def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(p, y):
    """Platt scaling: a logistic regression on the model's log-odds."""
    model = fit_logistic(pd.DataFrame({'logit': _logit(p)}), y, ridge=1e-3)
    return {'method': 'platt', 'intercept': model['intercept'], 'coef': model['coef'][0], 'mean': model['mean']['logit'], 'std': model['std']['logit']}


def fit_isotonic(p, y, knots=200):
    """Isotonic regression (pool adjacent violators): the best never-decreasing map from score to observed rate."""
    order = np.argsort(p, kind='stable')
    x, t = np.asarray(p, float)[order], np.asarray(y, float)[order]
    size = max(1, len(x) // knots)                            # average small groups first, then merge the ones that go down
    groups = [[x[i:i + size].mean(), t[i:i + size].mean(), len(t[i:i + size])] for i in range(0, len(x), size)]
    merged = []
    for g in groups:
        merged.append(g)
        while len(merged) > 1 and merged[-2][1] >= merged[-1][1]:
            b, a = merged.pop(), merged.pop()
            n = a[2] + b[2]
            merged.append([(a[0] * a[2] + b[0] * b[2]) / n, (a[1] * a[2] + b[1] * b[2]) / n, n])
    return {'method': 'isotonic', 'x': [float(g[0]) for g in merged], 'y': [float(g[1]) for g in merged]}


def calibrate(calibrator, p):
    if not calibrator:
        return np.asarray(p, float)
    if calibrator['method'] == 'isotonic':
        return np.interp(p, calibrator['x'], calibrator['y'])
    z = (_logit(p) - calibrator['mean']) / calibrator['std']
    return 1.0 / (1.0 + np.exp(-(calibrator['intercept'] + calibrator['coef'] * z)))


def average_precision(y, p):
    """Area under the precision-recall curve (higher is better; guessing gives the stockout rate itself)."""
    order = np.argsort(-np.asarray(p, float), kind='stable')
    y, p = np.asarray(y, float)[order], np.asarray(p, float)[order]
    if y.sum() == 0:
        return float('nan')
    last = np.r_[p[1:] != p[:-1], True]                     # equal scores are one step
    hits, seen = np.cumsum(y)[last], np.arange(1, len(y) + 1)[last]
    recall = hits / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * hits / seen))


def precision_recall(y, p, thresholds=(0.2, 0.35, 0.5, 0.65, 0.8)):
    """At each warning threshold: how many warnings were right (precision) and how many stockouts were caught (recall)."""
    y, p = np.asarray(y) == 1, np.asarray(p, float)
    return [{'threshold': t, 'warned': int((p >= t).sum()), 'precision': float(y[p >= t].mean()) if (p >= t).any() else None,
             'recall': float((p >= t)[y].mean()) if y.any() else None} for t in thresholds]


def predict_model(model, X):
    """Chance of a stockout from a saved model: the boosting model (kind 'lightgbm') or a logistic one (coefficients)."""
    if model.get('kind') != 'lightgbm':
        return predict_logistic(model, X)
    return calibrate(model.get('calibrator'), _booster(model).predict(X[model['features']]))


def _booster(model):
    import lightgbm as lgb
    key = hashlib.sha1(model['model_string'].encode()).hexdigest()
    with _lock:
        if key not in _BOOSTERS:
            _BOOSTERS[key] = lgb.Booster(model_str=model['model_string'])
        return _BOOSTERS[key]


# ---------- scoring

def auc(y, p):
    """Chance that a random stockout got a higher predicted risk than a random non-stockout (0.5 = guessing, 1 = perfect)."""
    from scipy.stats import rankdata
    y, p = np.asarray(y), np.asarray(p)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def scores(y, p):
    """Brier score (mean squared error of the probability, lower is better), log loss, AUC and accuracy at 50%."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {'brier': float(np.mean((p - y) ** 2)), 'log_loss': float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            'auc': auc(y, p), 'pr_auc': average_precision(y, p), 'accuracy_at_50': float(np.mean((p >= 0.5) == (y == 1))), 'mean_predicted': float(p.mean()), 'actual_rate': float(y.mean())}


def calibration(y, p, edges=(0, 0.2, 0.4, 0.6, 0.8, 1.0001)):
    """When a model says X%, how often does the stockout really happen?"""
    y, p = np.asarray(y, float), np.asarray(p, float)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            out.append({'predicted_range': f'{lo:.0%}-{min(hi, 1):.0%}', 'series': int(m.sum()), 'mean_predicted': float(p[m].mean()), 'actually_stocked_out': float(y[m].mean())})
    return pd.DataFrame(out)


# ---------- using the saved model inside the decision

_MODEL = {}


def load_model():
    """The saved model (re-read when the file changes). None when it has not been trained yet."""
    if not MODEL_FILE.exists():
        return None
    stamp = (str(MODEL_FILE), MODEL_FILE.stat().st_mtime)
    with _lock:
        if _MODEL.get('stamp') != stamp:
            _MODEL.update(stamp=stamp, model=json.loads(MODEL_FILE.read_text()))
        return _MODEL['model']


def option_probabilities(item_id, store_id, inv, y, review_days, options, model=None):
    """Trained chance of a stockout for each (quantity, expedite) option. Returns (list of probabilities, None) or (None, reason it cannot be used).
    The answers are made consistent: a bigger order never has a higher risk, and fast delivery never has a higher risk than standard for the same quantity."""
    model = model or load_model()
    if model is None:
        return None, 'the trained stockout model has not been built yet (python main.py stockout-backtest)'
    low, high = model.get('review_range', list(REVIEW_RANGE))
    if not (low <= review_days <= high):
        return None, f'the trained model covers {low} to {high} days between orders, not {review_days}'
    if y is None or len(y) < MIN_HISTORY:
        return None, 'too little sales history for the trained model'
    window = int(math.ceil(inv['supplier_mean_lead_time_days']) + review_days)
    if window > demand.HORIZON:
        return None, f'the trained model looks {demand.HORIZON} days ahead at most, and this plan covers {window}'

    def one(v):
        return np.array([v], float)
    base = make_features(np.asarray(y, float)[None, :], one(inv['on_hand']), one(inv['on_order_units']), np.array([inv['on_order_arrives_in_days']]),
                         one(inv['supplier_mean_lead_time_days']), one(inv['supplier_lead_time_std_days']), one(inv['supplier_on_time_rate']),
                         np.array([window]), [item_id.split('_')[0]])
    X = pd.concat([add_order(base, q, e) for q, e in options], ignore_index=True)
    try:
        raw = predict_model(model, X)
    except ImportError:
        return None, 'lightgbm is not installed, so the trained model cannot run'
    standard = {}
    for flag in (False, True):                                 # a bigger order never raises the risk
        running = 1.0
        for i in sorted((i for i, o in enumerate(options) if bool(o[1]) == flag), key=lambda i: options[i][0]):
            running = min(running, float(raw[i]))
            if flag:
                standard[(options[i][0], True)] = running
            else:
                standard[(options[i][0], False)] = running
    probs = []
    for q, e in options:
        p = standard[(q, bool(e))]
        if e and (q, False) in standard:                       # fast delivery is never riskier than standard for the same quantity
            p = min(p, standard[(q, False)])
        probs.append(p)
    return probs, None


REASON_GROUPS = {
    'total': ('Stock plus this order, compared with usual sales', ('total_cover', 'log_total_cover')),
    'stock': ('Stock you have now, compared with usual sales', ('cover7', 'cover28', 'cover91', 'log_cover28', 'log_position')),
    'order': ('Size of this order', ('order_cover',)),
    'delivery': ('Delivery time and supplier reliability', ('lead_mean', 'lead_std', 'on_time', 'eff_lead', 'arrival_frac', 'expedite')),
    'swings': ('How up-and-down the sales are', ('cv28', 'zero_share91')),
    'trend': ('Recent sales trend', ('log_trend',)),
    'volume': ('How much this item usually sells', ('log_demand_window',)),
}


def explain(item_id, store_id, inv, y, review_days, qty, expedite, model=None, top=3):
    """The things that move the trained model's risk the most for one order, biggest first: [{'key', 'label', 'raises'}], or None when the model cannot be used.
    'raises' is True when this pushes the chance of running out up, compared with the model's average situation."""
    model = model or load_model()
    if model is None or model.get('kind') != 'lightgbm' or y is None or len(y) < MIN_HISTORY:
        return None
    low, high = model.get('review_range', list(REVIEW_RANGE))
    window = int(math.ceil(inv['supplier_mean_lead_time_days']) + review_days)
    if not (low <= review_days <= high) or window > demand.HORIZON:
        return None

    def one(v):
        return np.array([v], float)
    base = make_features(np.asarray(y, float)[None, :], one(inv['on_hand']), one(inv['on_order_units']), np.array([inv['on_order_arrives_in_days']]),
                         one(inv['supplier_mean_lead_time_days']), one(inv['supplier_lead_time_std_days']), one(inv['supplier_on_time_rate']), np.array([window]), [item_id.split('_')[0]])
    X = add_order(base, qty, expedite)
    try:
        booster = _booster(model)
    except ImportError:
        return None
    contributions = dict(zip(model['features'], booster.predict(X[model['features']], pred_contrib=True)[0]))
    totals = [(key, label, sum(contributions.get(f, 0.0) for f in features)) for key, (label, features) in REASON_GROUPS.items()]
    totals.sort(key=lambda t: -abs(t[2]))
    return [{'key': key, 'label': label, 'raises': bool(value > 0)} for key, label, value in totals[:top] if abs(value) > 0.01]


def predict_for(item_id, store_id, review_days=REVIEW_DAYS, qty=0, expedite=False):
    """The trained model's chance of a stockout in the planning window if we order `qty` units today. None when unavailable."""
    from .tools import inventory as inventory_tools
    inv = inventory_tools.get_inventory(item_id, store_id)
    y, error = demand._history(item_id, store_id, demand.today())
    if not inv['ok'] or error:
        return None
    probs, _ = option_probabilities(item_id, store_id, inv, y, review_days, [(qty, expedite)])
    return None if probs is None else probs[0]


def model_summary():
    """How the saved model scored in the backtest (for reports). None when there is no model."""
    model = load_model()
    if model is None:
        return None
    return {'trained_series': model.get('trained_series'), 'trained_rows': model.get('trained_rows'), **model.get('backtest', {})}


# ---------- the comparison

def is_calibration_item(item_id):
    """About 10% of items (never the test ones) are kept to fit the calibration, not the model."""
    return zlib.crc32(item_id.encode()) % 10 == 1


def backtest(progress=print, save=True):
    """Train on 90% of the items, then score every method on the held-out items against what really happened.
    Held-out orders: none, 0.5x, 1x and 2x the window's usual sales (standard delivery), 7 days between orders.
    Returns (metrics, calibration tables, results by order size, per-row predictions)."""
    from .tools.decision import simulated_stockout_probabilities
    arrays = load_arrays()
    test = arrays['ids']['item_id'].map(is_test_item).to_numpy()
    calib_set = arrays['ids']['item_id'].map(is_calibration_item).to_numpy()
    train, held = subset(arrays, ~test & ~calib_set), subset(arrays, test)
    progress(f'{len(test)} series: {int((~test).sum())} to learn from, {int(test.sum())} held-out series from {held["ids"]["item_id"].nunique()} items never seen in training')
    X, y = build_training(train)
    progress(f'training rows: {len(y):,} (each series x {len(K_LEVELS)} order sizes x standard/fast delivery), {y.mean():.1%} ended in a stockout')
    logistic = fit_logistic(X, y)
    boosting = fit_boosting(X, y)                   # the model that is saved and used (needs lightgbm)
    Xc, yc = build_training(subset(arrays, calib_set), seed=3)
    raw_c = boosting.predict(Xc)
    calibrators = {'platt': fit_platt(raw_c, yc), 'isotonic': fit_isotonic(raw_c, yc)}

    rng = np.random.default_rng(7)
    frames = []
    for k in SCORED_K:
        Xk, yk, qk = hypothetical_orders(held, k, 0, rng, review_days=REVIEW_DAYS)
        frame = held['ids'].copy()
        frame['k'], frame['qty'], frame['stockout'] = k, qk, yk
        frame[LOGISTIC_NAME] = predict_logistic(logistic, Xk)
        raw = boosting.predict(Xk)
        frame[BOOST_NAME] = raw
        for name, calibrator in calibrators.items():
            frame[f'trained: boosting + {name}'] = calibrate(calibrator, raw)
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    progress('scoring the simulation on the same held-out orders (about 3 minutes) ...')
    per = len(held['ids'])
    simulated = np.full(len(out), np.nan)
    for i, (item, store) in enumerate(zip(held['ids']['item_id'], held['ids']['store_id'])):
        values = simulated_stockout_probabilities(item, store, [(float(out['qty'].iloc[j * per + i]), False) for j in range(len(SCORED_K))], REVIEW_DAYS)
        if values is not None:
            for j in range(len(SCORED_K)):
                simulated[j * per + i] = values[j]
        if (i + 1) % 500 == 0:
            progress(f'  simulation {i + 1}/{per}')
    out[SIM_NAME] = simulated
    ok = ~np.isnan(simulated)
    methods = [c for c in out.columns if c.startswith(('trained', 'simulation'))]
    yy = out['stockout'].to_numpy()[ok]
    metrics = pd.DataFrame([{'method': m, **scores(yy, out[m].to_numpy()[ok])} for m in methods]).set_index('method')
    rows = []
    for k in SCORED_K:
        sel = ok & (out['k'].to_numpy() == k)
        rows.append({'order size (x window sales)': k, 'series': int(sel.sum()), 'actual stockout rate': out['stockout'][sel].mean(),
                     **{f'brier: {m.split(" (")[0]}': scores(out['stockout'][sel], out[m][sel])['brier'] for m in methods}})
    by_size = pd.DataFrame(rows).set_index('order size (x window sales)')
    calib = {m: calibration(yy, out[m].to_numpy()[ok]) for m in methods}
    options = {None: BOOST_NAME, 'platt': 'trained: boosting + platt', 'isotonic': 'trained: boosting + isotonic'}
    # keep a calibrator only when it helps by more than noise on the held-out items
    best = min(('platt', 'isotonic'), key=lambda n: metrics.loc[options[n], 'brier'])
    best = best if metrics.loc[options[best], 'brier'] < metrics.loc[BOOST_NAME, 'brier'] - 0.0005 else None
    used = options[best]
    deployed = {'calibrator': calibrators.get(best), 'calibration_compared': {n or 'none': {k: float(metrics.loc[m, k]) for k in ('brier', 'log_loss', 'pr_auc')} for n, m in options.items()},
                'curve': calibration(yy, out[used].to_numpy()[ok], edges=tuple(np.linspace(0, 1, 11)[:-1]) + (1.0001,)).to_dict('records'),
                'precision_recall': precision_recall(yy, out[used].to_numpy()[ok]), 'kind': 'lightgbm', 'features': FEATURES, 'model_string': boosting.model_to_string(), 'trained_series': int((~test & ~calib_set).sum()), 'trained_rows': int(len(y)),
                'review_range': list(REVIEW_RANGE),
                'backtest': {'held_out_rows': int(ok.sum()), 'held_out_series': int(test.sum()), 'actual_rate': float(yy.mean()), 'simulation_mean': float(out[SIM_NAME][ok].mean()),
                             'model_mean': float(out[used][ok].mean()), 'brier_model': float(metrics.loc[used, 'brier']), 'brier_simulation': float(metrics.loc[SIM_NAME, 'brier']),
                             'brier_logistic': float(metrics.loc[LOGISTIC_NAME, 'brier']), 'auc_model': float(metrics.loc[used, 'auc']), 'pr_auc_model': float(metrics.loc[used, 'pr_auc']),
                             'pr_auc_simulation': float(metrics.loc[SIM_NAME, 'pr_auc']), 'calibration_used': best or 'none',
                             'auc_simulation': float(metrics.loc[SIM_NAME, 'auc'])}}
    if save:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_FILE.write_text(json.dumps(deployed))
        out.to_csv(SCORES_FILE, index=False)
        progress(f'saved {MODEL_FILE.name} (the boosting model the decision uses) and {SCORES_FILE.name} (every held-out prediction)')
    return metrics, calib, by_size, out
