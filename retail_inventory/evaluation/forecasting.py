"""Forecast evaluation with a rolling origin: stand at several past dates, forecast the next 28 days, compare with what was sold, move forward.

At each date LightGBM is trained again on data before that date only. Weights and range widths used at a date are learned from EARLIER dates only."""
import json
from itertools import product

import numpy as np
import pandas as pd

from ..tools import forecast as demand

ORIGINS = (1773, 1801, 1829, 1857, 1885, 1913)
MODELS = ('holt_winters', 'tsb', 'lightgbm')
LAGS = (28, 35, 42, 49)
TRAIN_DAYS = 365
QUANTILES = (0.1, 0.5, 0.9)


def sample_rows(n, seed=0):
    data = demand._load()
    eligible = np.where(data['first_sale'] <= ORIGINS[0] - 112)[0]
    return np.sort(np.random.default_rng(seed).choice(eligible, min(n, len(eligible)), replace=False))


def _features(sales, days, weekday):
    """sales: (series, all days). One row per series x day, using only sales at least 28 days older than the day (so no step uses its own future)."""
    cols = [sales[:, days - lag] for lag in LAGS]
    cumulative = np.concatenate([np.zeros((len(sales), 1)), np.cumsum(sales, axis=1)], axis=1)
    for window in (7, 28, 91):
        cols.append((cumulative[:, days - 27] - cumulative[:, days - 27 - window]) / window)
    cols.append(np.broadcast_to(weekday[days], (len(sales), len(days))))
    return np.stack(cols, axis=-1).reshape(len(sales) * len(days), -1)


def lightgbm_forecast(sales, origin, weekday):
    import lightgbm as lgb
    train_days = np.arange(origin - TRAIN_DAYS, origin)
    X, y = _features(sales, train_days, weekday), sales[:, train_days].reshape(-1)
    params = {'objective': 'tweedie', 'tweedie_variance_power': 1.1, 'learning_rate': 0.05, 'num_leaves': 63, 'min_data_in_leaf': 100, 'verbose': -1, 'seed': 1}
    model = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=200)
    days = np.arange(origin, origin + demand.HORIZON)
    return model.predict(_features(sales, days, weekday)).reshape(len(sales), demand.HORIZON)


def run_origins(rows, progress=print):
    """One record per origin: the class of each series, each model's 28-day forecast, what was really sold, and scales for the error measures."""
    data = demand._load()
    sales = data['values'][rows].astype(float)
    weekday = pd.DatetimeIndex(data['dates']).dayofweek.to_numpy()
    first = data['first_sale'][rows]
    out = []
    for origin in ORIGINS:
        record = {'origin': origin, 'actual': sales[:, origin:origin + demand.HORIZON], 'classes': [], 'scale': np.zeros(len(rows)), 'spread': np.zeros(len(rows))}
        hw, tsb = np.zeros((len(rows), demand.HORIZON)), np.zeros((len(rows), demand.HORIZON))
        for i in range(len(rows)):
            y = sales[i, max(first[i], origin - demand.MAX_HISTORY):origin]
            record['classes'].append(demand._classify(y)[0])
            hw[i] = demand._holt_winters(y, demand.HORIZON)[0]
            tsb[i] = demand._tsb(y)
            record['scale'][i] = float(np.mean(np.diff(y) ** 2)) or np.nan       # no movement at all: RMSSE is undefined
            record['spread'][i] = demand.week_spread(y)
        record['classes'] = np.array(record['classes'])
        record['forecasts'] = {'holt_winters': hw, 'tsb': tsb, 'lightgbm': lightgbm_forecast(sales, origin, weekday),
                               'average_last_28_days': np.repeat(sales[:, origin - 28:origin].mean(1)[:, None], demand.HORIZON, 1)}
        out.append(record)
        progress(f'  forecast origin day {origin} done')
    return out


def metrics(records, forecasts):
    """RMSSE (lower is better), WAPE of 28-day totals, and bias (+ means forecasting too much)."""
    actual = np.concatenate([r['actual'] for r in records])
    predicted = np.concatenate(forecasts)
    scale = np.concatenate([r['scale'] for r in records])
    total_a, total_p = actual.sum(1), predicted.sum(1)
    return {'rmsse': float(np.nanmean(np.sqrt(np.mean((actual - predicted) ** 2, axis=1) / scale))),
            'wape_28d': float(np.abs(total_a - total_p).sum() / max(total_a.sum(), 1)),
            'bias': float((total_p.sum() - total_a.sum()) / max(total_a.sum(), 1))}


def fit_weights(records, mask_class=None, step=0.1):
    """The weights (in steps of 0.1, adding to 1) with the smallest total error of 28-day totals on these records."""
    stacks, actual = [], []
    for r in records:
        keep = np.ones(len(r['classes']), bool) if mask_class is None else r['classes'] == mask_class
        stacks.append(np.stack([r['forecasts'][m][keep].sum(1) for m in MODELS], axis=1))
        actual.append(r['actual'][keep].sum(1))
    F, a = np.concatenate(stacks), np.concatenate(actual)
    if not len(a):
        return None
    n = int(round(1 / step))
    grid = np.array([(i, j, n - i - j) for i, j in product(range(n + 1), repeat=2) if i + j <= n]) / n
    errors = np.abs(F @ grid.T - a[:, None]).sum(0)
    return dict(zip(MODELS, (float(v) for v in grid[errors.argmin()])))


def combine(record, weights_by_class=None):
    """The ensemble forecast for one origin: equal weights, or the weights of each series' class."""
    stack = np.stack([record['forecasts'][m] for m in MODELS], axis=0)
    if weights_by_class is None:
        return stack.mean(0)
    w = np.array([[(weights_by_class.get(c) or weights_by_class['all'])[m] for c in record['classes']] for m in MODELS])
    return (stack * w[:, :, None]).sum(0)


def learn(records):
    classes = sorted(set(np.concatenate([r['classes'] for r in records])))
    weights = {'all': fit_weights(records)}
    for c in classes:
        weights[str(c)] = fit_weights(records, c) or weights['all']
    return weights


def week_errors(records, forecasts):
    """How far each week was off, in units of the series' usual week-to-week movement."""
    z, classes = [], []
    for r, f in zip(records, forecasts):
        for k in range(demand.HORIZON // 7):
            z.append((r['actual'][:, 7 * k:7 * k + 7].sum(1) - f[:, 7 * k:7 * k + 7].sum(1)) / r['spread'])
            classes.append(r['classes'])
    return np.concatenate(z), np.concatenate(classes)


def quantile_table(z, classes):
    table = {'all': [float(v) for v in np.quantile(z, QUANTILES)]}
    for c in set(classes):
        table[str(c)] = [float(v) for v in np.quantile(z[classes == c], QUANTILES)]
    return table


def coverage(record, forecast, table):
    """Share of real weeks between P10 and P90 (target 80%), and below P50 (target 50%)."""
    z, classes = week_errors([record], [forecast])
    q = np.array([table.get(c) or table['all'] for c in classes])
    return {'inside_p10_p90': float(np.mean((z >= q[:, 0] - 1e-9) & (z <= q[:, 2] + 1e-9))), 'at_or_below_p50': float(np.mean(z <= q[:, 1] + 1e-9))}


def interval_rows(record, forecast, table):
    """For every series and week: its demand type, whether the real sales were inside P10 to P90, the width of that range and the real sales."""
    z, classes = week_errors([record], [forecast])
    q = np.array([table.get(c) or table['all'] for c in classes])
    weeks = range(demand.HORIZON // 7)
    expected = np.concatenate([forecast[:, 7 * k:7 * k + 7].sum(1) for k in weeks])
    actual = np.concatenate([record['actual'][:, 7 * k:7 * k + 7].sum(1) for k in weeks])
    spread = np.tile(record['spread'], len(weeks))
    width = np.maximum(0, expected + q[:, 2] * spread) - np.maximum(0, expected + q[:, 0] * spread)         # as shown to the user: never below zero
    return classes, (z >= q[:, 0] - 1e-9) & (z <= q[:, 2] + 1e-9), width, actual


def interval_summary(parts):
    classes, inside, width, actual = (np.concatenate(x) for x in zip(*parts))
    out = {}
    for c in ['all', *sorted(set(classes))]:
        keep = np.ones(len(classes), bool) if c == 'all' else classes == c
        out[str(c)] = {'weeks': int(keep.sum()), 'coverage': float(inside[keep].mean()), 'mean_width_units': float(width[keep].mean()),
                       'mean_weekly_sales': float(actual[keep].mean()), 'width_over_sales': float(width[keep].sum() / max(actual[keep].sum(), 1))}
    return out


def evaluate(n=1500, save=True, progress=print):
    records = run_origins(sample_rows(n), progress)
    scored = records[2:]                                  # the first two dates only teach the weights and ranges
    by_method = {name: [r['forecasts'][name] for r in scored] for name in ('average_last_28_days', *MODELS)}
    by_method['equal_average'] = [combine(r) for r in scored]
    by_method['weighted_by_class'], by_method['weighted_same_for_all'], cover = [], [], []
    for i, record in enumerate(records[2:], start=2):
        weights = learn(records[:i])                      # only earlier dates
        by_method['weighted_by_class'].append(combine(record, weights))
        by_method['weighted_same_for_all'].append(combine(record, {'all': weights['all']}))
    table = {name: metrics(scored, f) for name, f in by_method.items()}
    use = table['weighted_by_class']['wape_28d'] < table['equal_average']['wape_28d'] and table['weighted_by_class']['rmsse'] <= table['equal_average']['rmsse']
    chosen = by_method['weighted_by_class' if use else 'equal_average']
    parts = []
    for i in range(1, len(scored)):
        z, classes = week_errors(scored[:i], chosen[:i])
        ranges = quantile_table(z, classes)               # from earlier dates only
        cover.append(coverage(scored[i], chosen[i], ranges))
        parts.append(interval_rows(scored[i], chosen[i], ranges))
    per_origin = [{'origin_day': r['origin'], **metrics([r], [f])} for r, f in zip(scored, chosen)]
    by_class = {}
    for c in sorted(set(scored[-1]['classes'])):
        keep = [r['classes'] == c for r in scored]
        sub = [{'actual': r['actual'][k], 'scale': r['scale'][k]} for r, k in zip(scored, keep)]
        by_class[str(c)] = {'series_dates': int(sum(k.sum() for k in keep)), **metrics(sub, [f[k] for f, k in zip(chosen, keep)])}
    z, classes = week_errors(scored, chosen)
    result = {'series': len(records[0]['classes']), 'origins_scored': [r['origin'] for r in scored], 'methods': table, 'use_weights': bool(use),
              'weights': learn(records), 'quantile_z': quantile_table(z, classes), 'per_origin': per_origin, 'by_class': by_class,
              'coverage': {k: float(np.mean([c[k] for c in cover])) for k in cover[0]},
              'interval_by_class': interval_summary(parts)}
    if save:
        (demand.PROCESSED / demand.WEIGHTS_FILE).write_text(json.dumps(result, indent=1))
        demand.clear_caches()
    return result
