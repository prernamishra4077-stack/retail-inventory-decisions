"""Demand tools: plain functions that an agent can call.

Rules every tool follows:
  * inputs are simple (strings, numbers),
  * the output is a plain dict that can be turned into JSON,
  * a tool NEVER raises for a bad input: it returns {'ok': False, 'error': '...'},
  * warnings are listed in the output ('warnings'), so the caller can see limits of the answer.
Everything is read from files in data/raw and data/processed (no database yet).
"""
import copy
import json
import threading
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .. import config, stock

ROOT = config.ROOT
RAW = config.RAW_DIR
PROCESSED = config.PROCESSED_DIR

HORIZON = 28
MAX_WINDOW = 60                # longest order window the ordering tools accept (days beyond HORIZON are extrapolated)
MAX_HISTORY = 365
DEFAULT_CUTOFF = 1913          # forecasts start on day index 1913 (2016-04-25)
TSB_ALPHA = 0.05               # chosen on an earlier window in notebook 6

_cache = {}
_lock = threading.RLock()          # FastAPI runs endpoints in threads: load the big files once, not twice


def _load():
    # read the big files once per process
    if 'lgbm' in _cache:               # the last thing loaded
        return _cache
    with _lock:
        if 'lgbm' in _cache:
            return _cache
        return _load_files()


def _load_files():
    # filled on the side and handed over in one step: another thread must never see the sales without the rest
    found = {}
    header = pd.read_csv(RAW / 'sales_train_evaluation.csv', nrows=0).columns
    day_cols = [c for c in header if c.startswith('d_')]
    dtypes = {c: 'int16' for c in day_cols}
    sales = pd.read_csv(RAW / 'sales_train_evaluation.csv', dtype=dtypes)
    keys = (sales['item_id'] + '_' + sales['store_id']).to_numpy()
    found['values'] = sales[day_cols].to_numpy()
    found['row_of_key'] = {k: i for i, k in enumerate(keys)}
    found['first_sale'] = (found['values'] > 0).argmax(axis=1)
    found['dates'] = pd.read_csv(RAW / 'calendar.csv', parse_dates=['date'])['date'].to_numpy()
    saved = np.load(PROCESSED / 'lightgbm_ca_forecast.npz', allow_pickle=True)
    found['lgbm'] = {key: row for key, row in zip(saved['series_keys'], saved['forecast'])}
    _cache.update(found)
    return _cache


def _fail(message):
    return {'ok': False, 'error': message}


def whole_number(x):
    """True for a whole number (a bool is not one)."""
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def real_number(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)) and x == x and abs(x) != float('inf')


def bad_series_args(item_id, store_id, cutoff):
    """An error message when the ids are not text or the cutoff is not a whole number (checked before anything is looked up or hashed)."""
    if not isinstance(item_id, str) or not isinstance(store_id, str):
        return 'item_id and store_id must be text, e.g. FOODS_3_090 and CA_3'
    if not whole_number(cutoff):
        return 'cutoff must be a whole number (a day index)'
    return None


def today():
    """The day the shop is on now (it moves with the demo calendar)."""
    return stock.today()


def _history(item_id, store_id, cutoff):
    # returns (history array, error message). History = days since the first sale, at most 365.
    problem = bad_series_args(item_id, store_id, cutoff)
    if problem:
        return None, problem
    data = _load()
    key = f'{item_id}_{store_id}'
    if key not in data['row_of_key']:
        return None, f'unknown series {key}'
    n_days = data['values'].shape[1]
    if not (28 <= cutoff <= n_days):
        return None, f'cutoff must be between 28 and {n_days}'
    row = data['row_of_key'][key]
    start = max(data['first_sale'][row], cutoff - MAX_HISTORY)
    if data['first_sale'][row] >= cutoff:
        return None, f'{key} was not on sale before day {cutoff}'
    return data['values'][row, start:cutoff].astype(float), None


def _classify(y):
    sale_days = y > 0
    if sale_days.sum() == 0:
        return 'no sales', np.inf, np.nan
    adi = len(y) / sale_days.sum()
    sizes = y[sale_days]
    cv2 = sizes.var() / sizes.mean() ** 2
    if adi <= 1.32:
        name = 'smooth' if cv2 <= 0.49 else 'erratic'
    else:
        name = 'intermittent' if cv2 <= 0.49 else 'lumpy'
    return name, adi, cv2


def _tsb(y, alpha=TSB_ALPHA):
    if (y > 0).sum() == 0:
        return 0.0
    probability = (y > 0).mean()
    size = y[y > 0][0]
    for value in y:
        if value > 0:
            probability = alpha + (1 - alpha) * probability
            size = alpha * value + (1 - alpha) * size
        else:
            probability = (1 - alpha) * probability
    return probability * size


def _holt_winters(y, horizon):
    if len(y) < 14:
        return np.full(horizon, y[-28:].mean()), True
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fit = ExponentialSmoothing(y, trend=None, seasonal='add', seasonal_periods=7,
                                       initialization_method='estimated').fit()
        return np.maximum(np.asarray(fit.forecast(horizon)), 0), False
    except Exception:
        return np.full(horizon, y[-28:].mean()), True


WEIGHTS_FILE = 'forecast_weights.json'          # written by `python main.py evaluate`


def saved_weights():
    """Model weights and range widths learned by the forecast evaluation, or None."""
    path = PROCESSED / WEIGHTS_FILE
    if not path.exists():
        return None
    stamp = path.stat().st_mtime
    with _lock:
        if _cache.get('weights_stamp') != stamp:
            _cache.update(weights_stamp=stamp, weights=json.loads(path.read_text()))
        return _cache['weights']


def model_weights(series_class, models):
    """How much each model counts: learned per demand class when the evaluation showed it beats a plain average, else equal."""
    saved = saved_weights()
    learned = (saved or {}).get('weights', {}).get(series_class) if (saved or {}).get('use_weights') else None
    if learned:
        raw = {m: float(learned.get(m, 0.0)) for m in models}
        if sum(raw.values()) > 0:
            return {m: v / sum(raw.values()) for m, v in raw.items()}
    return {m: 1.0 / len(models) for m in models}


def forecast_quantiles(item_id, store_id, weeks=4, cutoff=None):
    """Weekly P10, P50 and P90: a 1-in-10 low week, a middle week and a 1-in-10 high week, from how far off the forecast was on past dates.
    None when the evaluation has not been run or there is no forecast."""
    cutoff = today() if cutoff is None else cutoff
    saved = saved_weights()
    fc = forecast_demand(item_id, store_id, cutoff=cutoff)
    y, error = _history(item_id, store_id, cutoff)
    if not saved or not fc['ok'] or error:
        return None
    z = saved['quantile_z'].get(fc['series_class']) or saved['quantile_z']['all']
    spread = week_spread(y)
    daily = daily_for_window(fc['forecast_daily'], 7 * weeks)
    out = []
    for k in range(weeks):
        expected = float(np.sum(daily[7 * k:7 * k + 7]))
        p10, p50, p90 = (max(0.0, expected + q * spread) for q in z)
        out.append({'expected': expected, 'p10': p10, 'p50': p50, 'p90': p90})
    return out


def week_spread(y):
    """How much this series' weekly sales moved in the last 13 weeks (at least 1 unit)."""
    n = min(13, len(y) // 7)
    return max(1.0, float(np.std(np.asarray(y[-7 * n:], float).reshape(n, 7).sum(1)))) if n else 1.0


def daily_for_window(daily, window):
    """Daily forecast for `window` days. Beyond the 28 forecast days the last full week is repeated (keeps the weekday pattern)."""
    daily = np.asarray(daily, dtype=float)
    if window <= len(daily):
        return daily[:window]
    week = daily[-7:]
    extra = np.tile(week, int(np.ceil((window - len(daily)) / 7)))[:window - len(daily)]
    return np.concatenate([daily, extra])


def window_totals(y, window=HORIZON):
    # every `window`-day total inside the history
    cumulative = np.concatenate([[0.0], np.cumsum(y)])
    return cumulative[window:] - cumulative[:-window]


def classify_series(item_id, store_id, cutoff=None):
    """How does this item-store series sell? Returns ADI, CV2 and the class
    (smooth / erratic / intermittent / lumpy / no sales)."""
    cutoff = today() if cutoff is None else cutoff
    y, error = _history(item_id, store_id, cutoff)
    if error:
        return _fail(error)
    name, adi, cv2 = _classify(y)
    warn = []
    if len(y) < 112:
        warn.append('short_history: fewer than 112 days since launch')
    return {'ok': True, 'item_id': item_id, 'store_id': store_id, 'cutoff_day': cutoff,
            'series_class': name,
            'adi': None if np.isinf(adi) else round(float(adi), 2),
            'cv2': None if np.isnan(cv2) else round(float(cv2), 2),
            'history_days': int(len(y)),
            'avg_units_per_day_last_28': round(float(y[-28:].mean()), 3),
            'warnings': warn}


_FORECASTS = {}          # (item, store, horizon, cutoff) -> answer; one item is asked about several times per decision
FORECAST_CACHE_SIZE = 2000


def clear_caches():
    """Forget the saved forecasts (use after changing the data or the models)."""
    with _lock:
        _FORECASTS.clear()


def forecast_demand(item_id, store_id, horizon=HORIZON, cutoff=None):
    """Daily forecast for the next `horizon` days (1 to 28): the average of Holt-Winters,
    TSB and (when we have it) LightGBM. Returns the daily forecast and its total."""
    cutoff = today() if cutoff is None else cutoff
    problem = bad_series_args(item_id, store_id, cutoff)
    if problem:
        return _fail(problem)
    if not whole_number(horizon):
        return _fail(f'horizon must be a whole number from 1 to {HORIZON}')
    key = (item_id, store_id, int(horizon), int(cutoff))
    with _lock:
        answer = _FORECASTS.get(key)
    if answer is None:
        answer = _forecast_demand(item_id, store_id, int(horizon), int(cutoff))
        if not answer['ok']:
            return answer                      # errors are cheap: never cached
        with _lock:                            # FastAPI answers in several threads
            if len(_FORECASTS) >= FORECAST_CACHE_SIZE:
                _FORECASTS.clear()
            _FORECASTS[key] = answer
    return copy.deepcopy(answer)               # callers may change their copy (a cached answer is never changed)


def _forecast_demand(item_id, store_id, horizon, cutoff):
    if not whole_number(horizon) or not (1 <= horizon <= HORIZON):
        return _fail(f'horizon must be a whole number from 1 to {HORIZON}')
    y, error = _history(item_id, store_id, cutoff)
    if error:
        return _fail(error)
    data = _load()
    name, _, _ = _classify(y)
    warn = []
    if len(y) < 112:
        warn.append('short_history: fewer than 112 days since launch')
    if name == 'no sales':
        warn.append('no_sales_in_history: forecast is zero')
        parts = {'zero': np.zeros(horizon)}
    else:
        hw, hw_failed = _holt_winters(y, horizon)
        if hw_failed:
            warn.append('holt_winters_fell_back_to_average')
        parts = {'holt_winters': hw, 'tsb': np.full(horizon, _tsb(y))}
        key = f'{item_id}_{store_id}'
        if cutoff == DEFAULT_CUTOFF and key in data['lgbm']:
            parts['lightgbm'] = np.maximum(data['lgbm'][key][:horizon].astype(float), 0)
        else:
            warn.append('lightgbm_not_available: forecast is the average of Holt-Winters and TSB only')
    weights = model_weights(name, list(parts))
    daily = np.average(list(parts.values()), axis=0, weights=list(weights.values()))
    first_day = data['dates'][cutoff]
    return {'ok': True, 'item_id': item_id, 'store_id': store_id, 'cutoff_day': cutoff,
            'first_forecast_date': str(first_day)[:10], 'horizon': horizon,
            'series_class': name, 'models_used': list(parts.keys()),
            'model_weights': {k: round(v, 3) for k, v in weights.items()},
            'forecast_daily': [round(float(v), 3) for v in daily],
            'forecast_total': round(float(daily.sum()), 2),
            'model_totals': {k: round(float(v.sum()), 2) for k, v in parts.items()},
            'history_days': int(len(y)), 'warnings': warn}


def _table(name):
    # calibration tables are small: read each file once
    if name not in _cache:
        with _lock:
            if name not in _cache:
                path = PROCESSED / name
                _cache[name] = pd.read_csv(path) if path.exists() else None
    return _cache[name]


def _calibration_for(service_level, window_days):
    # (quantile level, multiplier, calibrated?) for a service level and window length.
    # Files are written by notebooks 8 (28 days only) and 9 (7, 14, 21, 28 days).
    table = _table('range_calibration_windows.csv')
    if table is not None:
        table = table[np.isclose(table['service_level'], service_level) & (table['window_days'] >= window_days)]
        if len(table):
            # a window between two calibrated lengths uses the next LONGER one (it needs a slightly higher
            # quantile level, so the answer is a little on the safe side)
            row = table.sort_values('window_days').iloc[0]
            return float(row['quantile_level']), float(row['multiplier']), True
    table = _table('range_calibration.csv')
    if window_days == HORIZON and table is not None:
        match = table[np.isclose(table['service_level'], service_level)]
        if len(match):
            return float(match['quantile_level'].iloc[0]), float(match['multiplier'].iloc[0]), True
    return float(service_level), 1.0, False


def forecast_range(item_id, store_id, service_level=0.9, window_days=HORIZON, cutoff=None):
    """How many units cover the next `window_days` days (1 to 60; calibrated for 7, 14, 21, 28) at the chosen service level
    (0.8, 0.9 or 0.95 are calibrated). Uses the item's own totals over windows of that length in the last year."""
    cutoff = today() if cutoff is None else cutoff
    y, error = _history(item_id, store_id, cutoff)
    if error:
        return _fail(error)
    if not real_number(service_level) or not (0.5 <= service_level < 1):
        return _fail('service_level must be a number, at least 0.5 and below 1')
    if not whole_number(window_days) or not (1 <= window_days <= MAX_WINDOW):
        return _fail(f'window_days must be a whole number from 1 to {MAX_WINDOW}')
    warn = []
    if len(y) < max(56, window_days + 28):
        return _fail(f'need at least {max(56, window_days + 28)} days of history to build a range for {window_days} days')
    if len(y) < 112:
        warn.append('short_history: fewer than 112 days since launch')
    totals = window_totals(y, window_days)
    level, multiplier, calibrated = _calibration_for(service_level, window_days)
    if not calibrated:
        warn.append('not_calibrated: this service level / window was not calibrated, the range may be too narrow')
    return {'ok': True, 'item_id': item_id, 'store_id': store_id, 'cutoff_day': cutoff,
            'service_level': service_level, 'window_days': window_days,
            'quantile_level_used': round(level, 3), 'multiplier': multiplier,
            'units_to_cover': round(float(np.quantile(totals, min(level, 1.0)) * multiplier), 1),
            'median_window_total': round(float(np.quantile(totals, 0.5)), 1),
            'n_windows': int(len(totals)), 'warnings': warn}


def get_recent_sales(item_id, store_id, days=28, cutoff=None):
    """The last `days` days of unit sales before the cutoff (for explaining a forecast)."""
    cutoff = today() if cutoff is None else cutoff
    y, error = _history(item_id, store_id, cutoff)
    if error:
        return _fail(error)
    if not whole_number(days) or not (1 <= days <= 120):
        return _fail('days must be a whole number from 1 to 120')
    data = _load()
    days = min(days, len(y))
    dates = [str(d)[:10] for d in data['dates'][cutoff - days:cutoff]]
    return {'ok': True, 'item_id': item_id, 'store_id': store_id, 'dates': dates,
            'units': [int(v) for v in y[-days:]], 'total_units': int(y[-days:].sum()), 'warnings': []}


_ID = {'item_id': {'type': 'string', 'description': 'e.g. FOODS_3_090'},
       'store_id': {'type': 'string', 'description': 'e.g. CA_3'}}

TOOLS = {
    'classify_series': {'function': classify_series,
                        'description': classify_series.__doc__,
                        'parameters': {**_ID}},
    'forecast_demand': {'function': forecast_demand,
                        'description': forecast_demand.__doc__,
                        'parameters': {**_ID, 'horizon': {'type': 'integer', 'description': '1 to 28 days'}}},
    'forecast_range': {'function': forecast_range,
                       'description': forecast_range.__doc__,
                       'parameters': {**_ID, 'service_level': {'type': 'number', 'description': '0.8, 0.9 or 0.95'}}},
    'get_recent_sales': {'function': get_recent_sales,
                         'description': get_recent_sales.__doc__,
                         'parameters': {**_ID, 'days': {'type': 'integer', 'description': '1 to 120'}}},
}


def call_tool(name, **arguments):
    """The single entry point an agent will use: tool name + keyword arguments -> dict."""
    if name not in TOOLS:
        return _fail(f'unknown tool {name}; available: {sorted(TOOLS)}')
    try:
        return TOOLS[name]['function'](**arguments)
    except TypeError as exc:
        return _fail(f'bad arguments for {name}: {exc}')
