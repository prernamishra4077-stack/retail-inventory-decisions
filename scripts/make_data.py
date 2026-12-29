"""Make the data files the app needs from the M5 files on Kaggle. None of these files is kept in git.

Put calendar.csv, sales_train_evaluation.csv and sell_prices.csv in data/raw/, then run from the project folder:

    python scripts/make_data.py               # makes the files that are missing
    python scripts/make_data.py --overwrite   # makes them all again

It makes, in this order:
    data/synthetic/suppliers.csv, inventory_snapshot.csv   suppliers and stock (made up; selling prices are the real M5 ones)
    data/processed/range_calibration.csv, range_calibration_windows.csv   how wide the demand ranges must be
    data/processed/lightgbm_ca_forecast.npz                LightGBM's 28-day sales forecasts for California, from day 1913

The same seeds give the same files every time. (LightGBM's last decimals can differ with another LightGBM version or processor.)"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retail_inventory import config                                     # noqa: E402
from retail_inventory.tools import forecast as demand                   # noqa: E402

CUTOFF = 1913              # the day the shop starts on: nothing after it is used
CALIBRATION_CUTOFF = 1885  # an earlier day, used to choose how wide the ranges must be
HORIZON = 28
MIN_HISTORY = 112
TARGETS = (0.8, 0.9, 0.95)
LEVELS = np.round(np.arange(0.50, 1.0001, 0.005), 3)
MULTIPLIERS = np.round(np.arange(1.0, 3.001, 0.05), 2)


def load_sales():
    """The sales table: one row per product and store, one column per day."""
    header = pd.read_csv(config.RAW_DIR / 'sales_train_evaluation.csv', nrows=0).columns
    days = [c for c in header if c.startswith('d_')]
    sales = pd.read_csv(config.RAW_DIR / 'sales_train_evaluation.csv', dtype={c: 'int16' for c in days})
    values = sales[days].to_numpy()
    return sales, values, (values > 0).argmax(axis=1)


def history(values, first_sale, row, cutoff):
    """A series' sales before `cutoff`: from its first sale, at most 365 days."""
    return values[row, max(first_sale[row], cutoff - 365):cutoff].astype(float)


def stock_tables(sales, values, rng):
    """Made-up suppliers and stock for every product in every store. The order of the random draws must not change."""
    series = sales[['item_id', 'store_id', 'dept_id', 'cat_id']].copy()
    series['avg_28'] = values[:, CUTOFF - 28:CUTOFF].mean(axis=1)

    rows = []
    for dept in sorted(series['dept_id'].unique()):
        for _ in range(2):                                     # two suppliers for each department
            rows.append({'supplier_id': f'SUP_{len(rows) + 1:02d}', 'dept_id': dept, 'mean_lead_time_days': int(rng.integers(3, 15)),
                         'lead_time_std_days': round(float(rng.uniform(0.5, 3.5)), 1), 'on_time_rate': round(float(rng.uniform(0.70, 0.98)), 2)})
    suppliers = pd.DataFrame(rows)

    items = series[['item_id', 'dept_id']].drop_duplicates().reset_index(drop=True)       # a product has one supplier in all stores
    pick = rng.integers(0, 2, len(items))
    of_dept = {dept: group['supplier_id'].to_numpy() for dept, group in suppliers.groupby('dept_id')}
    series['supplier_id'] = series['item_id'].map({item: of_dept[dept][p] for item, dept, p in zip(items['item_id'], items['dept_id'], pick)})

    # selling price: the newest real weekly price known on the first day
    week = pd.read_csv(config.RAW_DIR / 'calendar.csv')['wm_yr_wk'].iloc[CUTOFF - 1]
    prices = pd.read_csv(config.RAW_DIR / 'sell_prices.csv')
    prices = prices[prices['wm_yr_wk'] <= week].sort_values('wm_yr_wk').drop_duplicates(['store_id', 'item_id'], keep='last')
    series = series.merge(prices[['store_id', 'item_id', 'sell_price']], on=['store_id', 'item_id'], how='left')
    series['sell_price'] = series['sell_price'].fillna(series.groupby('dept_id')['sell_price'].transform('median')).round(2)

    low = series['cat_id'].map({'FOODS': 0.60, 'HOUSEHOLD': 0.55, 'HOBBIES': 0.50}).to_numpy()
    high = series['cat_id'].map({'FOODS': 0.75, 'HOUSEHOLD': 0.70, 'HOBBIES': 0.65}).to_numpy()
    series['unit_cost'] = (series['sell_price'] * (low + (high - low) * rng.random(len(series)))).round(2)
    series['pack_size'] = series['cat_id'].map({'FOODS': 6, 'HOUSEHOLD': 4, 'HOBBIES': 1})
    series['shelf_life_days'] = series['dept_id'].map({'FOODS_1': 14, 'FOODS_2': 10, 'FOODS_3': 30}).fillna(365).astype(int)

    cover_days = rng.lognormal(mean=np.log(10), sigma=0.7, size=len(series))             # stock lasts about 10 days, sometimes far less or more
    daily = np.maximum(series['avg_28'].to_numpy(), 0.02)
    series['on_hand'] = np.round(daily * cover_days).astype(int)
    has_order = rng.random(len(series)) < 0.35                                           # about a third already have an order on the way
    order_days = rng.uniform(5, 10, len(series))
    series['on_order_units'] = np.where(has_order, np.round(daily * order_days), 0).astype(int)
    lead = series['supplier_id'].map(suppliers.set_index('supplier_id')['mean_lead_time_days']).to_numpy()
    series['on_order_arrives_in_days'] = np.where(series['on_order_units'] > 0, np.maximum(1, np.round(rng.random(len(series)) * lead)), 0).astype(int)

    inventory = series[['item_id', 'store_id', 'dept_id', 'cat_id', 'supplier_id', 'on_hand', 'on_order_units', 'on_order_arrives_in_days',
                        'unit_cost', 'sell_price', 'pack_size', 'shelf_life_days']].copy()
    inventory['as_of_day'] = CUTOFF
    return suppliers, inventory


def choose(totals, actual):
    """For each target (80, 90, 95% of periods covered): which quantile of past totals, or which multiple of the largest one, reaches it."""
    by_level = pd.Series([(actual <= np.array([np.quantile(t, level) for t in totals])).mean() for level in LEVELS], index=LEVELS)
    largest = np.array([t.max() for t in totals])
    by_multiplier = pd.Series([(actual <= largest * m).mean() for m in MULTIPLIERS], index=MULTIPLIERS)
    for target in TARGETS:
        reached, more = by_level[by_level >= target], by_multiplier[by_multiplier >= target]
        if len(reached):
            yield target, reached.index[0], 1.0, reached.iloc[0]
        elif len(more):
            yield target, 1.0, more.index[0], more.iloc[0]
        else:
            yield target, 1.0, MULTIPLIERS[-1], by_multiplier.iloc[-1]


def range_table(values, first_sale):
    """range_calibration.csv: the 28-day ranges."""
    rng = np.random.default_rng(2024)
    test = rng.choice(np.where(first_sale <= CUTOFF - MIN_HISTORY)[0], 600, replace=False)         # kept aside, so not used here
    rows = rng.choice(np.setdiff1d(np.where(first_sale <= CALIBRATION_CUTOFF - MIN_HISTORY)[0], test), 1000, replace=False)
    totals = [demand.window_totals(history(values, first_sale, k, CALIBRATION_CUTOFF)) for k in rows]
    actual = np.array([values[k, CALIBRATION_CUTOFF:CALIBRATION_CUTOFF + HORIZON].sum() for k in rows])
    return pd.DataFrame([{'service_level': t, 'quantile_level': q, 'multiplier': m, 'coverage_on_calibration_window': c} for t, q, m, c in choose(totals, actual)])


def window_table(values, first_sale, rng):
    """range_calibration_windows.csv: the same for 7, 14, 21 and 28 days. `rng` is the one used for the stock tables."""
    rows = rng.choice(np.where(first_sale <= CALIBRATION_CUTOFF - MIN_HISTORY)[0], 1000, replace=False)
    histories = [history(values, first_sale, k, CALIBRATION_CUTOFF) for k in rows]
    out = []
    for window in (7, 14, 21, 28):
        totals = [demand.window_totals(y, window) for y in histories]
        actual = np.array([values[k, CALIBRATION_CUTOFF:CALIBRATION_CUTOFF + window].sum() for k in rows])
        out += [{'window_days': window, 'service_level': t, 'quantile_level': q, 'multiplier': m, 'coverage_on_calibration': c} for t, q, m, c in choose(totals, actual)]
    return pd.DataFrame(out)


def lightgbm_forecasts(sales, values, first_sale):
    """Train LightGBM on California sales before day 1913 and forecast the 28 days that follow. Needs about 5 GB of memory."""
    import lightgbm as lgb
    is_ca = (sales['state_id'] == 'CA').to_numpy()
    ca = sales[is_ca].reset_index(drop=True)
    raw = values[is_ca].astype('float32')                       # series x days
    n_series, n_days = raw.shape
    calendar = pd.read_csv(config.RAW_DIR / 'calendar.csv', parse_dates=['date']).iloc[:n_days]

    # one price per series and day (empty = not on sale yet)
    prices = pd.read_csv(config.RAW_DIR / 'sell_prices.csv', dtype={'store_id': 'category', 'item_id': 'category', 'wm_yr_wk': 'int16', 'sell_price': 'float32'})
    prices = prices[prices['store_id'].isin(['CA_1', 'CA_2', 'CA_3', 'CA_4'])]
    weekly = prices.pivot_table(index=['store_id', 'item_id'], columns='wm_yr_wk', values='sell_price', observed=True)
    weekly = weekly.reindex(pd.MultiIndex.from_frame(ca[['store_id', 'item_id']]))
    week_position = pd.Series(range(len(weekly.columns)), index=list(weekly.columns))
    price = weekly.to_numpy()[:, week_position[calendar['wm_yr_wk'].to_numpy()].to_numpy()].astype('float32')

    target = raw.copy()
    target[np.isnan(price)] = np.nan                            # before launch there are no sales, not zero sales
    launched = (~np.isnan(price)).argmax(axis=1)

    # features as days x series tables. Sales features are at least 28 days old, so no forecast day uses its own future
    y, p = pd.DataFrame(target.T), pd.DataFrame(price.T)
    features = {f'lag_{lag}': y.shift(lag) for lag in (28, 35, 42, 49)}
    features['weekday_mean_4'] = (features['lag_28'] + features['lag_35'] + features['lag_42'] + features['lag_49']) / 4
    old = y.shift(28)
    for window in (7, 28, 56):
        features[f'mean_{window}'] = old.rolling(window, min_periods=1).mean()
    features['zero_share_28'] = old.eq(0).astype('float32').rolling(28, min_periods=1).mean()
    features['sell_price'] = p
    features['price_vs_56d'] = p / p.rolling(56, min_periods=1).mean()
    features['price_change_1w'] = p / p.shift(7) - 1
    features = {name: table.to_numpy().astype('float32') for name, table in features.items()}
    target_by_day = y.to_numpy().astype('float32')

    by_day = {'wday': calendar['wday'].to_numpy(), 'month': calendar['month'].to_numpy(), 'mday': calendar['date'].dt.day.to_numpy(), 'snap': calendar['snap_CA'].to_numpy(),
              'has_event': calendar['event_name_1'].notna().astype(int).to_numpy(), 'event_type': calendar['event_type_1'].fillna('none').astype('category').cat.codes.to_numpy()}
    by_series = {name: ca[column].astype('category').cat.codes.to_numpy() for name, column in (('store', 'store_id'), ('dept', 'dept_id'), ('cat', 'cat_id'))}
    names = [*features, 'age_days', *by_day, *by_series]

    def table(first_day, end_day, chosen):
        """One row per (series, day)."""
        days = np.arange(first_day, end_day)
        out = {'sales': target_by_day[first_day:end_day][:, chosen].ravel()}
        for name, array in features.items():
            out[name] = array[first_day:end_day][:, chosen].ravel()
        index = np.tile(chosen, len(days))
        out['age_days'] = (np.repeat(days, len(chosen)) - launched[index]).astype('float32')
        for name, array in by_day.items():
            out[name] = np.repeat(array[first_day:end_day], len(chosen))
        for name, array in by_series.items():
            out[name] = array[index]
        return pd.DataFrame(out)

    eligible = np.where((raw > 0).argmax(axis=1) <= CUTOFF - MIN_HISTORY)[0]
    everyone = np.arange(n_series)
    train = table(CUTOFF - HORIZON - 600, CUTOFF - HORIZON, everyone)
    stop = table(CUTOFF - HORIZON, CUTOFF, everyone)                   # only used to decide when to stop training
    test = table(CUTOFF, CUTOFF + HORIZON, eligible)
    train, stop = train[train['sales'].notna()], stop[stop['sales'].notna()]

    params = {'objective': 'tweedie', 'tweedie_variance_power': 1.1, 'learning_rate': 0.1, 'num_leaves': 63, 'min_data_in_leaf': 100,
              'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1, 'num_threads': 8, 'seed': 42, 'verbose': -1}
    categorical = ['event_type', 'store', 'dept', 'cat']
    train_set = lgb.Dataset(train[names], label=train['sales'], categorical_feature=categorical)
    stop_set = lgb.Dataset(stop[names], label=stop['sales'], categorical_feature=categorical, reference=train_set)
    model = lgb.train(params, train_set, num_boost_round=500, valid_sets=[stop_set], callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)])
    forecast = model.predict(test[names], num_iteration=model.best_iteration).reshape(HORIZON, len(eligible)).T
    keys = (ca['item_id'] + '_' + ca['store_id']).to_numpy()[eligible]
    return keys, forecast.astype('float32')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--overwrite', action='store_true', help='make every file again, even the ones that exist')
    args = parser.parse_args()
    missing = [n for n in ('calendar.csv', 'sales_train_evaluation.csv', 'sell_prices.csv') if not (config.RAW_DIR / n).exists()]
    if missing:
        sys.exit(f"Missing in {config.RAW_DIR}: {', '.join(missing)}. Download them from the M5 competition on Kaggle (see README).")
    stock = [config.SYNTHETIC_DIR / 'suppliers.csv', config.SYNTHETIC_DIR / 'inventory_snapshot.csv']
    ranges, windows = config.PROCESSED_DIR / 'range_calibration.csv', config.PROCESSED_DIR / 'range_calibration_windows.csv'
    forecasts = config.PROCESSED_DIR / 'lightgbm_ca_forecast.npz'
    wanted = [f for f in (*stock, ranges, windows, forecasts) if args.overwrite or not f.exists()]
    if not wanted:
        print('All files are there already.')
        return
    config.SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sales, values, first_sale = load_sales()

    if set(wanted) & {*stock, windows}:                        # these share one stream of random numbers
        rng = np.random.default_rng(909)
        suppliers, inventory = stock_tables(sales, values, rng)
        calibration = window_table(values, first_sale, rng)
        for path, frame in zip((*stock, windows), (suppliers, inventory, calibration)):
            if path in wanted:
                frame.to_csv(path, index=False)
                print('made', path)
    if ranges in wanted:
        range_table(values, first_sale).to_csv(ranges, index=False)
        print('made', ranges)
    if forecasts in wanted:
        print('training LightGBM (a few minutes)...')
        keys, forecast = lightgbm_forecasts(sales, values, first_sale)
        np.savez(forecasts, series_keys=keys, forecast=forecast)
        print('made', forecasts)


if __name__ == '__main__':
    main()
