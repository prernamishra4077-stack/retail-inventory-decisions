"""Full-system backtest: run ordering policies day by day on the same real sales, the same suppliers and the same delivery luck.

Every week each policy sees only the past, places an order, deliveries arrive (sometimes late or short), sales happen, old stock expires.
Then the clock moves on. Sales are real; stock, suppliers and costs are made up, so the results hold only under these assumptions.

A cheap policy that sells little is not better than a dear one that sells a lot, so every policy is run at several stock levels and
compared at the SAME share of demand sold. The optimizer is the rule the decision engine uses (retail_inventory/ordering.py), here with the
Holt-Winters + TSB forecast and without the spending limit; the trained risk model only flags orders for approval, so it is not needed here."""
import math
import warnings
import zlib
from multiprocessing import get_context

import numpy as np

from .. import item_costs, ordering, supplier_terms
from ..tools import decision
from ..tools import forecast as demand
from ..tools.inventory import get_inventory

START, DAYS, REVIEW = 1801, 140, 7
# the stock levels tried for each policy; the second item is the level used as "the normal setting" of that policy
LEVELS = {'fixed reorder point': ((1.0,), 1.0), 'safety stock': ((0.0, 0.5, 1.0, 1.65, 2.33), 1.65), 'moving average': ((0.8, 1.0, 1.25, 1.6, 2.0), 1.0),
          'newsvendor': ((0.5, 1, 2, 4, 8), 1), 'optimizer': ((0.5, 1, 2, 4, 8), 1), 'complete system': ((0.5, 1, 2, 4, 8), 1)}
LABELS = {'safety stock': 'fixed safety stock', 'optimizer': 'optimizer (as used)', 'complete system': 'complete system'}
OURS = ('optimizer', 'complete system')          # the two policies being judged; the others are the simple policies they are compared with
RISK_LIMIT, BUDGET = 0.5, 1500.0                 # the decision engine's usual risk limit and spending limit per order
SAME_FILL = (0.80, 0.832, 0.85, 0.877)


def _forecast_daily(y):
    return (demand._holt_winters(y, demand.HORIZON)[0] + demand._tsb(y)) / 2


def _order(policy, level, sales, first, day, inv, on_hand, pipeline, fixed, waste_rate, lead, cache):
    """Units to order today (and whether by fast delivery), using only sales before today."""
    y = sales[max(first, day - demand.MAX_HISTORY):day]
    position = on_hand + sum(q for _, q in pipeline)
    window = int(math.ceil(lead)) + REVIEW
    m28 = float(y[-28:].mean())

    def fit(q):
        return supplier_terms.fit_quantity(int(math.ceil(max(0.0, q))), inv['pack_size'], inv['min_order_qty'], inv['max_order_qty'])
    if policy == 'fixed reorder point':                       # levels set once, never updated
        return fit(fixed['quantity'] if position <= fixed['reorder_point'] else 0), False
    if policy == 'safety stock':                              # moving-average demand plus `level` safety standard deviations fixed at the start
        return fit(m28 * window + level * fixed['sd'] * math.sqrt(fixed['window']) - position), False
    if policy == 'moving average':
        return fit(m28 * window * level - position), False
    if policy == 'newsvendor':
        margin = (inv['sell_price'] - inv['unit_cost']) * level * inv.get('miss_x', 1.0)
        over = inv['unit_cost'] * (waste_rate + ordering.HOLDING_RATE * inv.get('holding_x', 1.0) * window / 365)
        ratio = margin / (margin + over) if margin + over > 0 else 0.5
        return fit(float(np.quantile(demand.window_totals(y, min(window, demand.MAX_WINDOW)), min(max(ratio, 0.0), 1.0))) - position), False
    if day not in cache:
        cache[day] = _forecast_daily(y)
    costs = ordering.Costs(y, cache[day], lead, inv['supplier_lead_time_std_days'], inv['supplier_on_time_rate'], REVIEW, inv['shelf_life_days'], inv['unit_cost'], inv['sell_price'],
                           zlib.crc32(f"{inv['item_id']}_{inv['store_id']}_{day}".encode()), missed_sale_multiplier=level * inv.get('miss_x', 1.0), holding_multiplier=inv.get('holding_x', 1.0),
                           waste_multiplier=waste_rate / item_costs.typical_waste_rate(inv['shelf_life_days'] or 365))
    worth = costs.units_worth_ordering(position)
    q = fit(worth / inv['fill_rate']) if worth > 0 else 0
    fill = inv['fill_rate']

    def fast_is_cheaper(quantity):
        got = quantity * fill
        return costs.money(position, got, True, paid=quantity)['expected_cost'] < costs.money(position, got, paid=quantity)['expected_cost']
    if policy == 'complete system':
        return _complete(costs, fit, inv, position, q, fast_is_cheaper)
    if not q:
        return 0, False
    return q, fast_is_cheaper(q)


def _complete(costs, fit, inv, position, q, fast_is_cheaper):
    """The optimizer plus what the decision engine adds: the spending limit, and an order instead of "order nothing" when doing nothing breaks the risk limit.
    The risk is the simulation's chance of a missed sale before the next delivery could help (the trained model cannot be used on past days it was trained on)."""
    cost, pack = inv['unit_cost'], inv['pack_size']
    if q * cost > BUDGET:                                           # the most that fits the spending limit
        q = fit(int(BUDGET // (cost * pack)) * pack)
        q = q if q * cost <= BUDGET else 0
    if q or costs.money(position, 0)['stockout_prob'] <= RISK_LIMIT:
        return (q, fast_is_cheaper(q)) if q else (0, False)
    best = None                                                     # the cheapest order, standard or fast, that meets the limit
    for step in range(1, 41):
        quantity = fit(step * pack)
        if quantity * cost > BUDGET:
            break
        for fast in (False, True):
            m = costs.money(position, quantity * inv['fill_rate'], fast, paid=quantity)
            if m['stockout_prob'] <= RISK_LIMIT and (best is None or m['expected_cost'] < best[0]):
                best = (m['expected_cost'], quantity, fast)
    return (best[1], best[2]) if best else (0, False)


def _delivery(inv, key, day, fast):
    """The same luck for every policy: how long an order placed on this day takes, and whether it comes short."""
    rng = np.random.default_rng(zlib.crc32(f'{key}_{day}'.encode()))
    lead = max(1, int(round(rng.normal(inv['base_lead'], inv['supplier_lead_time_std_days']))))
    if rng.random() > inv['supplier_on_time_rate']:
        lead += decision.LATE_DAYS
    short = rng.random() < min(1.0, (1 - inv['fill_rate']) / (1 - decision.SHORT_SHIPMENT))
    wait = supplier_terms.ship_wait_days(inv['order_every_days'], day)
    lead = max(1, math.ceil(lead / 2)) if fast else lead
    return wait + lead, decision.SHORT_SHIPMENT if short else 1.0


def run_series(policy, level, inv, sales, first_sale, waste_rate, cache, start=START):
    key = f"{inv['item_id']}_{inv['store_id']}"
    shelf = inv['shelf_life_days'] or 3650
    history = sales[max(first_sale, start - demand.MAX_HISTORY):start]
    start_stock = int(round(history[-28:].mean() * 14))
    lots = [[start + shelf, start_stock]] if start_stock else []          # oldest first: [expiry day, units]
    mean, sd, lead0 = float(history.mean()), float(history.std()), inv['base_lead']
    fixed = {'reorder_point': mean * (lead0 + REVIEW), 'quantity': supplier_terms.fit_quantity(max(1, int(round(mean * 14))), inv['pack_size'], inv['min_order_qty'], inv['max_order_qty']),
             'sd': sd, 'window': lead0 + REVIEW}
    pipeline = []                                                          # [days until arrival, units]
    totals = dict.fromkeys(('demand', 'sold', 'lost_cost', 'holding_cost', 'expired_cost', 'fast_cost', 'spend', 'stockout_days', 'stock_value_days', 'orders', 'unsold_units'), 0.0)
    for day in range(start, start + DAYS):
        arriving = sum(q for d, q in pipeline if d <= 0)
        pipeline = [[d, q] for d, q in pipeline if d > 0]
        if arriving:
            lots.append([day + shelf, arriving])
        expired = sum(q for expiry, q in lots if expiry <= day)
        lots = [lot for lot in lots if lot[0] > day]
        totals['expired_cost'] += expired * inv['unit_cost']
        totals['unsold_units'] += expired
        if (day - start) % REVIEW == 0:
            lead = inv['base_lead'] + supplier_terms.ship_wait_days(inv['order_every_days'], day)
            q, fast = _order(policy, level, sales, first_sale, day, inv, int(sum(n for _, n in lots)), pipeline, fixed, waste_rate, lead, cache)
            if q:
                days, share = _delivery(inv, key, day, fast)
                received = int(round(q * share))
                pipeline.append([days, received])
                totals['spend'] += received * inv['unit_cost']
                totals['fast_cost'] += received * inv['unit_cost'] * 0.15 if fast else 0.0
                totals['orders'] += 1
        wanted = float(sales[day])
        left = wanted
        for lot in lots:
            take = min(lot[1], left)
            lot[1] -= take
            left -= take
        lots = [lot for lot in lots if lot[1] > 0]
        stock = sum(n for _, n in lots)
        totals['demand'] += wanted
        totals['sold'] += wanted - left
        totals['lost_cost'] += left * (inv['sell_price'] - inv['unit_cost']) * inv.get('miss_x', 1.0)
        totals['stockout_days'] += left > 0
        totals['holding_cost'] += stock * inv['unit_cost'] * decision.HOLDING_RATE * inv.get('holding_x', 1.0) / 365
        totals['stock_value_days'] += stock * inv['unit_cost']
        pipeline = [[d - 1, q] for d, q in pipeline]
    end_extra = max(0.0, sum(n for _, n in lots) - float(sales[start + DAYS - 7:start + DAYS].sum()))
    totals['excess_cost'] = end_extra * inv['unit_cost'] * waste_rate            # surplus still on the shelf at the end
    totals['unsold_units'] += end_extra
    return totals


def apply_scenario(inv, sales, start, scenario):
    """A changed world, told truthfully to every policy: supplier spread and reliability, storage cost, lost-sale cost, and (from `start` on only) how jumpy daily sales are."""
    if not scenario:
        return sales
    if 'lead_std_x' in scenario:
        inv['supplier_lead_time_std_days'] = max(scenario.get('lead_std_min', 0.0), inv['supplier_lead_time_std_days'] * scenario['lead_std_x'])
    if 'on_time' in scenario:
        inv['supplier_on_time_rate'] = scenario['on_time']
    inv['holding_x'], inv['miss_x'] = scenario.get('holding_x', 1.0), scenario.get('miss_x', 1.0)
    if 'sales_noise' in scenario:                                  # the history stays as it was; only the future gets jumpier, with the same average
        rng = np.random.default_rng(zlib.crc32(f"{inv['item_id']}_{inv['store_id']}_noise".encode()))
        sigma = scenario['sales_noise']
        sales = sales.copy()
        sales[start:] = np.round(sales[start:] * rng.lognormal(-sigma ** 2 / 2, sigma, len(sales) - start))
    return sales


def _one_series(job):
    (item, store), start, scenario = job
    data = demand._load()
    inv = get_inventory(item, store)
    inv['base_lead'] = inv['supplier_mean_lead_time_days'] - inv['supplier_ship_wait_days']
    row = data['row_of_key'][f'{item}_{store}']
    sales, first = data['values'][row].astype(float), int(data['first_sale'][row])
    sales = apply_scenario(inv, sales, start, scenario)
    waste_rate = item_costs.waste_rate(item, item.split('_')[0])
    cache = {}                                                 # one forecast per day, shared by all optimizer levels
    return {(policy, level): run_series(policy, level, inv, sales, first, waste_rate, cache, start) for policy, (levels, _) in LEVELS.items() for level in levels}


def _summary(rows):
    total = {k: float(sum(r[k] for r in rows)) for k in rows[0]}
    cost = total['lost_cost'] + total['holding_cost'] + total['expired_cost'] + total['excess_cost'] + total['fast_cost']
    return {'total_cost': round(cost), 'lost_sales_cost': round(total['lost_cost']), 'holding_cost': round(total['holding_cost']),
            'expired_and_excess_cost': round(total['expired_cost'] + total['excess_cost']), 'fast_delivery_cost': round(total['fast_cost']),
            'fill_rate': round(total['sold'] / max(total['demand'], 1), 4), 'stockout_day_rate': round(total['stockout_days'] / (len(rows) * DAYS), 3),
            'average_stock_value': round(total['stock_value_days'] / DAYS), 'order_spend': round(total['spend']), 'orders': int(total['orders']), 'unsold_units': round(total['unsold_units'])}


MATCHED = ('total_cost', 'stockout_day_rate', 'unsold_units', 'expired_and_excess_cost', 'average_stock_value')


def cost_at(rows, fill, key='total_cost'):
    """A policy's cost (or another measure) at a given share of demand sold, read off between its levels. None outside what its levels reach."""
    points = sorted((r['fill_rate'], r[key]) for r in rows)
    if not points[0][0] <= fill <= points[-1][0]:
        return None
    value = float(np.interp(fill, [p[0] for p in points], [p[1] for p in points]))
    return round(value, 4) if key.endswith('rate') else round(value)


def saving_interval(results, subject='optimizer', fills=SAME_FILL, draws=2000, seed=0):
    """How much the saving could move with a different set of products: the products are drawn again with replacement many times.
    Returns {fill: [low, high, share of draws with a saving]} for `subject` against the best simple policy (95% interval). The unit that is drawn again is the product-store series."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(results), (draws, len(results)))
    table = {}
    for policy, (levels, _) in LEVELS.items():
        cost = np.array([[sum(r[(policy, level)][k] for k in ('lost_cost', 'holding_cost', 'expired_cost', 'excess_cost', 'fast_cost')) for level in levels] for r in results])
        sold = np.array([[r[(policy, level)]['sold'] for level in levels] for r in results])
        demanded = np.array([r[(policy, levels[0])]['demand'] for r in results])
        table[policy] = (cost[pick].sum(1), sold[pick].sum(1) / demanded[pick].sum(1)[:, None])          # draws x levels
    out = {}
    for fill in fills:
        savings = []
        for d in range(draws):
            at = {policy: cost_at([{'fill_rate': f, 'total_cost': c} for c, f in zip(cost[d], share[d])], fill)
                  for policy, (cost, share) in table.items() if len(LEVELS[policy][0]) > 1}
            simple = [c for name, c in at.items() if name not in OURS and c is not None]
            if at[subject] is not None and simple:
                savings.append(1 - at[subject] / min(simple))
        if len(savings) >= draws / 2:
            out[f'{fill:g}'] = [float(np.quantile(savings, 0.025)), float(np.quantile(savings, 0.975)), float(np.mean(np.array(savings) > 0))]
    return out


def overlap_fills(levels):
    """Three shares of demand sold that both our policies and the simple ones can reach: from the least our policies sell up to the most the simple ones reach."""
    lows = [min(r['fill_rate'] for r in levels[name]) for name in OURS]
    highs = [max(r['fill_rate'] for r in levels[name]) for name in OURS]
    simple_high = max(max(r['fill_rate'] for r in rows) for name, rows in levels.items() if name not in OURS and len(rows) > 1)
    low, high = math.ceil(max(lows) * 100) / 100, math.floor(min(min(highs), simple_high) * 100) / 100
    return (low,) if high <= low else (low, round((low + high) / 2, 3), high)


def evaluate(n=300, seed=3, start=START, workers=None, progress=print, exclude=(), scenario=None, fills=SAME_FILL):
    from .. import batch
    data = demand._load()
    pairs = batch.pick_pairs(n * 2 + len(exclude), '', seed)
    pairs = [(i, s) for i, s in pairs if (i, s) not in set(exclude)]
    pairs = [(i, s) for i, s in pairs if data['first_sale'][data['row_of_key'][f'{i}_{s}']] <= start - 112 and get_inventory(i, s)['ok']][:n]
    progress(f'  policies: {len(pairs)} series ...')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)        # fork after the data is loaded, so workers share it
        with get_context('fork').Pool(workers) as pool:
            results = pool.map(_one_series, [(pair, start, scenario) for pair in pairs], chunksize=2)
    levels = {policy: [{'level': level, **_summary([r[(policy, level)] for r in results])} for level in tried] for policy, (tried, _) in LEVELS.items()}
    normal = {LABELS.get(policy, policy): next(r for r in levels[policy] if r['level'] == usual) for policy, (_, usual) in LEVELS.items()}
    fills = overlap_fills(levels) if fills == 'auto' else fills
    same = {f'{fill:g}': {policy: cost_at(rows, fill) for policy, rows in levels.items() if len(rows) > 1} for fill in fills}
    matched = {f'{fill:g}': {policy: {key: cost_at(rows, fill, key) for key in MATCHED} for policy, rows in levels.items() if len(rows) > 1} for fill in fills}
    return {'series': len(pairs), 'first_day': start, 'days': DAYS, 'review_days': REVIEW, 'policies': normal, 'levels': levels, 'at_same_fill': same, 'matched': matched,
            'saving_interval': saving_interval(results, fills=fills), 'saving_interval_complete': saving_interval(results, 'complete system', fills)}
