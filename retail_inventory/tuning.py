"""Tuning report for "the cost of a missed sale" (missed_sale_multiplier).

Runs the decision for a sample of series at several multiplier values (everything else identical) and shows the trade-off side by side:
order spend, how many orders need a manager, the chance of running out, and (on this demo data, which has real later sales) what REALLY would have happened.
Nobody can measure what a lost customer costs, so the report also shows which multiplier would have been cheapest in real money
if a missed sale cost 1x, 2x, 3x or 5x its margin.
"""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config, item_costs, report, stock, stockout_model
from .tools import forecast as demand
from .tools.decision import HOLDING_RATE, decide_order

DEFAULT_MULTIPLIERS = (0, 1, 2, 3, 5, 10)
TRUE_COSTS = (1, 2, 3, 5)              # "if a missed sale really costs this many times its margin"
DECISION_SETTINGS = ('review_days', 'lead_time_buffer_std', 'waste_multiplier', 'max_stockout_prob', 'order_budget', 'expedite_premium')


def mult_label(x, default=1):
    """A multiplier in business terms: '1x (profit only)', '3x (profit + upset customers)'."""
    meaning = 'ignore missed sales' if x == 0 else 'profit only' if x == 1 else 'profit + upset customers' if x > 1 else 'less than the profit'
    return f'{x:g}x ({meaning}' + (', default)' if x == default else ')')


def sample_pairs(n, stores='', seed=0, held_out_only=True):
    """n random (item, store) series. By default only items the stockout model never saw in training, so the 'real' columns are an honest test."""
    from . import batch
    pairs = batch.pick_pairs(10 ** 6, stores, seed)                   # every eligible series, shuffled by the seed
    if held_out_only:
        pairs = [p for p in pairs if stockout_model.is_test_item(p[0])]
    return pairs[:n]


def _inventory_table():
    inv = pd.read_csv(config.SYNTHETIC_DIR / 'inventory_snapshot.csv')
    return inv.set_index(['item_id', 'store_id'])


def decide_all(pairs, multipliers, settings=None):
    """One decision per series per multiplier. Returns {multiplier: DataFrame of chosen options}; series the tool cannot answer are left out."""
    settings = {k: v for k, v in (settings or {}).items() if k in DECISION_SETTINGS}
    inv = _inventory_table()
    out = {}
    for m in multipliers:
        rows = []
        for item, store in pairs:
            d = decide_order(item, store, missed_sale_multiplier=m, **settings)
            if not d['ok']:
                continue
            c = d['chosen']
            margin = float(inv.loc[(item, store), 'sell_price'] - inv.loc[(item, store), 'unit_cost'])
            rows.append({'item_id': item, 'store_id': store, 'status': d['status'], 'qty': c['order_qty'], 'expedite': bool(c['expedite']), 'order_cost': c['order_cost'],
                         'stockout_prob': c['stockout_prob'], 'sim_lost_units': c['expected_lost_units'], 'margin': margin,
                         'sim_other_cost': c['waste_cost'] + c['holding_cost'] + c['expedite_cost'], 'risk_source': d['risk_source']})
        out[m] = pd.DataFrame(rows)
    return out


def replay(frame, settings=None):
    """What really happened to these orders, replaying the real sales that followed the cutoff day by day (this demo data has them; a live system would not).
    Returns (frame with real_lost_units, real_other_cost, real_stockout), or None when the window is longer than the 28 real days we have."""
    settings = settings or {}
    review_days = int(settings.get('review_days', stockout_model.REVIEW_DAYS))
    arrays = stockout_model.load_arrays()
    index = {(i, s): n for n, (i, s) in enumerate(zip(arrays['ids']['item_id'], arrays['ids']['store_id']))}
    pos = np.array([index[(i, s)] for i, s in zip(frame['item_id'], frame['store_id'])])
    a = stockout_model.subset(arrays, pos)
    window = np.ceil(a['lead_mean']).astype(int) + review_days
    if window.max() > demand.HORIZON:
        return None
    qty, expedite = frame['qty'].to_numpy(float), frame['expedite'].to_numpy(bool)
    lead = stockout_model.sample_delivery_days(np.random.default_rng(3), a['lead_mean'], a['lead_std'], a['on_time'], False)
    arrival = np.where(expedite, np.maximum(1, np.ceil(lead / 2)), lead)
    stock, lost, future = a['on_hand'].copy(), np.zeros(len(qty)), a['future']
    for d in range(1, int(window.max()) + 1):
        stock = stock + np.where((a['arrives'] == d) & (a['on_order'] > 0), a['on_order'], 0) + np.where(arrival == d, qty, 0)
        sold = np.where(d <= window, np.minimum(future[:, d - 1], stock), 0)
        lost += np.where(d <= window, future[:, d - 1] - sold, 0)
        stock = stock - sold
    following = np.array([future[i, w:w + 7].sum() * 7 / max(1, min(7, future.shape[1] - w)) if w < future.shape[1] else future[i, -7:].sum() for i, w in enumerate(window)])
    inv = _inventory_table().loc[list(zip(frame['item_id'], frame['store_id']))]
    unit_cost = inv['unit_cost'].to_numpy()
    waste_rate = np.array([item_costs.waste_rate(i, c) for i, c in zip(frame['item_id'], inv['cat_id'])])
    waste = np.maximum(stock - following, 0) * unit_cost * waste_rate * settings.get('waste_multiplier', 1.0)
    holding = stock * unit_cost * HOLDING_RATE * window / 365
    premium = np.where(expedite, qty * unit_cost * settings.get('expedite_premium', 0.15), 0)
    out = frame.copy()
    out['real_lost_units'], out['real_other_cost'], out['real_stockout'] = lost, waste + holding + premium, lost >= 1
    return out


@lru_cache(maxsize=8)
@stock.starting_day()                    # decisions and replay must use the same day, so the kept answer never goes out of date
def _tune_cached(n, stores, seed, multipliers, settings_json, held_out_only, do_replay):
    pairs = sample_pairs(n, stores, seed, held_out_only)
    settings = json.loads(settings_json)
    decided = decide_all(pairs, multipliers, settings)
    if not all(len(decided[m]) for m in multipliers):
        raise ValueError('the decision tool could not answer for any of the sampled series')
    rows, replayed = [], True
    for m in multipliers:
        f = decided[m]
        r = replay(f, settings) if do_replay else None
        replayed = replayed and r is not None
        rows.append((m, f, r))
    summary, totals = [], []
    for m, f, r in rows:
        row = {'multiplier': m, 'series': len(f), 'needs_approval': int((f['status'] == 'needs_approval').sum()), 'orders': int((f['qty'] > 0).sum()),
               'order_spend': float(f['order_cost'].sum()), 'avg_qty': float(f['qty'].mean()), 'predicted_stockout_rate': float(f['stockout_prob'].mean())}
        if replayed:
            row.update(real_stockout_rate=float(r['real_stockout'].mean()), real_lost_units=float(r['real_lost_units'].sum()))
            lost_money, other = float((r['real_lost_units'] * r['margin']).sum()), float(r['real_other_cost'].sum())
        else:
            lost_money, other = float((f['sim_lost_units'] * f['margin']).sum()), float(f['sim_other_cost'].sum())
        row['other_cost'] = other
        summary.append(row)
        totals.append({'multiplier': m, **{f'u={u}': lost_money * u + other for u in TRUE_COSTS}})
    if not summary or not all(len(f) for _, f, _ in rows):
        raise ValueError('the decision tool could not answer for any of the sampled series')
    return pd.DataFrame(summary).set_index('multiplier'), pd.DataFrame(totals).set_index('multiplier'), replayed, len(pairs)


def check_multipliers(values):
    """The sorted, de-duplicated multipliers, or a ValueError saying what is wrong (2 to 8 numbers, each 0 to 20)."""
    try:
        clean = {float(v) for v in values}
    except (TypeError, ValueError):
        raise ValueError('multipliers must be numbers')
    if not all(0 <= v <= 20 for v in clean):                    # also false for nan
        raise ValueError('every multiplier must be between 0 and 20')
    if not (2 <= len(clean) <= 8):
        raise ValueError('give 2 to 8 different multipliers to compare')
    return tuple(sorted(int(v) if v == int(v) else v for v in clean))


def tune(n=200, stores='', multipliers=DEFAULT_MULTIPLIERS, settings=None, seed=0, held_out_only=True, do_replay=True):
    """Returns a dict with the trade-off table ('summary'), the cost table ('costs'), whether real outcomes were replayed, and what was asked.
    Raises ValueError (with a plain message) for bad multipliers or when no series match."""
    multipliers = check_multipliers(multipliers)
    if not sample_pairs(1, stores, seed, held_out_only):
        raise ValueError(f"no series match stores starting with {stores!r}" + (' (among items the stockout model did not train on)' if held_out_only else ''))
    summary, costs, replayed, size = _tune_cached(int(n), stores, int(seed), multipliers, json.dumps(settings or {}, sort_keys=True), held_out_only, do_replay)
    return {'summary': summary, 'costs': costs, 'replayed': replayed, 'series': size, 'stores': stores, 'multipliers': multipliers, 'settings': settings or {}, 'held_out_only': held_out_only}


def build_blocks(result):
    """The same block types as the item report, so it can be shown as text, HTML, markdown or JSON."""
    s, c, replayed = result['summary'], result['costs'], result['replayed']
    m = [x for x in result['multipliers']]
    default = 1 if 1 in m else m[0]
    stores = result['stores'] or 'all stores'
    used = {**{'review_days': 7, 'waste_multiplier': 1.0, 'max_stockout_prob': 0.6, 'order_budget': 1500.0, 'expedite_premium': 0.15}, **{k: v for k, v in result['settings'].items() if v is not None}}
    B = [('h1', 'How much extra stock to hold to avoid empty shelves'),
         ('p', f"We decided {result['series']} series ({stores}) once for each value of 'cost of a missed sale' ({', '.join(f'{x:g}x' for x in m)} the profit on the item; 1x = profit only, 3x = profit + upset customers), "
               f"with everything else the same: {used['review_days']:g} days between orders, risk limit {used['max_stockout_prob']:.0%}, spending limit {report._money(used['order_budget'])}, "
               f"unsold stock at {used['waste_multiplier']:g}x normal cost. A higher value means 'a missed sale hurts more', so the decision orders more. "
               'This comparison always uses the starting stock (day 1913), not the stock of today, so it can be checked against the sales that followed.'),
         ('h2', 'The trade-off')]
    header = ['Cost of a missed sale', 'Need a manager', 'Order spend', 'Avg order (units)', 'Predicted chance of running out']
    if replayed:
        header += ['Really ran out', 'Units really missed']
    rows = []
    for x in m:
        r = s.loc[x]
        row = [mult_label(x), f"{int(r['needs_approval'])} of {int(r['series'])}", report._money(r['order_spend']), f"{r['avg_qty']:.1f}", f"{r['predicted_stockout_rate']:.0%}"]
        if replayed:
            row += [f"{r['real_stockout_rate']:.0%}", f"{r['real_lost_units']:,.0f}"]
        rows.append(row)
    B.append(('table', header, rows, m.index(default)))
    y_col = 'real_stockout_rate' if replayed else 'predicted_stockout_rate'
    B.append(('tradeoff_chart', [(x, float(s.loc[x, 'order_spend']), float(s.loc[x, y_col])) for x in m], 'Really ran out' if replayed else 'Chance of running out (predicted)'))
    best = {u: min(m, key=lambda x: c.loc[x, f'u={u}']) for u in TRUE_COSTS}
    B.append(('h2', 'What would each setting have cost in money?' if replayed else 'What would each setting cost in money? (simulated, not replayed)'))
    cost_rows = []
    for x in m:
        cost_rows.append([mult_label(x)] + [report._money(c.loc[x, f'u={u}']) for u in TRUE_COSTS])
    B.append(('table', ['Setting used'] + [f'If a missed sale really costs {u}x' for u in TRUE_COSTS], cost_rows, m.index(default)))
    B.append(('note', f"Total cost of {result['series']} series = missed sales + unsold stock + storage + fast delivery"
                      + (', from replaying the real sales that followed.' if replayed else ', from the simulation.') + ' Lower is better. The cheapest setting if a missed sale really costs '
                      + ', '.join(f'{u}x: {best[u]:g}x' for u in TRUE_COSTS) + ". With a sample this size, differences of a few percent between neighbouring settings are within noise."))
    bullets = []
    lo, hi = default, max(m)
    if hi != lo:
        a, b = s.loc[lo], s.loc[hi]
        change = f" ({b['order_spend'] / a['order_spend'] - 1:+.0%})" if a['order_spend'] > 0 else ''
        line = (f"Going from {lo:g}x to {hi:g}x adds {report._money(b['order_spend'] - a['order_spend'])} of orders{change} and cuts the orders waiting for a manager from "
                f"{int(a['needs_approval'])} to {int(b['needs_approval'])}")
        line += (f"; the share of series that really ran out falls from {a['real_stockout_rate']:.0%} to {b['real_stockout_rate']:.0%}." if replayed
                 else f"; the predicted chance of running out falls from {a['predicted_stockout_rate']:.0%} to {b['predicted_stockout_rate']:.0%}.")
        bullets.append(line)
    spread = {u: (c.loc[default, f'u={u}'] - c[f'u={u}'].min()) / c[f'u={u}'].min() for u in TRUE_COSTS if c[f'u={u}'].min() > 0}
    bullets.append(f"In money the choice is flat near the best value: keeping the default {default:g}x costs at most {max(spread.values(), default=0):.0%} more than the cheapest setting, whatever a missed sale really costs "
                   f"(between {min(TRUE_COSTS)}x and {max(TRUE_COSTS)}x its margin). The setting matters more for spend, stockouts and how many orders reach a manager than for total cost.")
    bullets.append('Pick the value that matches how much a lost customer is worth to you; if unsure, start at 1x to 2x. If too many orders wait for a manager, a higher value or a higher risk limit both reduce the queue.')
    B.append(('h2', 'How to read this'))
    B.append(('bullets', bullets))
    B.append(('note', ('Replayed on the real sales that followed the cutoff day of this demo data (a live system has no such future, only the predicted columns). ' if replayed else '')
                      + ('Only items the stockout model never trained on. ' if result['held_out_only'] else 'Includes items the stockout model trained on, so the real columns look slightly better than they should. ')
                      + 'Stock levels, delivery times and unsold-stock rates are synthetic or assumed; the real cost of a lost customer was not measured, which is why it is a setting.'))
    return B


def build_tuning_report(fmt='html', **kwargs):
    result = tune(**kwargs)
    blocks = build_blocks(result)
    if fmt == 'html':
        return report.to_html(blocks)
    if fmt == 'markdown':
        return report.to_markdown(blocks)
    if fmt == 'json':
        return json.dumps({'summary': json.loads(result['summary'].reset_index().to_json(orient='records')), 'costs': json.loads(result['costs'].reset_index().to_json(orient='records')),
                           'replayed': result['replayed'], 'series': result['series']}, indent=2)
    return report.to_text(blocks)

