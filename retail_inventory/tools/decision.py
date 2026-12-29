"""Decision tool: compare ordering options by EXPECTED COST under uncertainty and choose one within the business limits.

Business parameters (inputs from the caller, never invented by an agent):
  missed_sale_multiplier  what one missed sale costs, as a multiple of its margin: 1.0 = only the lost margin; 3.0 = also the customers and goodwill lost; 0 = ignore missed sales
  waste_multiplier   1.0 = the item's own waste rate from data/synthetic/item_costs.csv (about 33-39% of unit cost for 10-14 day foods, 18% for 30 days, 5% for year-long items),
                     charged on leftover beyond next week's sales; 2.0 = twice as costly. Not a number a person has to know: the data supplies it
  max_stockout_prob  risk limit: chance of losing at least 1 unit in the window
  order_budget       an order above this needs human approval
  expedite_premium   extra cost per unit as a share of unit cost for a faster delivery (lead time halved)
"""
import math
import zlib

import numpy as np

from .. import item_costs, ordering, stockout_model, supplier_terms
from . import forecast as demand
from . import inventory as inventory_tools

N_SCENARIOS = 2000
SERVICE_LEVELS = (0.8, 0.9, 0.95)
HOLDING_RATE = 0.25
LATE_DAYS = 5
SHORT_SHIPMENT = 0.8        # a short delivery brings this share of the order
SEARCH_STEPS = 60           # order sizes tried when a service target is set or a cost curve is asked for


def _costs(item_id, store_id, inv, y, fc, review_days, demand_factor=1.0, **settings):
    """The 2,000 imagined futures of one item today (the same item always gets the same ones)."""
    return ordering.Costs(y * demand_factor, np.asarray(fc['forecast_daily']) * demand_factor, inv['supplier_mean_lead_time_days'], inv['supplier_lead_time_std_days'],
                          inv['supplier_on_time_rate'], int(review_days), inv.get('shelf_life_days'), inv['unit_cost'], inv['sell_price'],
                          zlib.crc32(f'{item_id}_{store_id}'.encode()), **settings)


def simulated_stockout_probabilities(item_id, store_id, options, review_days=7):
    """The what-if scenarios' chance of a stockout for each (quantity, expedite) option, on the same futures decide_order uses.
    Returns a list of numbers between 0 and 1, or None when there is no answer. (Used to compare the simulation with the trained model.)"""
    inv = inventory_tools.get_inventory(item_id, store_id)
    y, error = demand._history(item_id, store_id, demand.today())
    if not inv['ok'] or error:
        return None
    fc = demand.forecast_demand(item_id, store_id)
    if not fc['ok']:
        return None
    costs = _costs(item_id, store_id, inv, y, fc, review_days)
    position = inv['on_hand'] + inv['on_order_units']
    return [costs.money(position, q * inv.get('fill_rate', 1.0), bool(e))['stockout_prob'] for q, e in options]


def stockout_probability_if_no_order(item_id, store_id, review_days=7):
    """Chance that at least one sale is lost before a new order could help, if nothing is ordered. None when there is no answer."""
    out = simulated_stockout_probabilities(item_id, store_id, [(0, False)], review_days)
    return None if out is None else out[0]


def delivery_choices(options, chosen, lead_mean, budget, limit):
    """The best plan with standard delivery and the best with fast delivery, side by side, so a manager can choose.
    Each is the recommended order when that is of its kind; else the cheapest one (by estimated cost) that fits the budget and keeps the
    risk inside the limit, or failing that the cheapest that fits the budget. `options` are sorted by estimated cost."""
    plans = []
    for kind, fast in (('standard', False), ('fast', True)):
        if chosen['expedite'] == fast:
            pick = chosen
        else:
            pool = [o for o in options if o['expedite'] == fast]
            within = [o for o in pool if o['order_cost'] <= budget]
            safe = [o for o in within if o['stockout_prob'] <= limit]
            pick = (safe or within or sorted(pool, key=lambda o: o['order_cost']) or [None])[0]
        if pick is None:
            continue
        plans.append({'delivery': kind, **{k: pick[k] for k in ('option', 'order_qty', 'order_cost', 'stockout_prob', 'expected_cost', 'lost_margin', 'waste_cost', 'holding_cost', 'expedite_cost', 'expected_lost_units')},
                      'arrives_in_days': round(float(max(1, math.ceil(lead_mean / 2)) if fast else lead_mean), 1),
                      'within_budget': pick['order_cost'] <= budget, 'recommended': pick is chosen})
    return plans


def best_value_safer(chosen, options, limit):
    """The order inside the risk limit that lowers the chance of running out the most for each extra dollar, or None.
    (Extra units that arrive as late as the first ones barely help, so fast delivery often wins.)"""
    safer = [o for o in options if o['order_qty'] > 0 and o['stockout_prob'] <= limit]
    return max(safer, default=None, key=lambda o: (chosen['stockout_prob'] - o['stockout_prob']) / max(o['order_cost'] - chosen['order_cost'], 0.01))


def decide_order(item_id, store_id, review_days=7, lead_time_buffer_std=1.0, waste_multiplier=1.0,
                 max_stockout_prob=0.6, order_budget=1500.0, expedite_premium=0.15, missed_sale_multiplier=1.0, compare_qty=None, risk_model='trained',
                 demand_factor=1.0, extra_lead_days=0, holding_multiplier=1.0, target_service_level=None, search_grid=False, manager_above=50.0):
    """Compare ordering options (nothing, the best-balance quantity, cover expected demand, service levels 0.8/0.9/0.95, each standard or expedited)
    by expected cost (missed sales + units that would expire + storage + fast delivery) over many demand and lead-time scenarios,
    and choose the cheapest one inside the budget. Says when a human must approve: over budget, or a chance of running out above the limit
    on an order that costs more than `manager_above`.
    The chance of running out (stockout_prob) comes from a model trained on real later sales when it applies (4 to 14 days between orders), else from the simulation;
    the money figures always come from the simulation. 'risk_source' in the answer says which.
    compare_qty and risk_model ('trained' or 'simulation') are not in the agent menu: price another quantity for reports; choose the risk source.
    demand_factor and extra_lead_days are for "what if" questions only (also not in the menu): sales this many times the forecast, supplier this many days slower, storage this many times as costly.
    target_service_level (0.5 to 0.999): the chance of NOT running out the business wants; the choice is then the cheapest order size that reaches it
    (many sizes are tried, not only the standard options). search_grid=True adds those sizes to the options (for a cost curve)."""
    for name, value, low, high in (('review_days', review_days, 1, demand.MAX_WINDOW), ('waste_multiplier', waste_multiplier, 0, 100), ('missed_sale_multiplier', missed_sale_multiplier, 0, 50), ('max_stockout_prob', max_stockout_prob, 0, 1),
                                   ('order_budget', order_budget, 0, None), ('expedite_premium', expedite_premium, 0, None), ('lead_time_buffer_std', lead_time_buffer_std, 0, None)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value < low or (high is not None and value > high):
            return {'ok': False, 'error': f'{name} must be a number' + (f' between {low} and {high}' if high is not None else f' >= {low}') + f', got {value!r}'}
    if not demand.real_number(demand_factor) or not (0.1 <= demand_factor <= 5):
        return {'ok': False, 'error': f'demand_factor must be a number between 0.1 and 5, got {demand_factor!r}'}
    if not demand.whole_number(extra_lead_days) or not (0 <= extra_lead_days <= 30):
        return {'ok': False, 'error': f'extra_lead_days must be a whole number from 0 to 30, got {extra_lead_days!r}'}
    if not demand.real_number(holding_multiplier) or not (0 <= holding_multiplier <= 100):
        return {'ok': False, 'error': f'holding_multiplier must be a number between 0 and 100, got {holding_multiplier!r}'}
    if target_service_level is not None and (not demand.real_number(target_service_level) or not (0.5 <= target_service_level <= 0.999)):
        return {'ok': False, 'error': f'target_service_level must be a number between 0.5 and 0.999, got {target_service_level!r}'}
    if risk_model not in ('trained', 'simulation'):
        return {'ok': False, 'error': f"risk_model must be 'trained' or 'simulation', got {risk_model!r}"}
    if compare_qty is not None:
        if not demand.real_number(compare_qty) or compare_qty != int(compare_qty) or not (0 <= compare_qty <= 1_000_000):
            return {'ok': False, 'error': f'compare_qty must be a whole number of units from 0 to 1000000, got {compare_qty!r}'}
        compare_qty = int(compare_qty)
    if not isinstance(item_id, str) or not isinstance(store_id, str):
        return {'ok': False, 'error': 'item_id and store_id must be text, e.g. FOODS_3_090 and CA_3'}
    inv = inventory_tools.get_inventory(item_id, store_id)
    if not inv['ok']:
        return inv
    y, error = demand._history(item_id, store_id, demand.today())
    if error:
        return demand._fail(error)
    fc = demand.forecast_demand(item_id, store_id)
    if not fc['ok']:
        return fc
    warn = list(fc['warnings'])
    base_window = min(demand.MAX_WINDOW, int(math.ceil(inv['supplier_mean_lead_time_days'])) + int(review_days))
    if extra_lead_days:
        inv = {**inv, 'supplier_mean_lead_time_days': inv['supplier_mean_lead_time_days'] + int(extra_lead_days)}
    lead_mean, lead_std, on_time = inv['supplier_mean_lead_time_days'], inv['supplier_lead_time_std_days'], inv['supplier_on_time_rate']
    E = min(demand.MAX_WINDOW, int(math.ceil(lead_mean)) + int(review_days))
    if E < math.ceil(lead_mean) + int(review_days):
        warn.append(f'window_capped: lead time + review is more than {demand.MAX_WINDOW} days')
    if E > demand.HORIZON:
        warn.append(f'long_window: days beyond {demand.HORIZON} use the last forecast week repeated and an uncalibrated range')
    cat = item_id.split('_')[0]
    waste_rate = item_costs.waste_rate(item_id, cat)
    limit = max_stockout_prob if target_service_level is None else min(max_stockout_prob, round(1 - target_service_level, 4))

    forecast_total = float(np.sum(demand.daily_for_window(fc['forecast_daily'], E))) * demand_factor
    # how much more (or less) a what-if expects to sell than the plain forecast; 0 for a normal request
    what_if_extra = forecast_total - float(np.sum(demand.daily_for_window(fc['forecast_daily'], base_window)))
    what_if = demand_factor != 1 or bool(extra_lead_days)
    costs = _costs(item_id, store_id, inv, y, fc, review_days, demand_factor, missed_sale_multiplier=missed_sale_multiplier,
                   waste_multiplier=waste_multiplier * item_costs.relative_to_typical(item_id, cat, inv.get('shelf_life_days')), holding_multiplier=holding_multiplier)

    pack = inv['pack_size']
    position = inv['on_hand'] + inv['on_order_units']
    candidates = [('no_order', None, 0)]
    expected_q = max(0, math.ceil((forecast_total - position) / pack) * pack) if forecast_total > position else 0
    fill = inv.get('fill_rate', 1.0)
    worth = costs.units_worth_ordering(position)                   # expected units still worth having
    best_q = int(math.ceil(worth / fill / pack) * pack) if worth > 0 else 0
    candidates.append(('best_balance', None, best_q))
    unit_price = inv['unit_cost']
    if best_q * unit_price > order_budget:                         # the most that fits the spending limit, so "nothing" is never the only choice
        candidates.append(('most_within_budget', None, int(order_budget // (unit_price * pack)) * pack))
    candidates.append(('cover_expected_demand', None, expected_q))
    for level in SERVICE_LEVELS:
        rec = inventory_tools.recommend_order(item_id, store_id, service_level=level, review_days=review_days,
                                              lead_time_buffer_std=lead_time_buffer_std)
        if not rec['ok']:
            return rec
        qty = max(0, math.ceil((rec['order_qty'] + what_if_extra) / pack) * pack) if what_if else rec['order_qty']
        candidates.append((f'service_{level:g}', level, qty))
        warn += [w for w in rec['warnings'] if w not in warn]

    def accepted(q):
        return supplier_terms.fit_quantity(q, pack, inv.get('min_order_qty', 0), inv.get('max_order_qty', 100000))
    candidates = [(name, level, accepted(q)) for name, level, q in candidates]
    if search_grid or target_service_level is not None:
        top = max(max(q for _, _, q in candidates) * 1.5, forecast_total * 3 - position, pack * 5)
        candidates += [('custom', None, accepted(int(round(q)))) for q in np.linspace(0, top, SEARCH_STEPS)[1:]]

    options = []
    seen = set()
    for name, level, q in candidates:
        for expedite in ([False] if q == 0 else [False, True]):
            key = (q, expedite)
            if key in seen:
                continue
            seen.add(key)
            result = costs.money(position, q * fill, expedite, expedite_premium, paid=q)
            options.append({'option': name + ('+expedite' if expedite else ''), 'order_qty': int(q), 'expedite': expedite,
                            'order_cost': round(q * inv['unit_cost'] * (1 + (expedite_premium if expedite else 0)), 2),
                            **{k: round(v, 3) for k, v in result.items()}})
    options.sort(key=lambda o: o['expected_cost'])
    compared = None
    if compare_qty is not None:
        compared = {'order_qty': int(compare_qty), 'order_cost': round(compare_qty * inv['unit_cost'], 2),
                    **{k: round(v, 3) for k, v in costs.money(position, compare_qty * fill, paid=compare_qty).items()}}

    risk_source = 'simulation'
    if risk_model == 'trained':
        fill = inv.get('fill_rate', 1.0)                       # the model sees the quantity that is expected to arrive
        pairs = [(o['order_qty'] * fill, o['expedite']) for o in options] + ([(int(compare_qty) * fill, False)] if compared else [])
        probs, why = stockout_model.option_probabilities(item_id, store_id, inv, y * demand_factor, int(review_days), pairs)
        if probs is None:
            warn.append(f'trained_risk_model_not_used: {why}; the risk check uses the simulation')
        else:
            risk_source = 'trained_model'
            for o, p in zip(options, probs):
                o['stockout_prob_simulated'], o['stockout_prob'] = o['stockout_prob'], round(p, 3)
            if compared:
                compared['stockout_prob_simulated'], compared['stockout_prob'] = compared['stockout_prob'], round(probs[-1], 3)

    within_budget = [o for o in options if o['order_cost'] <= order_budget]
    cheapest = options[0]
    reasons, risk_reasons = [], []            # risk_reasons only matter when real money is spent
    if target_service_level is not None:
        feasible = [o for o in within_budget if o['stockout_prob'] <= limit]
        if feasible:
            chosen = feasible[0]
        else:
            chosen = min(within_budget or options, key=lambda o: (o['stockout_prob'], o['expected_cost']))
            reasons.append(f"no option within budget keeps the stockout probability under {limit}: chose the lowest risk within budget")
    else:
        chosen = (within_budget or sorted(options, key=lambda o: (o['order_cost'], o['expected_cost'])))[0]
        if cheapest['order_cost'] > order_budget:
            reasons.append(f"the cheapest option on expected cost ({cheapest['option']}, order cost {cheapest['order_cost']}) is above the budget {order_budget}")
        safer_than_nothing = next((o for o in within_budget if o['order_qty'] > 0 and o['stockout_prob'] <= limit), None)
        if chosen['order_qty'] == 0 and chosen['stockout_prob'] > limit and safer_than_nothing:
            # "order nothing" with the shelf likely to run empty is not an answer: recommend the cheapest order that meets the limit, and let a person confirm
            risk_reasons.append(f"ordering nothing costs least ({chosen['expected_cost']}) but has stockout probability {chosen['stockout_prob']}, above the limit {limit}: "
                           f"the cheapest order within the limit is recommended ({safer_than_nothing['expected_cost']})")
            chosen = safer_than_nothing
        elif chosen['stockout_prob'] > limit:                      # the choice stays cost-based; a person decides whether to accept the risk
            risk_reasons.append(f"the cheapest option ({chosen['option']}) has stockout probability {chosen['stockout_prob']}, above the limit {limit}")
            safer = best_value_safer(chosen, within_budget, limit)
            if safer:                                                                         # give the manager the alternative, not only the problem
                risk_reasons.append(f"a safer option ({safer['option']}) orders {safer['order_qty']} units for {safer['order_cost']} with stockout probability {safer['stockout_prob']}")
    if not within_budget:
        reasons.append('no option fits the budget')
    waived = []
    if risk_reasons and chosen['order_cost'] <= manager_above:        # a small order is not worth a manager's time
        waived = risk_reasons
    else:
        reasons += risk_reasons
    status = 'needs_approval' if reasons else ('order' if chosen['order_qty'] > 0 else 'no_order')
    margin = (inv['sell_price'] - inv['unit_cost']) * missed_sale_multiplier       # what one missed sale costs
    leftover_cost = inv['unit_cost'] * (waste_rate * waste_multiplier + HOLDING_RATE * E / 365)
    return {'ok': True, 'item_id': item_id, 'store_id': store_id, 'cutoff_day': fc['cutoff_day'], 'series_class': fc['series_class'],
            'window_days': E, 'inventory_position': position, 'units_worth_ordering': worth, 'expected_demand_window': round(forecast_total, 1),
            'implied_service_level_from_costs': round(margin / (margin + leftover_cost), 3) if margin + leftover_cost > 0 else 0.0,
            'chosen': chosen, 'delivery_choices': delivery_choices(options, chosen, lead_mean, order_budget, limit), 'status': status, 'reasons': reasons, 'waived_reasons': waived, 'manager_above': manager_above, 'options': options, 'risk_source': risk_source,
            'compared': compared, 'pack_size': pack, 'lead_time_mean_days': lead_mean, 'lead_time_std_days': lead_std,
            'waste_rate': waste_rate, 'shelf_life_days': inv.get('shelf_life_days'),
            'supplier_on_time_rate': on_time, 'risk_limit': limit, 'target_service_level': target_service_level,
            'supplier_terms': {k: inv.get(k) for k in ('fill_rate', 'min_order_qty', 'max_order_qty', 'order_every_days', 'supplier_ship_wait_days')}, 'warnings': warn}


demand.TOOLS['decide_order'] = {
    'function': decide_order, 'description': decide_order.__doc__,
    'parameters': {'item_id': {'type': 'string', 'description': 'e.g. FOODS_3_090'},
                   'store_id': {'type': 'string', 'description': 'e.g. CA_3'},
                   'review_days': {'type': 'integer', 'description': 'days between orders, default 7'},
                   'lead_time_buffer_std': {'type': 'number', 'description': 'extra lead time in supplier std units'},
                   'waste_multiplier': {'type': 'number', 'description': "cost of leftover stock as a multiple of the item's own waste rate from the data, 1 = the data"},
                   'max_stockout_prob': {'type': 'number', 'description': 'risk limit'},
                   'order_budget': {'type': 'number', 'description': 'above this a human must approve'},
                   'target_service_level': {'type': 'number', 'description': 'wanted chance of not running out, e.g. 0.95'},
                   'expedite_premium': {'type': 'number', 'description': 'extra cost share for fast delivery'},
                   'missed_sale_multiplier': {'type': 'number', 'description': 'cost of one missed sale as a multiple of its margin, 1 = only the lost margin'}}}
