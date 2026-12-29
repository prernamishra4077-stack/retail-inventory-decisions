"""A plain-language report for one recommendation, built by CODE from the tool results (no language model, so every number is grounded).
Written for someone who has never seen the system: verdict first, a one-line summary of what it is based on, a short story of why,
a small comparison, and everything technical (all settings, how the risk was checked, the basic-rule comparison) last, inside 'Technical details'."""
import html
import inspect
import json
import textwrap

from . import plain, stockout_model
from .tools import forecast as demand
from .tools.decision import decide_order
from .tools.inventory import get_inventory, recommend_order


def _money(x):
    return f'${x:,.2f}'


# name -> (plain label, formatter, who uses it, plain meaning)
SETTINGS = {
    'review_days': ('Days the order should last', lambda v: f'{v:g} days', 'both',
                    'After the delivery arrives, the order should be enough for this many days (until you can order again). 7 = weekly ordering, 30 = monthly.'),
    'service_level': ('Safety level of the basic rule', lambda v: f'{v:.0%}', 'basic rule only',
                      'The basic rule orders enough to cover demand this share of the time, whatever unsold stock costs.'),
    'missed_sale_multiplier': ('Cost of a missed sale', lambda v: f'{v:g}x its margin', 'recommendation only',
                               'What one missed sale costs, as a multiple of the margin on that item. 1 = only the profit lost; 3 = also the customers and goodwill you lose (so you order more); 0 = ignore missed sales.'),
    'waste_multiplier': ('Cost of unsold stock', lambda v: f'{v:g}x the usual for this item', 'recommendation only',
                         ("How expensive it is to be left with unsold units. 1 = the usual for this item, taken from our data (it depends on shelf life: about 33-39% of the unit cost "
                          "for 10-14 day foods, 18% for 30 days, 5% for items that last a year). Change it only for a what-if. Higher = order less.")),
    'max_stockout_prob': ('Highest acceptable chance of selling out', lambda v: f'{v:.0%}', 'recommendation only',
                          'If every option has a higher chance of selling out than this, a manager must approve. 100% = no limit.'),
    'order_budget': ('Spending limit per order', _money, 'recommendation only',
                     'An order that costs more than this needs a manager. 0 = every real order needs approval.'),
    'expedite_premium': ('Surcharge for fast delivery', lambda v: f'{v:.0%}', 'recommendation only',
                         'Fast delivery arrives in about half the time and costs this much extra (share of the unit cost).'),
    'lead_time_buffer_std': ('Delivery safety margin', lambda v: f'{v:g}', 'basic rule only',
                             "Extra days added for late deliveries, in units of the supplier's usual spread. The recommendation simulates late deliveries instead."),
}

GLOSSARY = [
    ('Basic rule', 'a basic safety-stock rule: order enough to cover demand a chosen share of the time (for example 90%). It does not weigh what unsold stock costs.'),
    ('Recommendation', 'tries many ways to order and picks the one where you may lose the least money, inside your limits.'),
    ('Money you may lose', 'average, over 2,000 what-if scenarios (different sales and different delivery delays), of: cost of the sales we missed + cost of unsold units + storage + fast-delivery surcharge.'),
    ('Chance of selling out', 'the chance that at least one customer finds the shelf empty before the next order arrives. It comes from a model trained on real later sales (or, when that model does not apply, from the 2,000 what-if scenarios).'),
    ('Stock you have', 'units on the shelf plus units already ordered and on their way.'),
]


def _defaults():
    out = {}
    for fn in (recommend_order, decide_order):
        for name, p in inspect.signature(fn).parameters.items():
            if p.default is not inspect.Parameter.empty and name in SETTINGS:
                out.setdefault(name, p.default)
    return out


def _plain_option(name, qty):
    return plain.option_text(name, qty)


def _label(name, qty):
    """Short label for a table cell: 'Order 40 units, fast delivery' or 'Do not order'."""
    return 'Do not order' if qty == 0 or str(name).startswith('no_order') else f'Order {qty} units' + (', fast delivery' if plain.is_fast(name) else '')


def build_blocks(item_id, store_id, settings=None):
    """Blocks: ('h1', t), ('h2', t), ('p', t), ('bullets', [t]), ('defs', [(name, tag, detail)]), ('table', header, rows, highlight_row),
    ('verdict', status, title, text), ('kpis', [(label, value, sub, tone)]), ('note', t), ('details', title, [blocks]). Returns (blocks, status) or (error message, None)."""
    given = {k: v for k, v in (settings or {}).items() if k in SETTINGS and v is not None}
    used = {**_defaults(), **given}
    analyst_args = {k: used[k] for k in ('service_level', 'review_days', 'lead_time_buffer_std')}
    decision_args = {k: used[k] for k in ('review_days', 'lead_time_buffer_std', 'waste_multiplier', 'missed_sale_multiplier', 'max_stockout_prob', 'order_budget', 'expedite_premium')}
    inv = get_inventory(item_id, store_id)
    rec = recommend_order(item_id, store_id, **analyst_args)
    if not (inv['ok'] and rec['ok']):
        return f"No report: {(inv if not inv['ok'] else rec).get('error')}", None
    dec = decide_order(item_id, store_id, compare_qty=rec['order_qty'], **decision_args)
    if not dec['ok']:
        return f"No report: {dec.get('error')}", None
    ch, cmp_, pack = dec['chosen'], dec['compared'], inv['pack_size']
    E, lead = dec['window_days'], dec['lead_time_mean_days']
    position, expected = dec['inventory_position'], dec['expected_demand_window']
    review = int(used['review_days'])
    B = []

    # ---- verdict
    B.append(('h1', f'Should we reorder {item_id} at {store_id}?'))
    if dec['status'] == 'needs_approval':
        title = f"Order {ch['order_qty']} units, but a manager must approve it first" if ch['order_qty'] else 'A manager must decide: no safe option is inside your limits'
    elif ch['order_qty'] == 0:
        title = 'No need to order now'
    else:
        title = f"Yes: order {ch['order_qty']} units now"
    B.append(('verdict', dec['status'], title,
              f"{_plain_option(ch['option'], ch['order_qty'])}. You pay the supplier {_money(ch['order_cost'])}. "
              f"The order is planned to cover the next {E} days {plain.delivery_days(lead, review)}."))

    cover = min(100, round(100 * position / expected)) if expected else 100
    limit_ok = ch['stockout_prob'] <= used['max_stockout_prob']
    B.append(('kpis', [
        ('Recommended order', f"{ch['order_qty']} units", f"you pay {_money(ch['order_cost'])}", 'warn' if dec['status'] == 'needs_approval' else 'good'),
        ('Stock covers', f'{cover}%', f"of the {expected:.0f} units expected in {E} days", 'good' if cover >= 100 else 'warn'),
        ('Chance of selling out', f"{ch['stockout_prob']:.0%}", f"your limit is {used['max_stockout_prob']:.0%}", 'good' if limit_ok else 'bad'),
        ('Supplier on time', f"{dec['supplier_on_time_rate']:.0%}", f"delivers in about {lead:g} days", 'good' if dec['supplier_on_time_rate'] >= 0.85 else 'warn'),
        ('Cost of unsold stock', _money(ch['waste_cost'] + ch['holding_cost']), f"on average {ch['expected_leftover_units']:.0f} units left over", 'good' if ch['waste_cost'] + ch['holding_cost'] <= ch['lost_margin'] else 'warn'),
    ]))

    # ---- what this is based on, in one line (the full list of settings is under Technical details)
    defaults = _defaults()
    basis = f"{review:g} days between orders, a {_money(used['order_budget'])} spending limit, at most {used['max_stockout_prob']:.0%} chance of selling out"
    changed = [f"{SETTINGS[n][0].lower()}: {SETTINGS[n][1](used[n])}" for n in given if n not in ('review_days', 'order_budget', 'max_stockout_prob') and given[n] != defaults.get(n)]
    B.append(('p', f"Based on: {basis}." + (f" Also changed from the usual: {'; '.join(changed)}." if changed else '') + ' All settings are listed under Technical details at the end.'))

    # ---- the short story
    B.append(('h2', 'Why this answer, in short'))
    gap = expected - position
    story = [
        f"What you have: {inv['on_hand']} units on the shelf" + (f" and {inv['on_order_units']} on order" if inv['on_order_units'] else '') +
        f". Based on past sales we expect to sell about {expected:.0f} units in the next {E} days, so the stock covers {min(100, round(100 * position / expected)) if expected else 100}% of that"
        + (f" and about {gap:.0f} units are missing." if gap > 0 else '.'),
        f"What we compared: {len(dec['options'])} ways of ordering (nothing, just enough for the expected sales, or more for extra safety, each with normal or fast delivery). "
        f"For each one we ran 2,000 what-if scenarios (different sales, different delivery delays) and added up the money lost to empty shelves and to unsold stock.",
    ]
    others = [o for o in dec['options'] if not (o['option'] == ch['option'] and o['order_qty'] == ch['order_qty'])]
    nxt = others[0] if others else None
    if dec['status'] == 'needs_approval':
        story.append("Why a manager must approve: " + '; '.join(plain.reason_text(r) for r in dec['reasons']) + '.')
    else:
        story.append(f"Why this one: of all {len(dec['options'])} options it is where you may lose the least money, {_money(ch['expected_cost'])}"
                     + (f". The next best, '{_plain_option(nxt['option'], nxt['order_qty']).lower()}', would cost {_money(nxt['expected_cost'])}." if nxt else '.'))
    story.append(f"The risk that remains: there is a {ch['stockout_prob']:.0%} chance that the shelf runs empty before the next order arrives "
                 f"(your limit is {used['max_stockout_prob']:.0%}: " + ('within it' if ch['stockout_prob'] <= used['max_stockout_prob'] else 'above it') + f"). "
                 f"The supplier is on time {dec['supplier_on_time_rate']:.0%} of the time" + (', which is low.' if dec['supplier_on_time_rate'] < 0.85 else '.'))
    if E > demand.HORIZON:
        story.append(f"Be careful: this plans {E} days ahead. We forecast {demand.HORIZON} days directly; the rest repeats the last forecast week, and the safety ranges for such long periods were not tested against history. Treat the numbers as rough.")
    B.append(('bullets', story))

    # ---- will we run out? and what if we have too much?
    def unsold_cost(o):
        return o['waste_cost'] + o['holding_cost']

    none = next((o for o in dec['options'] if o['option'] == 'no_order'), None)
    risk_rows = []
    if none is not None and ch['option'] != 'no_order':
        risk_rows.append(('Do not order', none))
    risk_rows.append((f"Recommended ({ch['order_qty']} units)", ch))
    choices = dec.get('delivery_choices', [])
    if len(choices) > 1:
        B.append(('h2', 'Your choice: standard or fast delivery'))
        B.append(('table', ['Delivery', 'Units', 'You pay', 'Arrives in about', 'Chance of running out', plain.MONEY_LOST],
                  [[c['delivery'].title() + (' (recommended)' if c['recommended'] else ''), c['order_qty'], _money(c['order_cost']) + ('' if c['within_budget'] else ' (over your limit)'),
                    f"{c['arrives_in_days']:g} days" if c['order_qty'] else '-', f"{c['stockout_prob']:.0%}", _money(c['expected_cost'])] for c in choices],
                  next((i for i, c in enumerate(choices) if c['recommended']), None)))
        B.append(('note', f"Fast delivery halves the waiting time and costs {used['expedite_premium']:.0%} extra on the units. "
                           "With the recommended row you may lose the least money while meeting your settings; choose the other one if running out matters more to you than that."))
    header, lost_rows, when_fast = plain.money_lost_table(dec)
    B.append(('h2', 'What does "money you may lose" mean?'))
    B.append(('p', plain.MONEY_LOST_EXPLAINED))
    B.append(('table', header, lost_rows, len(lost_rows) - 1))
    if when_fast:
        B.append(('note', when_fast))
    B.append(('h2', 'Will we run out of stock? And what if we have too much?'))
    story2 = []
    if none is not None and ch['option'] != 'no_order':
        story2.append(f"Running out: if you order nothing, there is a {none['stockout_prob']:.0%} chance that at least one customer finds the shelf empty in the next {E} days. "
                      f"With the recommended order this drops to {ch['stockout_prob']:.0%} (your limit is {used['max_stockout_prob']:.0%}).")
    else:
        story2.append(f"Running out: there is a {ch['stockout_prob']:.0%} chance that at least one customer finds the shelf empty in the next {E} days (your limit is {used['max_stockout_prob']:.0%}).")
    trained = dec.get('risk_source') == 'trained_model'
    summary = stockout_model.model_summary() if trained else None
    story2.append("How we estimate this: " + ("from what really happened after past orders for thousands of similar items, using today's stock, the order, recent sales and the supplier."
                                              if trained else "from 2,000 what-if scenarios built from this item's own past sales and the supplier's delivery times."))
    story2.append(f"On average we expect to miss about {ch['expected_lost_units']:.0f} units of sales; counted as lost profit (and anything extra you set for a missed sale) that is {_money(ch['lost_margin'])}.")
    story2.append(f"Having too much: on average {ch['expected_leftover_units']:.0f} units are left unsold at the end of the window "
                  f"(worth {_money(ch['expected_leftover_units'] * inv['unit_cost'])} at cost). The cost of that unsold stock is {_money(unsold_cost(ch))}: "
                  f"{_money(ch['waste_cost'])} for units likely to pass their shelf life (stock that sells later is not waste) + {_money(ch['holding_cost'])} storage.")
    sim_short = ch.get('stockout_prob_sim', ch['stockout_prob'])
    if ch['expected_leftover_units'] >= 1 and 0.05 <= sim_short <= 0.95 and ch.get('leftover_if_surplus', 0) >= 1:
        story2.append(f"That is an average of two different outcomes. In our what-if scenarios about {sim_short:.0%} run out at some point (about {ch['lost_units_if_short']:.0f} units of sales missed), "
                      f"and the other {1 - sim_short:.0%} miss no sale and end with about {ch['leftover_if_surplus']:.0f} units left. You will not end up with the average itself.")
    if trained and abs(ch['stockout_prob'] - ch.get('stockout_prob_sim', ch['stockout_prob'])) > 0.20:
        higher = ch['stockout_prob_sim'] > ch['stockout_prob']
        story2.append(f"The two risk estimates disagree here: the trained model says {ch['stockout_prob']:.0%} but the what-if scenarios say {ch['stockout_prob_sim']:.0%}. "
                      f"The scenarios are {'more pessimistic' if higher else 'more optimistic'}, so the money figures (units missed, unsold stock) {'lean towards running out' if higher else 'lean towards surplus'} compared with the percentage above. "
                      + (" On items it had never seen, the trained model's percentages were closer to what really happened than the scenarios' (details at the end), so rely on the percentage and treat the money figures as rough."
                         if summary and summary.get('brier_model') is not None and summary['brier_model'] < summary['brier_simulation'] else ' Treat the money figures as rough.'))
    B.append(('bullets', story2))
    B.append(('table', ['Choice', 'Chance of running out', 'Units we expect to miss', 'Cost of missed sales', 'Units left unsold', 'Value of unsold units (at cost)', 'Cost of unsold stock'],
              [[label, f"{o['stockout_prob']:.0%}", f"{o['expected_lost_units']:.1f}", _money(o['lost_margin']), f"{o['expected_leftover_units']:.1f}",
                _money(o['expected_leftover_units'] * inv['unit_cost']), _money(unsold_cost(o))] for label, o in risk_rows],
              1 if len(risk_rows) > 1 and risk_rows[0][0] == 'Do not order' else 0))
    B.append(('note', 'These are predictions, not certainties. The money figures are averages over 2,000 what-if scenarios built from this item\'s own past sales (scaled to the forecast) '
                      'and the supplier\'s delivery times, so they are less precise than the chance of running out.'))

    # ---- how much would a missed sale have to cost to justify more stock?
    margin_unit = inv['sell_price'] - inv['unit_cost']
    mult = used['missed_sale_multiplier']

    def other_costs(o):
        return o['waste_cost'] + o['holding_cost'] + o['expedite_cost']

    def break_even_line(label, o):
        extra, avoided = other_costs(o) - other_costs(ch), ch['expected_lost_units'] - o['expected_lost_units']
        head = f"{label[0].upper()}{label[1:]} ({o['order_qty']} units, {o['order_qty'] - ch['order_qty']} more)"
        if avoided <= 0.005:
            return f'{head} would not avoid any missed sales on average, so no price on a missed sale would justify it.'
        if extra <= 0:
            return f'{head} avoids about {avoided:.1f} missed units and does not add unsold-stock cost, so it is already better on cost; only your risk limit or budget keeps it out.'
        need = extra / avoided
        return (f"{head} adds {_money(extra)} of unsold-stock, storage and delivery cost and avoids about {avoided:.1f} missed units, so it would pay for itself only if one missed sale cost more than "
                f"{_money(need)} ({need / margin_unit:.1f}x the margin of {_money(margin_unit)}).")
    bigger = [o for o in dec['options'] if not o['expedite'] and o['order_qty'] > ch['order_qty']]
    next_larger = min(bigger, key=lambda o: o['order_qty']) if bigger and not ch['expedite'] else None
    if margin_unit > 0 and next_larger:
        B.append(('h2', 'How much would a missed sale have to cost to justify more stock?'))
        now = (f"Right now one missed sale is counted at {_money(margin_unit * mult)} ({mult:g}x the margin of {_money(margin_unit)}): the profit you lose"
               + (', plus the customers and goodwill you lose' if mult > 1 else ' and nothing else' if mult == 1 else ', less than that') + '.')
        B.append(('bullets', [now, break_even_line('the next larger order', next_larger)]))
        B.append(('note', "Change 'Cost of a missed sale' if you believe a missed sale costs more (customers who do not come back) or less than this. A higher number moves the recommendation towards larger orders."))

    # ---- small comparison
    B.append(('h2', 'The main choices side by side'))
    rows = []

    def row(label, o):
        rows.append([label, o['order_qty'], _money(o['order_cost']), f"{o['stockout_prob']:.0%}", f"{o['expected_leftover_units']:.0f}", _money(o['expected_cost'])])
    no_order = next((o for o in dec['options'] if o['option'] == 'no_order'), None)
    if no_order is not None and ch['option'] != 'no_order':
        row('Do not order', no_order)
    row('RECOMMENDED: ' + _label(ch['option'], ch['order_qty']), ch)
    B.append(('table', ['Choice', 'Units', 'You pay', 'Chance of selling out', 'Units left unsold', plain.MONEY_LOST], rows, 1 if no_order is not None and ch['option'] != 'no_order' else 0))
    B.append(('note', plain.MONEY_LOST_EXPLAINED))

    # ---- where the cost comes from, cost vs risk, and would other cover days change the answer
    parts = [('lost_margin', 'Cost of missed sales', '#b42318'), ('waste_cost', 'Unsold stock written off', '#b45309'),
             ('holding_cost', 'Storage', '#6b7280'), ('expedite_cost', 'Fast-delivery surcharge', '#2563eb')]
    loss_rows = []
    if no_order is not None and ch['option'] != 'no_order':
        loss_rows.append(('Do not order', no_order))
    loss_rows.append((f"Recommended ({ch['order_qty']} units)", ch))
    B.append(('h2', 'Where the money is lost'))
    B.append(('loss_chart', [(label, [round(o.get(k, 0.0), 2) for k, _, _ in parts]) for label, o in loss_rows], [(name, color) for _, name, color in parts]))
    B.append(('h2', 'Every option: cost against risk'))
    B.append(('options_chart', [(o['order_qty'], o['order_cost'], o['stockout_prob'], o['option'].endswith('+expedite')) for o in dec['options']],
              next(n for n, o in enumerate(dec['options']) if o['option'] == ch['option'] and o['order_qty'] == ch['order_qty']),
              used['order_budget'], used['max_stockout_prob']))
    days = sorted({7, 14, 30, review})
    sens, shown_days = [], []
    for d in days:
        o = dec if d == review else decide_order(item_id, store_id, **{**decision_args, 'review_days': d})
        if o['ok']:
            c = o['chosen']
            shown_days.append(d)
            sens.append([f'{d} days' + (' (your choice)' if d == review else ''), f"{o['window_days']} days", _label(c['option'], c['order_qty']),
                         _money(c['order_cost']), f"{c['stockout_prob']:.0%}", 'manager must approve' if o['status'] == 'needs_approval' else 'ok'])
    if len(sens) > 1:
        B.append(('h2', 'Would a different number of days change the answer?'))
        B.append(('table', ['Days the order should last', 'Planning window', 'Recommended', 'You pay', 'Chance of selling out', 'Approval'], sens, shown_days.index(review)))
        B.append(('note', 'Same settings, only the number of days changes. Plans beyond 28 days are rough (see the limits note).'))

    # ---- technical details
    D = []
    D.append(('h2', 'All settings behind this answer'))
    D.append(('defs', [(f"{SETTINGS[n][0]}: {SETTINGS[n][1](used[n])}", ('you set this' if n in given else 'default') + ' - ' + SETTINGS[n][2], SETTINGS[n][3]) for n in SETTINGS]))
    D.append(('h2', 'The numbers behind it'))
    D.append(('bullets', [
        f"Stock: {inv['on_hand']} on hand + {inv['on_order_units']} on order = {position}. Sold in packs of {pack}. "
        f"Cost {_money(inv['unit_cost'])} per unit, sold at {_money(inv['sell_price'])} (margin {_money(inv['sell_price'] - inv['unit_cost'])}).",
        f"Supplier {inv['supplier_id']}: delivers in {lead:g} days on average (+-{dec['lead_time_std_days']}); a late delivery is assumed to arrive 5 days later.",
        "Unsold stock: only a unit that passes its shelf life is lost, and then at about its full cost"
        + (f" (shelf life {dec['shelf_life_days']} days)" if dec.get('shelf_life_days') else '') + ', plus storage; this comes from our cost data for the item.',
        f"Sales pattern: '{dec['series_class']}'. Forecast for the {E}-day window: {expected} units.",
        f"Planning window = {lead:g} days delivery + {review} days the order should last = {E} days (the basic rule adds a safety margin: {rec['window_days']} days).",
    ] + [plain.flag_text(f) for f in rec.get('flags', [])] + [plain.warning_text(w) for w in dec.get('warnings', [])]))
    if trained:
        D.append(('h2', 'How the chance of selling out was checked'))
        text = ("The chance of selling out comes from a model trained on about {n} item-store series, using only facts known on the day of the order (stock, the order, recent sales, supplier). "
                "The what-if simulation, for comparison, says {sim:.0%} for the recommended choice.")
        text = text.format(n=f"{summary['trained_series']:,}" if summary and summary.get('trained_series') else 'many', sim=ch['stockout_prob_simulated'])
        if summary and summary.get('brier_model') is not None:
            closer = summary['brier_model'] < summary['brier_simulation']
            text += (f" On {summary['held_out_series']:,} series it had never seen, checked against real later sales, its chances were "
                     + ('closer to what really happened than the simulation' if closer else 'no closer to what really happened than the simulation')
                     + f" (Brier score {summary['brier_model']:.3f} against {summary['brier_simulation']:.3f}, lower is better): on average the simulation said {summary['simulation_mean']:.0%}, "
                     f"the model {summary.get('model_mean', summary['actual_rate']):.0%}, and the real rate was {summary['actual_rate']:.0%}.")
        D.append(('p', text))
    else:
        why = next((w.split(': ', 1)[1].split(';')[0] for w in dec.get('warnings', []) if w.startswith('trained_risk_model_not_used')), None)
        D.append(('p', 'The chance of selling out comes from the 2,000 what-if scenarios' + (f' (the trained model was not used: {why})' if why else '') + '.'))
    D.append(('h2', 'All options tested'))
    all_rows, chosen_idx = [], None
    for n, o in enumerate(dec['options']):
        if o['option'] == ch['option'] and o['order_qty'] == ch['order_qty']:
            chosen_idx = n
        row = [_plain_option(o['option'], o['order_qty']), o['order_qty'], _money(o['order_cost']), f"{o['stockout_prob']:.0%}", f"{o['expected_leftover_units']:.1f}", _money(o['expected_cost'])]
        if trained:
            row.insert(4, f"{o['stockout_prob_simulated']:.0%}")
        all_rows.append(row)
    header = ['Option', 'Units', 'You pay', 'Chance of selling out', 'Units left unsold', plain.MONEY_LOST]
    if trained:
        header.insert(4, 'Chance from the what-if simulation')
    D.append(('table', header, all_rows, chosen_idx))

    # how this compares with the basic safety-stock rule
    diff = cmp_['expected_cost'] - ch['expected_cost']
    D.append(('h2', 'How this compares to a basic safety-stock rule'))
    if cmp_['order_qty'] == ch['order_qty']:
        D.append(('p', f"A basic rule (cover demand {used['service_level']:.0%} of the time, ignoring what unsold stock costs) gives the same quantity, {cmp_['order_qty']} units."))
    else:
        if diff > 0.005:
            why = (f"The basic rule only asks 'how much covers demand {used['service_level']:.0%} of the time?' and ignores what unsold stock costs. "
                   f"Ordering {cmp_['order_qty']} units would make selling out less likely ({ch['stockout_prob']:.0%} -> {cmp_['stockout_prob']:.0%}), "
                   f"but on average {cmp_['expected_leftover_units']:.0f} units would stay unsold (against {ch['expected_leftover_units']:.0f}). "
                   f"Those extra unsold units cost more than the sales they protect, so the money you may lose is {_money(cmp_['expected_cost'])} instead of {_money(ch['expected_cost'])}.")
        else:
            why = (f"The basic rule would cost about {_money(-diff)} less, but the recommendation must stay inside your limits "
                   f"(selling-out limit {used['max_stockout_prob']:.0%}, spending limit {_money(used['order_budget'])}), so it chose the cheapest option inside them.")
        D.append(('p', why))
        D.append(('table', ['', f"Recommendation ({ch['order_qty']} units)", f"Basic rule ({cmp_['order_qty']} units)"], [
            ['You pay the supplier', _money(ch['order_cost']), _money(cmp_['order_cost'])],
            ['Chance of selling out', f"{ch['stockout_prob']:.0%}", f"{cmp_['stockout_prob']:.0%}"],
            ['Units we could not sell (average)', f"{ch['expected_lost_units']:.1f}", f"{cmp_['expected_lost_units']:.1f}"],
            ['Units left unsold (average)', f"{ch['expected_leftover_units']:.1f}", f"{cmp_['expected_leftover_units']:.1f}"],
            ['Cost of missed sales', _money(ch['lost_margin']), _money(cmp_['lost_margin'])],
            ['Cost of unsold stock + storage', _money(ch['waste_cost'] + ch['holding_cost']), _money(cmp_['waste_cost'] + cmp_['holding_cost'])],
            ['MONEY YOU MAY LOSE', _money(ch['expected_cost']), _money(cmp_['expected_cost'])],
        ], None))
        D.append(('p', f"How the basic rule gets {rec['order_qty']}: demand to cover at {used['service_level']:.0%} over {rec['window_days']} days = {rec['units_to_cover_window']} units "
                       f"(plain forecast {rec['expected_demand_window']}); minus the {rec['inventory_position']} you have = "
                       f"{max(0, rec['order_up_to'] - rec['inventory_position']):.1f}; rounded up to packs of {pack}."))
        if margin_unit > 0 and cmp_['order_qty'] > ch['order_qty'] and not (next_larger and next_larger['order_qty'] == cmp_['order_qty']):
            D.append(('p', break_even_line("the basic rule's number", cmp_)))
    D.append(('p', f"With these costs the 'economic' safety level is about {dec['implied_service_level_from_costs']:.0%} (margin / (margin + cost of an unsold unit)); the basic rule was set to {used['service_level']:.0%}."))
    D.append(('h2', 'Terms'))
    D.append(('defs', [(t, '', d) for t, d in GLOSSARY]))
    B.append(('details', 'Technical details (click to open)', D))
    B.append(('note', "Limits: supplier delivery times, costs and unsold-stock rates are assumptions (made-up data), the what-if scenarios reuse this item's own past sales, and the forecast is one number per day"
                      + (". Days beyond 28 are extrapolated from the last forecast week and are not backtested" if E > demand.HORIZON else '')
                      + ". Use the numbers to compare options, not as a promise of money saved."))
    return B, dec['status']


def to_markdown(blocks):
    """Markdown: paste into Slack, Teams, a ticket, or save next to the audit log."""
    out = []
    for b in blocks:
        kind = b[0]
        if kind == 'h1':
            out += [f'# {b[1]}', '']
        elif kind == 'h2':
            out += [f'## {b[1]}', '']
        elif kind == 'verdict':
            out += [f'> **{b[2]}**  ', f'> {b[3]}', '']
        elif kind == 'kpis':
            out += ['| ' + ' | '.join(k[0] for k in b[1]) + ' |', '|' + '---|' * len(b[1]), '| ' + ' | '.join(f'**{k[1]}**<br>{k[2]}' for k in b[1]) + ' |', '']
        elif kind == 'options_chart':
            out += ['*(the cost-against-risk chart is in the HTML version)*', '']
        elif kind == 'tradeoff_chart':
            out += ['*(the spend-against-risk chart is in the HTML version)*', '']
        elif kind == 'loss_chart':
            out += [f'- {label}: ' + (', '.join(f'{name} {_money(v)}' for (name, _), v in zip(b[2], values) if v > 0) or 'no cost') + f' = **{_money(sum(values))}**' for label, values in b[1]] + ['']
        elif kind == 'p':
            out += [b[1], '']
        elif kind == 'note':
            out += [f'*{b[1]}*', '']
        elif kind == 'bullets':
            out += [f'- {t}' for t in b[1]] + ['']
        elif kind == 'defs':
            out += [f'- **{n}**' + (f' _({t})_' if t else '') + f': {d}' for n, t, d in b[1]] + ['']
        elif kind == 'details':
            out += ['---', '### ' + b[1].replace(' (click to open)', ''), ''] + to_markdown(b[2]).splitlines() + ['']
        elif kind == 'table':
            out += ['| ' + ' | '.join(str(c) for c in b[1]) + ' |', '|' + '---|' * len(b[1])]
            out += [('| ' + ' | '.join((f'**{c}**' if n == b[3] else str(c)) for c in r) + ' |') for n, r in enumerate(b[2])] + ['']
    return '\n'.join(out).rstrip() + '\n'


def _svg_loss(rows, legend):
    left, width, bar, gap = 200, 640, 26, 14
    top = 8
    scale = (width - left - 90) / max(max(sum(v) for _, v in rows), 0.01)
    h = top + len(rows) * (bar + gap) + 30
    out = [f'<svg viewBox="0 0 {width} {h}" role="img" aria-label="Money you may lose, split into its parts for each choice" style="width:100%;max-width:{width}px">']
    for n, (label, values) in enumerate(rows):
        y = top + n * (bar + gap)
        out.append(f'<text x="{left - 8}" y="{y + bar / 2 + 4}" text-anchor="end" font-size="13" fill="#1f2933">{html.escape(label)}</text>')
        x = left
        for (name, color), v in zip(legend, values):
            if v > 0:
                out.append(f'<rect x="{x:.1f}" y="{y}" width="{max(v * scale, 1):.1f}" height="{bar}" fill="{color}"><title>{html.escape(name)}: {_money(v)}</title></rect>')
                x += v * scale
        out.append(f'<text x="{x + 6:.1f}" y="{y + bar / 2 + 4}" font-size="13" font-weight="600" fill="#1f2933">{_money(sum(values))}</text>')
    lx = 8
    used_parts = [(name, color) for n, (name, color) in enumerate(legend) if any(values[n] > 0 for _, values in rows)]
    for name, color in used_parts:
        out.append(f'<rect x="{lx}" y="{h - 16}" width="11" height="11" fill="{color}"/><text x="{lx + 15}" y="{h - 6}" font-size="11" fill="#556">{html.escape(name)}</text>')
        lx += 30 + 6.2 * len(name)
    return ''.join(out) + '</svg>'


def _svg_options(options, chosen, budget, limit):
    left, right, top, bottom, width, height = 54, 20, 14, 44, 640, 300
    xmax = max(o[1] for o in options)
    if budget <= xmax * 1.5:
        xmax = max(xmax, budget)
    xmax = max(xmax * 1.1, 1.0)

    def px(v):
        return left + v / xmax * (width - left - right)

    def py(p):
        return top + (1 - p) * (height - top - bottom)
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Order cost against chance of selling out for every option" style="width:100%;max-width:{width}px">']
    for tick in (0, 0.25, 0.5, 0.75, 1):
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{py(tick):.1f}" y2="{py(tick):.1f}" stroke="#e5e9ed"/><text x="{left - 6}" y="{py(tick) + 4:.1f}" text-anchor="end" font-size="11" fill="#556">{tick:.0%}</text>')
    for i in range(5):
        v = xmax * i / 4
        out.append(f'<text x="{px(v):.1f}" y="{height - bottom + 16}" text-anchor="middle" font-size="11" fill="#556">{_money(v).replace(".00", "")}</text>')
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 6}" text-anchor="middle" font-size="12" fill="#1f2933">what you pay the supplier</text>')
    out.append(f'<text x="12" y="{(top + height - bottom) / 2}" font-size="12" fill="#1f2933" transform="rotate(-90 12 {(top + height - bottom) / 2})" text-anchor="middle">chance of selling out</text>')
    out.append(f'<line x1="{left}" x2="{width - right}" y1="{py(limit):.1f}" y2="{py(limit):.1f}" stroke="#b42318" stroke-dasharray="6 4"/><text x="{width - right}" y="{py(limit) - 4:.1f}" text-anchor="end" font-size="11" fill="#b42318">your risk limit {limit:.0%}</text>')  # noqa: E501
    if budget <= xmax:
        out.append(f'<line x1="{px(budget):.1f}" x2="{px(budget):.1f}" y1="{top}" y2="{height - bottom}" stroke="#b45309" stroke-dasharray="6 4"/><text x="{px(budget) + 4:.1f}" y="{top + 11}" font-size="11" fill="#b45309">spending limit {_money(budget).replace(".00", "")}</text>')  # noqa: E501
    for n, (qty, cost, prob, fast) in enumerate(options):
        inside = cost <= budget and prob <= limit
        color = '#1b7f3b' if n == chosen else ('#4b5563' if inside else '#b42318')
        tip = f'{qty} units{", fast delivery" if fast else ""}: pay {_money(cost)}, {prob:.0%} chance of selling out' + ('' if inside else ' (outside your limits)')
        shape = (f'<rect x="{px(cost) - 7:.1f}" y="{py(prob) - 7:.1f}" width="14" height="14" fill="{color}"' if n == chosen else
                 f'<circle cx="{px(cost):.1f}" cy="{py(prob):.1f}" r="5" fill="{color if inside else "#fff"}" stroke="{color}" stroke-width="2"')
        out.append(f'{shape}><title>{html.escape(tip)}</title>' + ('</rect>' if n == chosen else '</circle>'))
        at_edge = px(cost) > width - 95                                     # a label near the right edge is written to the left of its point
        anchor = ' text-anchor="end"' if at_edge else ''
        label = f'{qty} (fast)' if fast else str(qty)
        out.append(f'<text x="{px(cost) + (-9 if at_edge else 9):.1f}" y="{py(prob) - 8:.1f}"{anchor} font-size="11" fill="#1f2933">{label}</text>')
    out.append('</svg>')
    out.append('<p class="note" style="border:0;margin-top:0">Green square = recommended. Grey = inside your limits. Red outline = outside your limits. Numbers are units; (fast) = fast delivery.</p>')
    return ''.join(out)


def _svg_tradeoff(points, ylabel):
    """Each setting of the multiplier as a point: order spend (x) against how often we still run out (y). Moving right buys safety."""
    left, right, top, bottom, width, height = 58, 24, 16, 46, 640, 280
    xs, ys = [p[1] for p in points], [p[2] for p in points]
    x0, x1 = min(xs), max(xs)
    x1 = x1 if x1 > x0 else x0 + 1
    y1 = max(max(ys) * 1.15, 0.05)

    def px(v):
        return left + (v - x0) / (x1 - x0) * (width - left - right - 40) + 10

    def py(v):
        return top + (1 - v / y1) * (height - top - bottom)
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Order spend against how often we still run out, for each cost-of-a-missed-sale setting" style="width:100%;max-width:{width}px">']
    for i in range(5):
        v = y1 * i / 4
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#e5e9ed"/><text x="{left - 6}" y="{py(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#556">{v:.0%}</text>')
        xv = x0 + (x1 - x0) * i / 4
        out.append(f'<text x="{px(xv):.1f}" y="{height - bottom + 16}" text-anchor="middle" font-size="11" fill="#556">${xv:,.0f}</text>')
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 6}" text-anchor="middle" font-size="12" fill="#1f2933">order spend (more to the right)</text>')
    out.append(f'<text x="12" y="{(top + height - bottom) / 2}" font-size="12" fill="#1f2933" transform="rotate(-90 12 {(top + height - bottom) / 2})" text-anchor="middle">{html.escape(ylabel)}</text>')
    out.append('<polyline fill="none" stroke="#9aa5b1" stroke-width="2" points="' + ' '.join(f'{px(p[1]):.1f},{py(p[2]):.1f}' for p in points) + '"/>')
    for m, spend, rate in points:
        color = '#1b7f3b' if m == 1 else '#1f2933'
        out.append(f'<circle cx="{px(spend):.1f}" cy="{py(rate):.1f}" r="{7 if m == 1 else 5}" fill="{color}"><title>{m:g}x the margin: spend {_money(spend)}, {rate:.0%}</title></circle>')
        out.append(f'<text x="{px(spend) + 9:.1f}" y="{py(rate) - 8:.1f}" font-size="12" font-weight="600" fill="#1f2933">{m:g}x</text>')
    return ''.join(out) + '</svg><p class="note" style="border:0;margin-top:0">Each point is one setting of the cost of a missed sale; the green one is the default (1x).</p>'


def _wrap(text, indent=0, width=96):
    return textwrap.fill(text, width=width, initial_indent=' ' * indent, subsequent_indent=' ' * indent)


def to_text(blocks):
    """Plain text, about 100 columns: readable in a terminal."""
    out = []
    for b in blocks:
        kind = b[0]
        if kind == 'h1':
            out += ['=' * 98, b[1].upper(), '=' * 98, '']
        elif kind == 'h2':
            out += ['', b[1], '-' * len(b[1])]
        elif kind == 'kpis':
            out += ['  ' + '   |   '.join(f'{k[0]}: {k[1]} ({k[2]})' for k in b[1]), '']
        elif kind == 'options_chart':
            out += ['  (the cost-against-risk chart is in the HTML version; every option is listed under Technical details)', '']
        elif kind == 'tradeoff_chart':
            out += ['  (the spend-against-risk chart is in the HTML version; the table above has the same numbers)', '']
        elif kind == 'loss_chart':
            out += [f'  {label}: ' + (', '.join(f'{name} {_money(v)}' for (name, _), v in zip(b[2], values) if v > 0) or 'no cost') + f'  = {_money(sum(values))}' for label, values in b[1]] + ['']
        elif kind == 'verdict':
            out += ['>>> ' + b[2].upper(), _wrap(b[3], 4), '']
        elif kind in ('p', 'note'):
            out += [_wrap(b[1]), '']
        elif kind == 'bullets':
            out += [textwrap.fill(t, width=96, initial_indent='  * ', subsequent_indent='    ') for t in b[1]] + ['']
        elif kind == 'defs':
            for name, tag, detail in b[1]:
                out += [f'  {name}' + (f'   [{tag}]' if tag else ''), _wrap(detail, 6)]
            out.append('')
        elif kind == 'details':
            out += ['', '#' * 98, b[1].replace(' (click to open)', '').upper(), '#' * 98, to_text(b[2]).rstrip('\n'), '']
        elif kind == 'table':
            header, rows, chosen = b[1], b[2], b[3]
            cells = [[str(c) for c in header]] + [[str(c) for c in r] for r in rows]
            widths = [max(len(r[i]) for r in cells) for i in range(len(header))]

            def line(r, mark=''):
                return '  ' + ' | '.join(c.ljust(widths[i]) if i == 0 else c.rjust(widths[i]) for i, c in enumerate(r)) + mark
            out += [line(cells[0]), '  ' + '-+-'.join('-' * w for w in widths)]
            out += [line(r, '   <==' if n == chosen else '') for n, r in enumerate(cells[1:])]
            out.append('')
    return '\n'.join(out).rstrip() + '\n'


CSS = """:root{color-scheme:light}body{background:#fff;font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#1f2933;line-height:1.55;font-size:16px}
h1{font-size:1.6rem;margin-bottom:8px}h2{font-size:1.15rem;margin-top:26px;border-bottom:1px solid #d9dee3;padding-bottom:4px}
.verdict{border-left:8px solid;padding:12px 16px;background:#f6f8fa;margin:12px 0;font-size:1.05rem}.verdict b{font-size:1.35rem}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:.93rem}th,td{border:1px solid #d9dee3;padding:6px 9px;text-align:right}
th:first-child,td:first-child{text-align:left}th{background:#eef1f4}tr.hl td{background:#e6f4ea;font-weight:600}
.defs{display:grid;grid-template-columns:300px 1fr;gap:6px 16px;margin:8px 0}.defs .k{font-weight:600}.defs .tag{display:block;font-weight:400;color:#667;font-size:.85rem}
.note{color:#556;font-size:.88rem;border-top:1px solid #d9dee3;padding-top:8px;margin-top:20px}li{margin:6px 0}
details{margin-top:24px;border:1px solid #d9dee3;border-radius:6px;padding:4px 14px;background:#fbfcfd}summary{cursor:pointer;font-weight:600;padding:8px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:14px 0}.kpi{border:1px solid #d9dee3;border-top:4px solid #9aa5b1;border-radius:6px;padding:8px 10px;background:#fff}
.kpi span{display:block;font-size:.8rem;color:#556}.kpi b{display:block;font-size:1.4rem}.kpi small{color:#667}.kpi.good{border-top-color:#1b7f3b}.kpi.warn{border-top-color:#b45309}.kpi.bad{border-top-color:#b42318}
@media(max-width:700px){.defs{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,1fr)}}
@media print{body{max-width:none;margin:0;font-size:12px}details{border:none}table,.kpi,.verdict{break-inside:avoid}h2{break-after:avoid}.kpis{grid-template-columns:repeat(5,1fr)}}"""


def _html_blocks(blocks):
    color = {'order': '#1b7f3b', 'no_order': '#4b5563', 'needs_approval': '#b45309'}
    h = []
    for b in blocks:
        kind = b[0]
        if kind == 'h1':
            h.append(f'<h1>{html.escape(b[1])}</h1>')
        elif kind == 'h2':
            h.append(f'<h2>{html.escape(b[1])}</h2>')
        elif kind == 'verdict':
            h.append(f'<div class="verdict" style="border-color:{color.get(b[1], "#555")}"><b>{html.escape(b[2])}</b><br>{html.escape(b[3])}</div>')
        elif kind == 'loss_chart':
            h.append(_svg_loss(b[1], b[2]))
        elif kind == 'options_chart':
            h.append(_svg_options(b[1], b[2], b[3], b[4]))
        elif kind == 'tradeoff_chart':
            h.append(_svg_tradeoff(b[1], b[2]))
        elif kind == 'kpis':
            h.append('<div class="kpis">' + ''.join(f'<div class="kpi {k[3]}"><span>{html.escape(k[0])}</span><b>{html.escape(k[1])}</b><small>{html.escape(k[2])}</small></div>' for k in b[1]) + '</div>')
        elif kind == 'p':
            h.append(f'<p>{html.escape(b[1])}</p>')
        elif kind == 'note':
            h.append(f'<p class="note">{html.escape(b[1])}</p>')
        elif kind == 'bullets':
            h.append('<ul>' + ''.join(f'<li>{html.escape(t)}</li>' for t in b[1]) + '</ul>')
        elif kind == 'defs':
            h.append('<div class="defs">' + ''.join(
                f'<div class="k">{html.escape(n)}<span class="tag">{html.escape(t)}</span></div><div>{html.escape(d)}</div>' for n, t, d in b[1]) + '</div>')
        elif kind == 'details':
            h.append(f'<details><summary>{html.escape(b[1])}</summary>{_html_blocks(b[2])}</details>')
        elif kind == 'table':
            h.append('<table><tr>' + ''.join(f'<th>{html.escape(str(c))}</th>' for c in b[1]) + '</tr>')
            for n, r in enumerate(b[2]):
                h.append(f'<tr class="{"hl" if n == b[3] else ""}">' + ''.join(f'<td>{html.escape(str(c))}</td>' for c in r) + '</tr>')
            h.append('</table>')
    return ''.join(h)


def to_html(blocks):
    return f'<!doctype html><html><head><meta charset="utf-8"><title>Order recommendation</title><style>{CSS}</style></head><body>{_html_blocks(blocks)}</body></html>'


def build_report(item_id, store_id, settings=None, fmt='text'):
    """fmt: 'text' (default), 'html', 'markdown' or 'json'. Returns a string; an error message ('No report: ...') when the tools cannot answer."""
    blocks, status = build_blocks(item_id, store_id, settings)
    if status is None:
        return blocks
    if fmt == 'html':
        return to_html(blocks)
    if fmt == 'markdown':
        return to_markdown(blocks)
    if fmt == 'json':
        return json.dumps({'status': status, 'blocks': blocks}, indent=2)
    return to_text(blocks)
