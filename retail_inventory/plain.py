"""Plain-English wording for things the code names with internal terms (option names, statuses, reasons, flags, warnings).
Everything a store manager reads goes through here, so one place decides how it sounds. No numbers are invented: only names are translated."""
import math
import re


def money(x):
    return f'${x:,.2f}'


def is_fast(option_name):
    return str(option_name).endswith('+expedite')


def option_text(name, qty):
    """'Order 40 units: enough to cover demand 90% of the time, fast delivery'."""
    base = str(name).replace('+expedite', '')
    if base == 'no_order' or qty == 0:
        text = 'Do not order'
    elif base == 'best_balance':
        text = f'Order {qty} units: the best balance of missed sales and unsold stock'
    elif base == 'most_within_budget':
        text = f'Order {qty} units: the most the spending limit allows'
    elif base == 'cover_expected_demand':
        text = f'Order {qty} units: just enough for the expected sales'
    elif base.startswith('service_'):
        text = f'Order {qty} units: extra safety stock (covers demand {float(base[8:]):.0%} of the time)'
    else:
        text = f'Order {qty} units'
    return text + (', fast delivery' if is_fast(name) else '')


def units_text(name, qty):
    """The short form: '40 units (fast delivery)' or 'no order'."""
    if qty == 0:
        return 'no order'
    return f'{qty} units' + (' (fast delivery)' if is_fast(name) else '')


def _pct(value, limit):
    """A percentage; one decimal when rounding would make it look equal to the limit (50.4% against a 50% limit)."""
    v, lim = float(value), float(limit)
    return f'{v:.1%}' if round(v * 100) == round(lim * 100) else f'{v:.0%}'


_REASONS = [
    (re.compile(r'ordering nothing costs least \(([\d.]+)\) but has stockout probability ([\d.]+), above the limit ([\d.]+): the cheapest order within the limit is recommended \(([\d.]+)\)'),
     lambda m: ('Order recommended to avoid an empty shelf', f"ordering nothing would lose the least money ({money(float(m[1]))}) but has a {float(m[2]):.0%} chance of selling out, above your "
                                                            f"{float(m[3]):.0%} limit, so an order that meets the limit is recommended (money you may lose: {money(float(m[4]))})")),
    (re.compile(r'a safer option \(([\w.+]+)\) orders (\d+) units for ([\d.]+) with stockout probability ([\d.]+)'),
     lambda m: ('A safer order exists', f"a safer choice is {units_text(m[1], int(m[2]))} for {money(float(m[3]))}, with a {float(m[4]):.0%} chance of selling out")),
    (re.compile(r'no option within budget keeps the stockout probability under ([\d.]+)'), lambda m: (f'Sell-out risk above your {float(m[1]):.0%} limit',
                                                                                                      f'every option inside the spending limit has a chance of selling out above your {float(m[1]):.0%} limit, so we chose the safest one that fits the budget')),
    (re.compile(r'^no option fits the budget'), lambda m: ('Over the spending limit', 'no option fits inside the spending limit')),
    (re.compile(r'order cost ([\d.]+)\) is above the budget ([\d.]+)'), lambda m: (f'Over the ${float(m[2]):,.0f} spending limit',
                                                                                  f'the cheapest choice costs {money(float(m[1]))} to order, more than the {money(float(m[2]))} spending limit')),
    (re.compile(r'\(no_order\) has stockout probability ([\d.]+), above the limit ([\d.]+)'), lambda m: (f'Sell-out risk {_pct(m[1], m[2])}, above your {float(m[2]):.0%} limit',
                                                                                                    f'with no order you may run out ({_pct(m[1], m[2])} chance, your limit is {float(m[2]):.0%})')),
    (re.compile(r'has stockout probability ([\d.]+), above the limit ([\d.]+)'), lambda m: (f'Sell-out risk {_pct(m[1], m[2])}, above your {float(m[2]):.0%} limit',
                                                                                            f'even with the recommended order you may still run out ({_pct(m[1], m[2])} chance, your limit is {float(m[2]):.0%})')),
]


def reason_text(reason, short=False):
    """A tool reason such as 'no option fits the budget' in plain words. `short` gives a tag for a list; otherwise a sentence part."""
    for pattern, make in _REASONS:
        m = pattern.search(str(reason))
        if m:
            return make(m)[0 if short else 1]
    return str(reason)


def reason_tags(reasons):
    """Short, de-duplicated tags for a list of reasons (the queue sidebar)."""
    tags = []
    for r in reasons or []:
        t = reason_text(r, short=True)
        if t not in tags:
            tags.append(t)
    if any(re.match(r'Sell-out risk \d', t) for t in tags):          # the specific tag says the same as the generic one
        tags = [t for t in tags if not t.startswith('Sell-out risk above')]
    return tags


def strip_decision_line(answer):
    """The model's answer without the machine line 'DECISION: option=... order_qty=...' (it is kept in the audit record, not shown to people)."""
    if not answer:
        return answer
    kept = [line for line in str(answer).splitlines() if not re.match(r'\s*\**\s*DECISION\s*:', line)]
    return '\n'.join(kept).rstrip()


FLAGS = {
    'unreliable_supplier': 'The supplier delivers on time less than 85% of the time, so late deliveries are likely.',
    'stockout_likely_before_delivery': 'The shelf may run empty before the delivery arrives.',
}


def flag_text(flag):
    return FLAGS.get(flag, str(flag).replace('_', ' ').capitalize() + '.')


_WARNINGS = {
    'long_window': 'The plan covers more than 28 days. We forecast 28 days directly; later days repeat the last forecast week, so the numbers are rough.',
    'window_capped': 'The order window was capped at 60 days.',
    'short_history': 'This item has less than 16 weeks of sales history, so its forecast is less reliable.',
    'no_sales_in_history': 'This item has no sales in its history, so the forecast is zero.',
    'holt_winters_fell_back_to_average': 'One forecasting method could not run on this item and used a plain average instead.',
    'lightgbm_not_available': 'The machine-learning forecast was not available for this item; the other methods were used.',
    'not_calibrated': 'The safety range for this period length was not tested against past data.',
    'trained_risk_model_not_used': 'The trained risk model was not used, so the chance of selling out comes from the what-if simulation',
}


def warning_text(warning):
    """'long_window: days beyond 28 ...' -> a plain sentence."""
    key, _, detail = str(warning).partition(':')
    key = key.strip()
    text = _WARNINGS.get(key)
    if text is None:
        return str(warning).replace('_', ' ')
    if key == 'trained_risk_model_not_used' and detail.strip():
        return f"{text} ({detail.strip().split(';')[0]})."
    return text if text.endswith('.') else text + '.'


def run_reason_text(reason):
    """The pipeline's reason for a final status, in plain words."""
    reason = str(reason)
    if reason.startswith('decision tool says needs_approval:'):
        parts = [r.strip() for r in reason.split(':', 1)[1].split(';') if r.strip()]
        return "the order needs a manager's approval" + (': ' + '; '.join(reason_text(r) for r in parts) if parts else '')
    if reason.startswith('decision orders more'):
        return 'the recommendation orders more than the basic safety-stock rule would'
    if reason == 'verifier escalated the analyst answer':
        return 'the checker was not sure about the first analysis, so a person should look'
    if reason == 'all stages passed':
        return 'all checks passed'
    return reason


MONEY_LOST = 'Money you may lose'
MONEY_LOST_EXPLAINED = ("'Money you may lose' is not what you pay the supplier. It adds up the profit lost when the shelf is empty, stock that expires unsold, storage and the "
                        "fast-delivery fee, averaged over 2,000 what-if scenarios. Lower is better. What you pay the supplier is not counted, because you get it back when the units sell.")


def money_lost_table(decision):
    """(header, rows, note): how 'Money you may lose' adds up for doing nothing, standard delivery and fast delivery. The note says when fast becomes worth it."""
    plans = {p['delivery']: p for p in decision.get('delivery_choices', [])}
    columns = [('Order nothing', next((o for o in decision['options'] if o['option'] == 'no_order'), None))]
    columns += [(f"{kind.title()} ({plans[kind]['order_qty']} units)", plans[kind]) for kind in ('standard', 'fast') if kind in plans]
    columns = [(name, o) for name, o in columns if o]
    parts = [('Missed sales (units)', 'expected_lost_units', lambda v: f'{v:,.0f}'), ('Profit lost on them', 'lost_margin', money), ('Expired stock', 'waste_cost', money),
             ('Storage', 'holding_cost', money), ('Fast delivery fee', 'expedite_cost', money), (MONEY_LOST, 'expected_cost', money)]
    rows = [[label] + [show(o[key]) for _, o in columns] for label, key, show in parts]
    note = ''
    standard, fast = plans.get('standard'), plans.get('fast')
    if standard and fast:
        saved = standard['expected_lost_units'] - fast['expected_lost_units']
        extra = sum(fast[k] - standard[k] for k in ('waste_cost', 'holding_cost', 'expedite_cost'))
        if saved >= 1 and fast['expected_cost'] > standard['expected_cost']:
            note = (f"When to pick fast anyway: a missed sale is counted at {money(standard['lost_margin'] / standard['expected_lost_units'])} (the profit lost). If an empty shelf also loses you "
                    f"customers, it is worth more. Above about {money(extra / saved)} per missed sale, the fast plan shown here loses less money than the standard one.")
    return ['Part'] + [name for name, _ in columns], rows, note


def fast_days(lead_days):
    """How soon fast delivery arrives: half the usual wait, at least a day."""
    return max(1, math.ceil(lead_days / 2))


def delivery_days(lead_days, review_days):
    """Where the number of days in the plan comes from, and how soon fast delivery would be: '(12 days for standard delivery, then 7 days after it arrives; fast delivery takes 6 days)'."""
    return f'({lead_days:g} days for standard delivery, then {review_days:g} days after it arrives; fast delivery takes {fast_days(lead_days):g} days)'
