"""Placing, by hand, an order that needs no approval (the daily run does this by itself for the products it looks after)."""
import logging
import threading

from . import daily, db, stock
from .tools.decision import decide_order

log = logging.getLogger(__name__)
_lock = threading.Lock()                 # two clicks must not order twice


def place_order(item_id, store_id, who, delivery=None):
    """Order a product whose recommendation needs no approval. Always worked out again here with the USUAL settings,
    so neither a changed page setting nor a sent quantity can get around the approval rules. Never raises for a bad request."""
    who = (who or '').strip()
    if not who:
        return {'ok': False, 'error': 'your name is required', 'status': 422}
    if delivery not in (None, 'standard', 'fast'):
        return {'ok': False, 'error': "delivery must be 'standard' or 'fast'", 'status': 422}
    with _lock, daily.no_run_going_on() as free:
        if not free:
            return {'ok': False, 'error': "today's automatic orders are being placed: try again in a minute", 'status': 409}
        stock.rebuild()                  # decide from the latest stock
        out = decide_order(item_id, store_id)
        if not out['ok']:
            return {'ok': False, 'error': out['error'], 'status': 404}
        if out['status'] == 'needs_approval':
            return {'ok': False, 'error': 'this order needs a manager: it goes through approval, not Place order', 'status': 409}
        if out['status'] != 'order':
            return {'ok': False, 'error': 'nothing needs to be ordered now', 'status': 409}
        chosen = out['chosen']
        recommended = 'fast' if chosen['expedite'] else 'standard'
        plan = next((p for p in out['delivery_choices'] if p['delivery'] == (delivery or recommended)), None)
        if plan is None or not plan['order_qty'] or not plan['within_budget'] or (plan['stockout_prob'] > out['risk_limit'] and plan['order_cost'] > out['manager_above']):
            return {'ok': False, 'error': f'the {delivery} plan is not within the usual limits', 'status': 409}
        waiting = db.query("SELECT count(*) AS n FROM inventory.review_queue WHERE item_id = %s AND store_id = %s AND state = 'open'", (item_id, store_id)).iloc[0, 0]
        if waiting:
            return {'ok': False, 'error': 'an order for this product is waiting for approval: decide that one instead', 'status': 409}
        day = stock.today()
        if db.query('SELECT count(*) AS n FROM inventory.orders WHERE item_id = %s AND store_id = %s AND placed_day = %s AND coalesce(round_no, 0) = coalesce((SELECT round_no FROM inventory.clock), 0)', (item_id, store_id, day)).iloc[0, 0]:
            return {'ok': False, 'error': 'this product was already ordered today (see History)', 'status': 409}
        with db.connect() as conn:
            conn.execute('INSERT INTO inventory.orders (round_no, placed_day, who, item_id, store_id, qty, delivery, arrive_days, cost) VALUES ((SELECT round_no FROM inventory.clock),%s,%s,%s,%s,%s,%s,%s,%s)',
                         (day, who, item_id, store_id, int(plan['order_qty']), plan['delivery'], float(plan['arrives_in_days']), float(plan['order_cost'])))
        stock.rebuild_quietly()
    log.info('order placed by %r: %s units of %r in %r, %s delivery', who, plan['order_qty'], item_id, store_id, plan['delivery'])
    return {'ok': True, 'qty': int(plan['order_qty']), 'delivery': plan['delivery'], 'arrives_in_days': plan['arrives_in_days'], 'cost': plan['order_cost'], 'day': day}
