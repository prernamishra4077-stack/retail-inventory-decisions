"""Nightly batch (code only, no language model) and the human review queue."""
import json
import logging
import time
import uuid
from datetime import datetime, timezone

from . import db, stock, versions
from .tools.decision import decide_order
from .tools import forecast as demand

log = logging.getLogger(__name__)


def pick_pairs(n, store_prefix='', seed=0):
    """A random sample of n (item, store) series that have at least 112 days of history, optionally only stores starting with store_prefix."""
    import numpy as np
    data = demand._load()
    keys = list(data['row_of_key'])
    pairs = []
    for i in np.where(data['first_sale'] <= demand.DEFAULT_CUTOFF - 112)[0]:
        store = '_'.join(keys[i].split('_')[-2:])                  # a store id is two parts (CA_3), the item id is the rest
        item = keys[i][:-(len(store) + 1)]
        if store.upper().startswith(store_prefix.upper()):
            pairs.append((item, store))
    rng = np.random.default_rng(seed)
    return [pairs[i] for i in rng.choice(len(pairs), min(n, len(pairs)), replace=False)]


CHUNK = 500          # commit every 500 series: a failure late in a long batch keeps the earlier results


def run_batch(pairs, settings=None, batch_id=None, auto_order=None):
    """Decide every (item, store) pair with the decision tool. Needs-approval cases go to the review queue.
    One bad series never stops the batch: it is stored with status 'error'. Duplicate pairs are decided once.
    Results are saved in chunks, and the batch row is always closed (with the counts so far) even if the database fails."""
    settings = {k: v for k, v in (settings or {}).items() if k in demand.TOOLS['decide_order']['parameters']}
    pairs = list(dict.fromkeys((str(item), str(store)) for item, store in pairs))
    batch_id = batch_id or 'batch_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:4]
    started = time.time()
    with db.connect() as conn:
        conn.execute('INSERT INTO inventory.batches (batch_id, started_utc, n_series, settings) VALUES (%s, now(), %s, %s)',
                     (batch_id, len(pairs), json.dumps(settings)))
    counts = {'review': 0, 'error': 0}
    try:
        for start in range(0, len(pairs), CHUNK):
            with db.connect() as conn:
                _decide_chunk(conn, batch_id, pairs[start:start + CHUNK], settings, counts, auto_order)
    finally:
        seconds = round(time.time() - started, 1)
        try:
            with db.connect() as conn:
                conn.execute('UPDATE inventory.batches SET finished_utc = now(), n_needs_approval = %s, n_errors = %s, seconds = %s WHERE batch_id = %s',
                             (counts['review'], counts['error'], seconds, batch_id))
        except Exception:              # the original error (if any) is the one to show
            log.exception('batch %s: the closing counts could not be saved', batch_id)
    log.info('batch %s: %d series, %d need approval, %d errors, %ss', batch_id, len(pairs), counts['review'], counts['error'], seconds)
    return {'batch_id': batch_id, 'n_series': len(pairs), 'n_needs_approval': counts['review'], 'n_errors': counts['error'], 'seconds': seconds}


def _decide_chunk(conn, batch_id, pairs, settings, counts, auto_order=None):
    for item, store in pairs:
        try:
            out = decide_order(item, store, **settings)
        except Exception as exc:                          # a tool should not raise, but a batch must survive it
            log.exception('batch %s: deciding %r in %r failed', batch_id, item, store)
            out = {'ok': False, 'error': str(exc)}
        if not out.get('ok'):
            counts['error'] += 1
            conn.execute("INSERT INTO inventory.batch_items (batch_id, item_id, store_id, status, reasons) VALUES (%s,%s,%s,'error',%s)",
                         (batch_id, item, store, json.dumps([out.get('error', 'unknown error')])))
            continue
        chosen = out['chosen']
        conn.execute('INSERT INTO inventory.batch_items VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)',
                     (batch_id, item, store, out['status'], chosen['option'], chosen['order_qty'], chosen.get('order_cost'),
                      chosen.get('stockout_prob'), chosen.get('expected_cost'), json.dumps(out.get('reasons', []))))
        if auto_order and out['status'] == 'order':             # no approval needed: the daily run orders it
            plan = next(p for p in out['delivery_choices'] if p['delivery'] == ('fast' if chosen['expedite'] else 'standard'))
            conn.execute("INSERT INTO inventory.orders (round_no, placed_day, who, item_id, store_id, qty, delivery, arrive_days, cost) VALUES (%s,%s,'auto',%s,%s,%s,%s,%s,%s)",
                         (*auto_order, item, store, int(plan['order_qty']), plan['delivery'], float(plan['arrives_in_days']), float(plan['order_cost'])))
        if out['status'] == 'needs_approval':
            counts['review'] += 1
            conn.execute('INSERT INTO inventory.review_queue (batch_id, item_id, store_id, option, order_qty, order_cost, reasons, snapshot, delivery_choices) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)',
                         (batch_id, item, store, chosen['option'], chosen['order_qty'], chosen.get('order_cost'), json.dumps(out.get('reasons', [])),
                          json.dumps(versions.snapshot(item, store, settings), default=str), json.dumps(out.get('delivery_choices', []))))


def list_queue(state='open', limit=50):
    """The review queue, biggest money first (a person should look at the largest orders first)."""
    return db.query('SELECT q.id, q.batch_id, q.item_id, q.store_id, q.option, q.order_qty, q.order_cost, q.reasons, q.state, q.reviewer, q.final_qty, q.note, q.delivery_choices, q.delivery, b.settings '
                    'FROM inventory.review_queue q JOIN inventory.batches b ON b.batch_id = q.batch_id '
                    'WHERE q.state = %s ORDER BY q.order_cost DESC NULLS LAST LIMIT %s', (state, limit))


def resolve(queue_id, decision, reviewer, final_qty=None, note='', delivery=None, rebuild=True):
    """decision: 'approve' | 'reject' | 'change'. Reject and change need a note; change needs a new quantity.
    delivery: 'standard' or 'fast', the plan the reviewer picks (approve then takes that plan's quantity); left out = as recommended.
    Never raises: returns {'ok': False, 'error': ...} for a bad request."""
    if decision not in ('approve', 'reject', 'change'):
        return {'ok': False, 'error': "decision must be 'approve', 'reject' or 'change'", 'status': 422}
    if not isinstance(reviewer, str) or not reviewer.strip():
        return {'ok': False, 'error': 'a reviewer name is required', 'status': 422}
    if delivery not in (None, 'standard', 'fast'):
        return {'ok': False, 'error': "delivery must be 'standard' or 'fast'", 'status': 422}
    reviewer = reviewer.strip()
    note = note if isinstance(note, str) else ''
    if decision in ('reject', 'change') and not note.strip():
        return {'ok': False, 'error': f'a note is required to {decision}', 'status': 422}
    if decision == 'change' and (isinstance(final_qty, bool) or not isinstance(final_qty, (int, float)) or final_qty < 0):
        return {'ok': False, 'error': 'change needs final_qty >= 0', 'status': 422}
    new_state = {'approve': 'approved', 'reject': 'rejected', 'change': 'changed'}[decision]
    with db.connect() as conn:
        row = conn.execute('SELECT state, order_qty, option, delivery_choices FROM inventory.review_queue WHERE id = %s', (queue_id,)).fetchone()
        if row is None:
            return {'ok': False, 'error': f'no queue entry {queue_id}', 'status': 404}
        if row[0] != 'open':
            return {'ok': False, 'error': f'entry {queue_id} is already {row[0]}', 'status': 409}
        recommended = 'fast' if str(row[2]).endswith('+expedite') else 'standard'
        approved_qty = row[1]
        if delivery is not None and delivery != recommended:
            plan = next((p for p in row[3] or [] if p['delivery'] == delivery), None)
            if plan is None:
                return {'ok': False, 'error': f'entry {queue_id} has no saved {delivery} delivery plan', 'status': 422}
            approved_qty = plan['order_qty']
        picked = None if decision == 'reject' else delivery or recommended
        qty = {'approve': approved_qty, 'reject': 0, 'change': final_qty}[decision]
        done = conn.execute("UPDATE inventory.review_queue SET state=%s, resolved_utc=now(), reviewer=%s, final_qty=%s, note=%s, delivery=%s, placed_day=coalesce((SELECT day FROM inventory.clock), %s), "
                            "round_no=(SELECT round_no FROM inventory.clock) WHERE id=%s AND state='open'",
                            (new_state, reviewer, qty, note, picked, stock.today(), queue_id))
        if done.rowcount != 1:           # someone else resolved it between our read and our update
            return {'ok': False, 'error': f'entry {queue_id} was resolved by someone else', 'status': 409}
    log.info('queue entry %s %s by %r: quantity %s, delivery %s', queue_id, new_state, reviewer, qty, picked)
    if rebuild:
        stock.rebuild_quietly()
    return {'ok': True, 'id': queue_id, 'state': new_state, 'final_qty': qty, 'delivery': picked}


def approve_many(queue_ids, reviewer):
    """Approve each entry as recommended. An entry that cannot be approved (already decided, say) is reported and the others still go through."""
    results = [(i, resolve(i, 'approve', reviewer, rebuild=False)) for i in dict.fromkeys(queue_ids)]
    done = [i for i, out in results if out['ok']]
    if done:
        stock.rebuild_quietly()                  # once for the lot, not once for each order
    return {'ok': True, 'approved': done, 'failed': [{'id': i, 'error': out['error']} for i, out in results if not out['ok']]}


def history(item_id, store_id, limit=20):
    """Past recommendations for one item in one store and what the reviewers did with them, newest first."""
    return db.query('SELECT created_utc, option, order_qty AS recommended_qty, state, reviewer, final_qty, delivery, note, resolved_utc FROM inventory.review_queue '
                    "WHERE item_id = %s AND store_id = %s AND state <> 'expired' ORDER BY created_utc DESC LIMIT %s", (item_id, store_id, limit))


def assign_tiers(batch_id, auto_below, reviewer='rule:auto_small', dry_run=False):
    """Tier 1: open queue entries of a batch whose order cost is below `auto_below` are approved by a RULE (as proposed).
    The rule's name is stored as the reviewer and the note says why, so the audit trail shows who decided.
    dry_run=True only counts."""
    with db.connect() as conn:
        rows = conn.execute("SELECT count(*), coalesce(sum(order_cost), 0) FROM inventory.review_queue "
                            "WHERE batch_id = %s AND state = 'open' AND order_cost < %s", (batch_id, auto_below)).fetchone()
        if not dry_run and rows[0]:
            conn.execute("UPDATE inventory.review_queue SET state = 'approved', resolved_utc = now(), reviewer = %s, final_qty = order_qty, round_no = (SELECT round_no FROM inventory.clock), placed_day = coalesce((SELECT day FROM inventory.clock), %s), "
                         " delivery = CASE WHEN option LIKE '%%+expedite' THEN 'fast' ELSE 'standard' END, note = %s "
                         "WHERE batch_id = %s AND state = 'open' AND order_cost < %s",
                         (reviewer, stock.today(), f'auto-approved by rule: order cost below {auto_below}', batch_id, auto_below))
    if not dry_run and rows[0]:
        stock.rebuild_quietly()
    return {'auto_approved': int(rows[0]), 'money': float(rows[1]), 'dry_run': dry_run}
