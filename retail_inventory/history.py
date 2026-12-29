"""The tracker: who looked up or asked about which product, and who approved, changed or rejected which order.

Look-ups and questions are written to inventory.activity. Decisions are read from the review queue itself,
so approvals made before the tracker existed are listed too."""
import csv
import io
import logging
import os

from . import config, db

log = logging.getLogger(__name__)

ACTIONS = ('looked up', 'asked AI', 'ordered', 'auto ordered', 'approved', 'changed', 'rejected', 'new day')
ALL = 'all'                    # everything, automatic orders too ('' leaves those out: there are hundreds a day)
COLUMNS = ['time', 'round', 'who', 'action', 'item_id', 'store_id', 'qty', 'delivery', 'note']

_SQL = """SELECT time_utc, round, who, action, item_id, store_id, qty, delivery, note FROM (
            SELECT at AS time_utc, NULL::integer AS round, who, action, item_id, store_id, qty, delivery, note FROM inventory.activity
            UNION ALL
            SELECT placed_at, round_no, who, CASE WHEN who = 'auto' THEN 'auto ordered' ELSE 'ordered' END, item_id, store_id, qty, delivery, '' FROM inventory.orders
            UNION ALL
            SELECT resolved_utc, round_no, reviewer, state, item_id, store_id, final_qty, delivery, note FROM inventory.review_queue WHERE state NOT IN ('open', 'expired')
          ) t WHERE (action = %(action)s OR %(action)s = 'all' OR (%(action)s = '' AND action <> 'auto ordered')) AND (%(item)s = '' OR item_id = %(item)s) ORDER BY time_utc DESC LIMIT %(limit)s"""

def record(action, item_id, store_id, who=None, qty=None, note=''):
    """One line in the tracker. Never raises and never blocks the answer for long: the page matters more than the line.
    The same person looking at the same product again within a minute (a page refresh) is not written twice."""
    if os.getenv('ACTIVITY_LOG', 'on') == 'off':
        return
    try:
        with db.connect(connect_timeout=3) as conn:
            conn.execute("""INSERT INTO inventory.activity (who, action, item_id, store_id, qty, note)
                            SELECT %(who)s, %(action)s, %(item)s, %(store)s, %(qty)s, %(note)s WHERE %(action)s <> 'looked up' OR NOT EXISTS (
                              SELECT 1 FROM inventory.activity WHERE action = 'looked up' AND item_id = %(item)s AND store_id = %(store)s
                              AND who IS NOT DISTINCT FROM %(who)s::text AND at > now() - interval '1 minute')""",
                         {'who': who, 'action': action, 'item': item_id, 'store': store_id, 'qty': qty, 'note': note})
    except Exception as exc:
        log.warning('the tracker line was not saved (%s)', type(exc).__name__)


def entries(action='', item='', limit=500):
    """Newest first, as a list of dicts."""
    frame = db.query(_SQL, {'action': action, 'item': item, 'limit': limit})
    rows = frame.astype(object).where(frame.notna(), None).to_dict(orient='records')
    for row in rows:
        row['time'] = row.pop('time_utc').astimezone(config.TZ)          # shown on the clock of the shop, not of the server
    for row in rows:                        # an empty number elsewhere turns a column into decimals
        for name in ('qty', 'round'):
            row[name] = None if row[name] is None else int(row[name])
    return rows


def as_csv(rows):
    """For a spreadsheet. A text that starts like a formula gets a quote in front, so it is never run as one."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=COLUMNS)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(('=', '+', '-', '@', '\t', '\r')) else v for k, v in row.items()})
    return out.getvalue()
