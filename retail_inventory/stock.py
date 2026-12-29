"""The working copy of the stock file, and the demo calendar.

data/synthetic/inventory_snapshot.csv is the starting stock (end of day 1913) and is never changed.
data/synthetic/inventory_current.csv is what the decision engine reads: the starting stock moved forward day by day
with the orders people approved or placed. Each day, deliveries due that day go from 'on order' to 'on hand', then
that day's REAL M5 sales leave the shelf (a sale with nothing on the shelf is missed). It is always built again from
the start, so it can never drift.

Simplifications: suppliers deliver on time and in full, and stock does not expire here."""
import logging
import math
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)
_lock = threading.RLock()
_seen = {}
_starting_day = ContextVar('starting_day', default=False)


@contextmanager
def starting_day():
    """Inside this block (and only in this request) the engine sees the original stock on day 1913, whatever the calendar shows.
    For comparisons against what really happened afterwards, which need the days that followed."""
    token = _starting_day.set(True)
    try:
        yield
    finally:
        _starting_day.reset(token)


def frozen():
    return _starting_day.get()

ORIGINAL = 'inventory_snapshot.csv'
START_DAY = 1913                    # the day of the starting stock

ORDERS_SQL = """SELECT item_id, store_id, qty, days, placed_day FROM (
    SELECT q.item_id, q.store_id, q.final_qty AS qty, (p.plan->>'arrives_in_days')::float AS days, coalesce(q.placed_day, 1913) AS placed_day
    FROM inventory.review_queue q LEFT JOIN LATERAL (
        SELECT plan FROM jsonb_array_elements(coalesce(q.delivery_choices, '[]'::jsonb)) plan WHERE plan->>'delivery' = q.delivery LIMIT 1) p ON true
    WHERE q.state IN ('approved', 'changed') AND q.final_qty > 0 AND coalesce(q.round_no, 0) = coalesce((SELECT round_no FROM inventory.clock), 0)
    UNION ALL
    SELECT item_id, store_id, qty, arrive_days, placed_day FROM inventory.orders
    WHERE coalesce(round_no, 0) = coalesce((SELECT round_no FROM inventory.clock), 0)) t"""


def current_file():
    """The file the decision engine reads: the working copy when there is one, else the original."""
    return config.STOCK_FILE if not frozen() and config.STOCK_FILE.exists() else config.SYNTHETIC_DIR / ORIGINAL


def today():
    """The demo's current day number: the 'as_of_day' of the stock file in use."""
    path = config.STOCK_FILE
    if frozen() or not path.exists():
        return START_DAY
    changed = (str(path), path.stat().st_mtime_ns)
    if _seen.get('changed') != changed:
        day = int(pd.read_csv(path, usecols=['as_of_day'], nrows=1)['as_of_day'].iloc[0])
        _seen.update(day=day, changed=changed)
    return _seen['day']


def simulate(inventory, suppliers, orders, sales, day):
    """Move the starting stock to the end of `day`. `sales` has one row per inventory row and one column per day number
    (column 0 = day 1). Returns (table, totals of units arrived, sold and missed since the start)."""
    out = inventory.copy()
    n, days_passed = len(out), day - START_DAY
    row_of = {key: i for i, key in enumerate(zip(out['item_id'], out['store_id']))}
    lead = dict(zip(suppliers['supplier_id'], suppliers['mean_lead_time_days']))
    due = np.zeros((n, days_passed + 1), dtype=int)          # due[i, k] = units arriving k days after the start
    waiting, last = np.zeros(n, dtype=int), np.zeros(n, dtype=int)

    def add(i, qty, arrives_after):
        if arrives_after <= days_passed:
            due[i, arrives_after] += qty
        else:                                                # still on the way; the latest arrival is shown, to be careful
            waiting[i] += qty
            last[i] = max(last[i], arrives_after - days_passed)

    for i, (qty, arrives) in enumerate(zip(out['on_order_units'], out['on_order_arrives_in_days'])):
        if qty:
            add(i, int(qty), max(1, int(arrives)))
    for order in orders:
        i = row_of.get((order['item_id'], order['store_id']))
        if i is None:
            continue
        wait = order.get('days')
        if wait is None or pd.isna(wait):
            wait = lead[out['supplier_id'].iat[i]]
        add(i, int(order['qty']), int(order['placed_day']) - START_DAY + max(1, math.ceil(wait)))

    on_hand = out['on_hand'].to_numpy().astype(int)
    totals = {'arrived': 0, 'sold': 0, 'missed': 0}
    for k in range(1, days_passed + 1):
        on_hand = on_hand + due[:, k]
        wanted = sales[:, START_DAY + k - 1].astype(int)
        sold = np.minimum(on_hand, wanted)
        on_hand = on_hand - sold
        totals['arrived'] += int(due[:, k].sum())
        totals['sold'] += int(sold.sum())
        totals['missed'] += int((wanted - sold).sum())
    out['on_hand'], out['on_order_units'], out['on_order_arrives_in_days'] = on_hand, waiting, last
    out['as_of_day'] = day
    return out, totals


def clock():
    """The current day as the database has it."""
    from . import db
    frame = db.query('SELECT day FROM inventory.clock')
    return int(frame.iloc[0, 0]) if len(frame) else START_DAY


def rebuild(day=None):
    """Write the working copy again. Returns the totals since the start (and the number of orders)."""
    from . import db
    from .tools import forecast as demand
    with _lock:
        day = clock() if day is None else day
        orders = db.query(ORDERS_SQL).to_dict(orient='records')
        inventory = pd.read_csv(config.SYNTHETIC_DIR / ORIGINAL)
        suppliers = pd.read_csv(config.SYNTHETIC_DIR / 'suppliers.csv')
        if day > START_DAY:
            data = demand._load()
            sales = data['values'][[data['row_of_key'][f'{i}_{s}'] for i, s in zip(inventory['item_id'], inventory['store_id'])]]
        else:
            sales = None
        table, totals = simulate(inventory, suppliers, orders, sales, day)
        config.STOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
        temp = config.STOCK_FILE.with_suffix('.tmp')
        table.to_csv(temp, index=False)
        os.replace(temp, config.STOCK_FILE)                 # readers see the old file or the new one, never half of one
        return {**totals, 'orders': len(orders), 'day': day}


def rebuild_quietly():
    """After a decision: the decision is already saved, so a problem with the copy is logged, not raised."""
    try:
        out = rebuild()
        log.info('working stock copy updated: day %d, %d orders', out['day'], out['orders'])
    except Exception:
        log.exception('the working stock copy could not be updated')
