"""The demo calendar follows the date on the computer.

The first day it runs is day 1913; each real day adds one. After day 1941 (the last day with real sales) a new round
starts again at day 1913 with the original stock. Past orders and approvals stay in History, marked with their round.

Each new day, for the products it looks after:
  1. deliveries arrive and the previous day's real sales leave the shelf,
  2. orders still waiting for approval expire (they were worked out on older stock),
  3. products that need no approval are ordered automatically; the risky ones wait for a manager.
Days missed while the computer was off are worked through one by one.

AUTO_PRODUCTS (default 500, 0 = all) and AUTO_STORES (default CA) choose the products. One product takes about 0.1 s."""
import logging
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta

from . import batch, config, db, history, stock
from .tools import forecast as demand

log = logging.getLogger(__name__)
_lock = threading.Lock()

DAYS_IN_ROUND = 29                                       # days 1913 to 1941
LOCK_ID = 1913                                           # database lock: the server and a terminal command never run a day together


def local_date():
    return datetime.now(config.TZ).date()


def target(start, skipped, today):
    """(round, day number) the calendar should show. A computer clock set back before the start counts as the start."""
    passed = max(0, (today - start).days + skipped)
    return passed // DAYS_IN_ROUND + 1, stock.START_DAY + passed % DAYS_IN_ROUND


def date_of(start, skipped, round_no, day):
    """The calendar date on which that round's day is shown."""
    return start + timedelta(days=(round_no - 1) * DAYS_IN_ROUND + day - stock.START_DAY - skipped)


def status():
    """Where the calendar is: round, day, the last day whose orders were made. None before the first run or without a database."""
    try:
        with db.connect(connect_timeout=3) as conn:
            row = conn.execute('SELECT round_no, day, done_day, start_date, skipped FROM inventory.clock').fetchone()
    except Exception:
        return None
    if not row or row[3] is None:
        return None
    return {'round': row[0], 'day': row[1], 'done_day': row[2], 'start': row[3], 'skipped': row[4]}


def products():
    count = int(os.getenv('AUTO_PRODUCTS', '500'))
    return batch.pick_pairs(count or 10 ** 6, os.getenv('AUTO_STORES', 'CA'), seed=1)


@contextmanager
def no_run_going_on():
    """True while no daily run is going on, and keeps one from starting until the block ends. A run saves its orders only
    at the end, so an order placed by hand in the middle of it could not see them and might order the same product again."""
    with db.connect(autocommit=True) as holder:
        yield holder.execute('SELECT pg_try_advisory_lock(%s)', (LOCK_ID,)).fetchone()[0]          # released when this connection closes


def catch_up(pairs=None, today=None):
    """Bring the shop to today's day. Safe to call often: does nothing when it is already there."""
    today = today or local_date()
    with _lock, db.connect(autocommit=True) as holder:
        holder.execute('SELECT pg_advisory_lock(%s)', (LOCK_ID,))           # released when this connection closes
        row = holder.execute('SELECT round_no, done_day, start_date, skipped FROM inventory.clock').fetchone()
        if row is None or row[2] is None:                                    # the very first run: today is day 1913
            holder.execute('INSERT INTO inventory.clock (id, day, round_no, done_day, start_date, skipped) VALUES (true, %s, 1, 0, %s, 0) '
                           'ON CONFLICT (id) DO UPDATE SET day = EXCLUDED.day, round_no = 1, done_day = 0, start_date = EXCLUDED.start_date, skipped = 0',
                           (stock.START_DAY, today))
            row = (1, 0, today, 0)
        round_no, done, start, skipped = row
        new_round, day_now = target(start, skipped, today)
        if new_round != round_no:
            round_no, done = new_round, 0
            holder.execute('UPDATE inventory.clock SET round_no = %s, done_day = 0, day = %s', (round_no, stock.START_DAY))
        days = range(done + 1 if done else stock.START_DAY, day_now + 1)
        if not days:
            return {'ok': True, 'round': round_no, 'day': day_now, 'ran': []}
        pairs = products() if pairs is None else pairs
        for day in days:
            _run_day(holder, pairs, round_no, day)
        return {'ok': True, 'round': round_no, 'day': day_now, 'ran': list(days)}


def _run_day(conn, pairs, round_no, day):
    """One day. Running it again (after a crash) replaces its automatic orders instead of doubling them."""
    conn.execute('UPDATE inventory.clock SET day = %s', (day,))
    conn.execute("DELETE FROM inventory.orders WHERE who = 'auto' AND round_no = %s AND placed_day = %s", (round_no, day))
    conn.execute("UPDATE inventory.review_queue SET state = 'expired', resolved_utc = now() WHERE state = 'open'")
    stock.rebuild(day)
    out = batch.run_batch(pairs, batch_id=f'day_{round_no}_{day}_{int(time.time())}', auto_order=(round_no, day))
    stock.rebuild(day)
    conn.execute('UPDATE inventory.clock SET done_day = %s', (day,))
    ordered = conn.execute("SELECT count(*) FROM inventory.orders WHERE who = 'auto' AND round_no = %s AND placed_day = %s", (round_no, day)).fetchone()[0]
    note = (f"round {round_no}, day {day}: {ordered} ordered automatically, {out['n_needs_approval']} wait for approval, "
            f"{out['n_series']} products checked, {out['n_errors']} errors")
    history.record('new day', None, None, 'auto', note=note)
    log.info(note)


def skip_days(days):
    """For demonstrations (a terminal command only): act as if `days` more days had passed."""
    if not demand.whole_number(days) or not 1 <= days <= 28:
        return {'ok': False, 'error': 'days must be a whole number from 1 to 28'}
    catch_up()
    with db.connect() as conn:
        conn.execute('UPDATE inventory.clock SET skipped = skipped + %s', (days,))
    return catch_up()


def keep_up(seconds=300):
    """The server's background job: bring the calendar up to date at start and then every few minutes."""
    def loop():
        while True:
            try:
                catch_up()
            except Exception:
                log.exception('the daily run failed; it will be tried again')
            time.sleep(seconds)
    threading.Thread(target=loop, daemon=True, name='daily-run').start()
