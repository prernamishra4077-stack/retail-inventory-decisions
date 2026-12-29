"""An approval changes the stock copy and appears in the history, with a real database."""
import uuid
from datetime import date, timedelta

import pandas as pd
import psycopg
import pytest
from fastapi.testclient import TestClient

from app import app
from retail_inventory import batch, config, daily, db, history, orders, stock, overview
from retail_inventory.tools.inventory import get_inventory

pytestmark = [pytest.mark.needs_data, pytest.mark.needs_db]
client = TestClient(app, raise_server_exceptions=False)


def test_an_approval_is_booked_and_remembered(monkeypatch):
    monkeypatch.setenv('ACTIVITY_LOG', 'on')
    db.init_schema()
    who = 'test_' + uuid.uuid4().hex[:8]
    before = get_inventory('FOODS_3_090', 'CA_3')['on_order_units']
    out = batch.run_batch([('FOODS_3_090', 'CA_3')], batch_id=who)
    try:
        queue_id = int(db.query('SELECT id FROM inventory.review_queue WHERE batch_id = %s', (who,)).iloc[0, 0])
        client.get('/', params={'item': 'FOODS_3_090', 'store': 'CA_3'})
        history.record('looked up', 'FOODS_3_090', 'CA_3', who)
        history.record('looked up', 'FOODS_3_090', 'CA_3', who)                     # a refresh: not written twice
        done = batch.resolve(queue_id, 'change', who, final_qty=12, note='tracker test')
        assert done['ok'] and get_inventory('FOODS_3_090', 'CA_3')['on_order_units'] >= before + 12
        mine = [r for r in history.entries(item='FOODS_3_090') if r['who'] == who]
        assert [r['action'] for r in mine] == ['changed', 'looked up'] and mine[0]['qty'] == 12
    finally:
        with db.connect() as conn:
            conn.execute('DELETE FROM inventory.batches WHERE batch_id = %s', (out['batch_id'],))
            conn.execute('DELETE FROM inventory.activity WHERE who = %s', (who,))


@pytest.fixture
def own_database(monkeypatch):
    """A database made for one test and dropped afterwards: the daily run expires waiting orders, so it must never touch a real one."""
    name = 'test_' + uuid.uuid4().hex[:12]
    admin = config.PG_DSN
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE {name}')
    monkeypatch.setattr(config, 'PG_DSN', admin.rsplit('/', 1)[0] + '/' + name)
    db.init_schema()
    try:
        yield
    finally:
        monkeypatch.setattr(config, 'PG_DSN', admin)
        with psycopg.connect(admin, autocommit=True) as conn:
            conn.execute(f'DROP DATABASE {name} WITH (FORCE)')


def test_days_pass_with_automatic_orders_and_a_new_round(own_database):
    pairs = batch.pick_pairs(40, 'CA', 3)
    start = date(2026, 1, 1)
    out = daily.catch_up(pairs, today=start)
    assert out['ran'] == [1913] and daily.catch_up(pairs, today=start)['ran'] == []          # a second call the same day does nothing
    first = db.query("SELECT item_id, store_id, qty FROM inventory.orders WHERE who = 'auto'")
    waiting = db.query("SELECT count(*) AS n FROM inventory.review_queue WHERE state = 'open'").iloc[0, 0]
    assert len(first) > 0 and waiting > 0
    item, store, qty = first.iloc[0]
    assert get_inventory(item, store)['on_order_units'] >= qty
    assert not orders.place_order(item, store, 'tester')['ok']                              # already ordered: no second order

    assert daily.catch_up(pairs, today=start + timedelta(days=3))['ran'] == [1914, 1915, 1916]     # days missed are worked through
    assert stock.today() == 1916
    assert db.query("SELECT count(*) AS n FROM inventory.review_queue WHERE state = 'expired'").iloc[0, 0] >= waiting

    again = daily.catch_up(pairs, today=start + timedelta(days=29))
    assert (again['round'], again['day'], again['ran']) == (2, 1913, [1913]) and stock.today() == 1913
    original = pd.read_csv(config.SYNTHETIC_DIR / 'inventory_snapshot.csv')
    now = pd.read_csv(config.STOCK_FILE)
    assert now['on_hand'].equals(original['on_hand'])                                       # the original stock again
    assert set(db.query('SELECT DISTINCT round_no FROM inventory.orders')['round_no']) == {1, 2}      # history keeps both rounds
    assert {r['round'] for r in history.entries('auto ordered', limit=5000)} == {1, 2}
    assert 'auto ordered' in {r['action'] for r in history.entries('all', limit=5000)}
    assert 'auto ordered' not in {r['action'] for r in history.entries(limit=5000)}


def test_a_day_run_twice_does_not_order_twice(own_database):
    pairs = batch.pick_pairs(40, 'CA', 3)
    daily.catch_up(pairs, today=date(2026, 1, 1))
    count = "SELECT count(*) AS n, sum(qty) AS units FROM inventory.orders"
    before = db.query(count).iloc[0].tolist()
    with db.connect() as conn:
        conn.execute('UPDATE inventory.clock SET done_day = 0')                              # as if the run had stopped half way
    daily.catch_up(pairs, today=date(2026, 1, 1))
    assert db.query(count).iloc[0].tolist() == before


def test_small_orders_approved_by_rule_are_saved_correctly(own_database):
    batch.run_batch(batch.pick_pairs(30, 'CA', 1), batch_id='tiers')
    waiting = batch.assign_tiers('tiers', 10_000, dry_run=True)['auto_approved']
    assert waiting > 0 and batch.assign_tiers('tiers', 10_000)['auto_approved'] == waiting
    rows = db.query("SELECT reviewer, placed_day, final_qty, order_qty, state FROM inventory.review_queue WHERE batch_id = 'tiers'")
    assert set(rows['reviewer']) == {'rule:auto_small'} and set(rows['placed_day']) == {1913} and set(rows['state']) == {'approved'}
    assert rows['final_qty'].equals(rows['order_qty'])


def test_no_order_by_hand_while_the_daily_run_is_going_on(own_database):
    with psycopg.connect(config.PG_DSN, autocommit=True) as running:
        running.execute('SELECT pg_advisory_lock(%s)', (daily.LOCK_ID,))
        out = orders.place_order('FOODS_3_090', 'CA_3', 'sam')
        assert not out['ok'] and out['status'] == 409 and 'try again' in out['error']
    with daily.no_run_going_on() as free:
        assert free


def test_a_decision_takes_its_day_from_the_calendar(own_database):
    daily.catch_up(batch.pick_pairs(30, 'CA', 1), today=date(2026, 1, 1))
    queue_id = int(batch.list_queue('open', 1)['id'].iloc[0])
    with db.connect() as conn:
        conn.execute('UPDATE inventory.clock SET day = 1920')                                # the stock copy has not caught up yet
    assert batch.resolve(queue_id, 'approve', 'sam', rebuild=False)['ok']
    assert db.query('SELECT placed_day FROM inventory.review_queue WHERE id = %s', (queue_id,)).iloc[0, 0] == 1920


def test_the_overview_adds_up_todays_orders(own_database):
    daily.catch_up(batch.pick_pairs(40, 'CA', 1), today=date(2026, 1, 1))
    waiting = batch.list_queue('open', 100)
    assert batch.resolve(int(waiting['id'].iloc[0]), 'approve', 'sam')['ok']
    lines, still = overview.todays_orders(1913)
    outcomes = [line[0] for line in lines]
    assert outcomes.count('Approved') == 1 and outcomes.count('Waiting') == len(still) == len(waiting) - 1
    assert outcomes.count('Ordered automatically') == db.query('SELECT count(*) AS n FROM inventory.orders').iloc[0, 0]
    page = overview.page()
    assert "Today's orders" in page and 'Waiting for approval' in page and 'could not' not in page
