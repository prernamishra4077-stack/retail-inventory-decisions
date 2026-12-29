"""The working stock copy and the tracker. No database needed."""
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import app
from retail_inventory import batch, config, daily, history, plain, stock, tuning
from retail_inventory.tools import forecast
from retail_inventory.tools.decision import decide_order
from retail_inventory.tools.inventory import get_inventory

client = TestClient(app, raise_server_exceptions=False)

INVENTORY = pd.DataFrame([{'item_id': 'A', 'store_id': 'S', 'supplier_id': 'X', 'on_hand': 5, 'on_order_units': 0, 'on_order_arrives_in_days': 0, 'as_of_day': 1913},
                          {'item_id': 'B', 'store_id': 'S', 'supplier_id': 'X', 'on_hand': 5, 'on_order_units': 3, 'on_order_arrives_in_days': 2, 'as_of_day': 1913}])
SUPPLIERS = pd.DataFrame([{'supplier_id': 'X', 'mean_lead_time_days': 2.5}])
SALES = np.zeros((2, 1941), dtype=int)
SALES[:, 1913:1918] = 2                      # both sell 2 a day on days 1914 to 1918


def order(item, qty, days=None, placed=1913):
    return {'item_id': item, 'store_id': 'S', 'qty': qty, 'days': days, 'placed_day': placed}


def test_orders_wait_on_order_until_their_day():
    out, totals = stock.simulate(INVENTORY, SUPPLIERS, [order('A', 10, 4.0), order('unknown', 7)], None, 1913)
    assert out['on_hand'].tolist() == [5, 5] and out['on_order_units'].tolist() == [10, 3] and out['on_order_arrives_in_days'].tolist() == [4, 2]
    assert totals == {'arrived': 0, 'sold': 0, 'missed': 0} and INVENTORY['on_order_units'].tolist() == [0, 3]


def test_days_passing_move_units_to_the_shelf_and_sell_them():
    out, totals = stock.simulate(INVENTORY, SUPPLIERS, [order('A', 10, 4.0)], SALES, 1916)       # 3 days: A's order is not there yet
    assert out['on_hand'].tolist() == [0, 2] and out['on_order_units'].tolist() == [10, 0] and out['on_order_arrives_in_days'].tolist() == [1, 0]
    assert totals == {'arrived': 3, 'sold': 11, 'missed': 1} and out['as_of_day'].tolist() == [1916, 1916]
    out, totals = stock.simulate(INVENTORY, SUPPLIERS, [order('A', 10, 4.0)], SALES, 1918)       # it arrived on day 1917
    assert out['on_hand'].tolist() == [6, 0] and out['on_order_units'].tolist() == [0, 0]
    assert totals['arrived'] == 13 and totals['missed'] == 3


def test_an_order_placed_later_counts_from_its_own_day():
    out, _ = stock.simulate(INVENTORY, SUPPLIERS, [order('A', 4, None, 1915)], SALES, 1916)       # supplier's usual 2.5 days, so 3
    assert out['on_order_units'].iloc[0] == 4 and out['on_order_arrives_in_days'].iloc[0] == 2


def test_the_engine_reads_the_copy_once_it_exists():
    assert stock.current_file().name == 'inventory_snapshot.csv'
    config.STOCK_FILE.write_text('x')
    assert stock.current_file() == config.STOCK_FILE


def test_the_history_page_and_download_are_safe(monkeypatch):
    rows = [{'time': pd.Timestamp('2026-01-02 03:04'), 'round': 1, 'who': '<b>x</b>', 'action': 'approved', 'item_id': 'A', 'store_id': 'S', 'qty': 4.0,
             'delivery': 'fast', 'note': '=HYPERLINK("http://x")'}]
    monkeypatch.setattr(history, 'entries', lambda *a: rows)
    page = client.get('/history')
    assert page.status_code == 200 and '&lt;b&gt;x&lt;/b&gt;' in page.text and '2026-01-02 03:04' in page.text and '<td>4</td>' in page.text
    assert "\'=HYPERLINK" in client.get('/history', params={'format': 'csv'}).text
    assert client.get('/history', params={'action': 'nonsense'}).status_code == 422


def test_a_tracker_that_cannot_save_does_not_break_anything(monkeypatch):
    from retail_inventory import db
    monkeypatch.setenv('ACTIVITY_LOG', 'on')
    monkeypatch.setattr(db, 'connect', lambda **k: (_ for _ in ()).throw(OSError('down')))
    history.record('looked up', 'A', 'S')


def test_the_calendar_and_place_order_check_their_input():
    assert client.post('/next-day', json={'days': 1}).status_code == 404            # the calendar cannot be moved from the web
    assert client.post('/orders', json={'item': 'A', 'store': 'S', 'name': ''}).status_code == 422
    assert client.post('/orders', json={'item': 'A', 'store': 'S', 'name': 'x', 'qty': 999}).status_code == 422
    assert client.post('/orders', json={'item': 'A', 'store': 'S', 'name': 'x', 'delivery': 'drone'}).status_code == 422


def test_the_calendar_follows_the_date_and_starts_again_after_29_days():
    start = date(2026, 12, 28)
    assert daily.target(start, 0, start) == (1, 1913)
    assert daily.target(start, 0, date(2027, 1, 25)) == (1, 1941)
    assert daily.target(start, 0, date(2027, 1, 26)) == (2, 1913)
    assert daily.target(start, 2, date(2026, 12, 29)) == (1, 1916)                  # two skipped days
    assert daily.target(start, 0, date(2026, 1, 1)) == (1, 1913)                    # a clock set back
    assert daily.date_of(start, 0, 1, 1941) == date(2027, 1, 25) and daily.date_of(start, 0, 2, 1913) == date(2027, 1, 26)


@pytest.mark.needs_data
def test_a_manager_is_asked_only_about_risky_orders_above_50_dollars():
    seen = set()
    for item, store in batch.pick_pairs(120, 'CA', 1):
        out = decide_order(item, store)
        strict = decide_order(item, store, manager_above=0)                 # the same rules without the money condition
        assert out['risk_limit'] == 0.6 and out['chosen'] == strict['chosen']
        if out['status'] != strict['status']:
            assert strict['status'] == 'needs_approval' and out['chosen']['order_cost'] <= 50 and out['waived_reasons']
            seen.add('waived')
        if out['status'] == 'needs_approval':
            over_budget = any('budget' in reason for reason in out['reasons'])
            assert over_budget or out['chosen']['order_cost'] > 50 or strict['chosen']['order_cost'] == 0
            seen.add('asked')
    assert seen == {'waived', 'asked'}


@pytest.mark.needs_data
def test_the_tuning_comparison_does_not_move_with_the_calendar():
    before = tuning.build_tuning_report('json', n=20, multipliers=[1, 3])
    moved = pd.read_csv(config.SYNTHETIC_DIR / 'inventory_snapshot.csv')
    moved['as_of_day'], moved['on_hand'] = 1927, 0
    moved.to_csv(config.STOCK_FILE, index=False)
    tuning._tune_cached.cache_clear()
    assert tuning.build_tuning_report('json', n=20, multipliers=[1, 3]) == before
    assert stock.today() == 1927 and get_inventory('FOODS_3_090', 'CA_3')['on_hand'] == 0       # everything else still sees today's stock


def test_the_place_order_button_comes_back_after_an_error():
    assert "()=>{$('place').disabled=false}" in client.get('/').text


def test_history_can_show_everything_with_the_automatic_orders(monkeypatch):
    asked = []
    monkeypatch.setattr(history, 'entries', lambda action, *a: asked.append(action) or [])
    page = client.get('/history', params={'action': 'all'})
    assert page.status_code == 200 and asked == ['all'] and '<option value="all" selected>everything, with auto orders</option>' in page.text


def test_the_approval_reason_is_in_plain_words():
    text = plain.reason_text('the cheapest option (service_0.9) has stockout probability 0.8, above the limit 0.6')
    assert text == 'even with the recommended order you may still run out (80% chance, your limit is 60%)'
    assert plain.reason_text('the cheapest option (no_order) has stockout probability 0.7, above the limit 0.6').startswith('with no order you may run out (70%')


@pytest.mark.needs_data
def test_the_decision_box_is_near_the_top_of_the_page():
    page = client.get('/', params={'item': 'FOODS_3_090', 'store': 'CA_3'}).text
    assert page.index('id="decide"') < page.index('standard or fast delivery') and 'id="flash"' in page


def test_several_orders_are_approved_with_one_stock_rebuild(monkeypatch):
    calls, rebuilt = [], []
    monkeypatch.setattr(batch, 'resolve', lambda i, d, who, rebuild=True: calls.append((i, d, who, rebuild)) or ({'ok': True} if i != 2 else {'ok': False, 'error': 'entry 2 is already approved'}))
    monkeypatch.setattr(stock, 'rebuild_quietly', lambda: rebuilt.append(1))
    out = client.post('/review-queue/approve', json={'ids': [1, 2, 3, 1], 'reviewer': 'sam'}).json()
    assert out['approved'] == [1, 3] and out['failed'] == [{'id': 2, 'error': 'entry 2 is already approved'}]
    assert calls == [(i, 'approve', 'sam', False) for i in (1, 2, 3)] and rebuilt == [1]
    assert client.post('/review-queue/approve', json={'ids': [1], 'reviewer': ' '}).status_code == 422
    assert client.post('/review-queue/approve', json={'ids': [], 'reviewer': 'sam'}).status_code == 422


@pytest.mark.needs_data
def test_sales_data_is_handed_over_complete(monkeypatch):
    seen, real = [], forecast.pd.read_csv
    monkeypatch.setattr(forecast, '_cache', {})

    def watching(path, *args, **kwargs):
        seen.append('values' in forecast._cache)
        return real(path, *args, **kwargs)
    monkeypatch.setattr(forecast.pd, 'read_csv', watching)
    assert {'values', 'row_of_key', 'first_sale', 'dates', 'lgbm'} <= set(forecast._load())
    assert seen and not any(seen)
