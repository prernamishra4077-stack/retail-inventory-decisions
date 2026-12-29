"""The dashboard page, the reasons behind the risk and the 'what if' hooks."""
import re
import pytest
from fastapi.testclient import TestClient

from app import app
from retail_inventory import dashboard, decide_order, stockout_model
from retail_inventory.tools import forecast as demand
from retail_inventory.tools.inventory import get_inventory

pytestmark = pytest.mark.needs_data
client = TestClient(app, raise_server_exceptions=False)
ITEM, STORE = 'FOODS_3_090', 'CA_3'


def test_what_if_hooks_default_to_the_normal_decision():
    assert decide_order(ITEM, STORE) == decide_order(ITEM, STORE, demand_factor=1.0, extra_lead_days=0)


def test_what_if_hooks_move_the_numbers_the_right_way():
    base = decide_order(ITEM, STORE)
    more, less = decide_order(ITEM, STORE, demand_factor=1.15), decide_order(ITEM, STORE, demand_factor=0.85)
    assert less['expected_demand_window'] < base['expected_demand_window'] < more['expected_demand_window']
    slower = decide_order(ITEM, STORE, extra_lead_days=3)
    assert slower['window_days'] == base['window_days'] + 3 and slower['lead_time_mean_days'] == base['lead_time_mean_days'] + 3

    def no_order(out):
        return next(o for o in out['options'] if o['option'] == 'no_order')['stockout_prob']
    assert no_order(less) <= no_order(base) <= no_order(more)
    for bad in ({'demand_factor': 0}, {'demand_factor': 'x'}, {'extra_lead_days': -1}, {'extra_lead_days': 1.5}, {'extra_lead_days': True}):
        assert decide_order(ITEM, STORE, **bad)['ok'] is False


def test_reasons_are_three_plain_things_from_the_model():
    if stockout_model.load_model() is None:
        pytest.skip('the trained model has not been built')
    y, _ = demand._history(ITEM, STORE, demand.DEFAULT_CUTOFF)
    reasons = stockout_model.explain(ITEM, STORE, get_inventory(ITEM, STORE), y, 7, 0, False)
    assert 1 <= len(reasons) <= 3 and all(r['label'] and isinstance(r['raises'], bool) and '_' not in r['label'] for r in reasons)
    assert stockout_model.explain(ITEM, STORE, get_inventory(ITEM, STORE), y, 30, 0, False) is None          # outside what the model covers


def test_dashboard_data_and_stock_path():
    data = dashboard.collect(ITEM, STORE)
    assert data['ok'] and data['low'] <= data['high'] and len(data['outlook']['future']) == 4 and len(data['stores']) == 10
    assert all(w['low'] <= w['expected'] <= w['high'] for w in data['outlook']['future'])
    assert len(data['with_order']) == len(data['without_order']) == data['window'] + 1
    assert all(a >= b >= 0 for a, b in zip(data['with_order'], data['without_order']))                    # ordering never leaves less stock
    assert [w['label'] for w in data['what_ifs']][0] == 'As things are now' and len(data['what_ifs']) == len(dashboard.WHAT_IFS)


def test_dashboard_page_and_errors():
    page = client.get('/dashboard', params={'item': ITEM, 'store': STORE})
    assert page.status_code == 200
    for part in ('Stock you have', 'Chance of running out', 'Recommended order', 'Weekly sales and forecast', 'Top reasons for the risk', 'What if things change?', 'This item in every store',
                 'Waiting for approval', 'Your decision', 'money you may lose by order size', 'What does "money you may lose" mean', 'AI explanation', 'Approval history'):
        assert part in page.text, part
    assert page.text.count('<svg') == 3
    assert 'The two risk estimates disagree' in client.get('/dashboard', params={'item': 'HOUSEHOLD_2_068', 'store': 'CA_1'}).text      # 64% against 37%
    unknown = client.get('/dashboard', params={'item': '<script>x</script>', 'store': STORE})
    assert unknown.status_code == 404 and '<script>x' not in unknown.text
    assert client.get('/dashboard', params={'max_stockout_prob': 2}).status_code == 422
    assert 'value="0.3"' in client.get('/', params={'max_stockout_prob': 0.3}).text      # the settings stay in the form


def test_settings_show_the_usual_numbers():
    page = client.get('/').text
    for name, usual in (('cover_days', '7'), ('max_stockout_prob', '0.6'), ('order_budget', '1500'), ('missed_sale_multiplier', '1'), ('waste_multiplier', '1')):
        assert f'name="{name}"' in page and re.search(f'name="{name}"[^>]*placeholder="{usual}"', page), name
    assert '(usual: 1500)' in page and 'placeholder="usual"' not in page


def test_the_sales_card_says_where_the_days_come_from():
    from retail_inventory.report import build_report
    bracket = '(12 days for standard delivery, then 7 days after it arrives; fast delivery takes 6 days)'
    page = client.get('/', params={'item': 'HOUSEHOLD_1_413', 'store': 'CA_2'}).text
    assert 'Expected sales, next 19 days<b>' in page and 'Standard delivery takes<b>12 days</b>' in page and 'Fast delivery takes<b>6 days</b>' in page and 'Then planned after arrival<b>7 days</b>' in page
    assert bracket in ' '.join(build_report('HOUSEHOLD_1_413', 'CA_2').split())


def test_dashboard_says_when_nothing_fits_the_spending_limit():
    small = dashboard.collect(ITEM, STORE, {'order_budget': 100})                  # some units fit: order the most that does
    assert 0 < small['chosen']['order_qty'] and small['chosen']['order_cost'] <= 100 and small['over_budget'] is None
    data = dashboard.collect(ITEM, STORE, {'order_budget': 0.5})                   # not even one pack fits
    assert data['chosen']['order_qty'] == 0 and data['over_budget']['order_qty'] > 0 and data['over_budget']['order_cost'] > 0.5
    page = client.get('/dashboard', params={'item': ITEM, 'store': STORE, 'order_budget': 0.5})
    assert 'Nothing fits your limit' in page.text and 'nothing fits your spending limit' in page.text
    assert dashboard.collect(ITEM, STORE, {'order_budget': 100000})['over_budget'] is None
