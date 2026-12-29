"""Both delivery plans are offered and the manager picks one."""
import uuid

import pytest
from fastapi.testclient import TestClient

from app import app
from retail_inventory import batch, db, decide_order, plain
from retail_inventory.report import build_report

pytestmark = pytest.mark.needs_data
client = TestClient(app, raise_server_exceptions=False)
ITEM, STORE = 'FOODS_3_090', 'CA_3'


def test_both_plans_are_offered_and_one_is_the_recommendation():
    for item, store in ((ITEM, STORE), ('FOODS_1_085', 'CA_3')):
        out = decide_order(item, store)
        standard, fast = out['delivery_choices']
        assert (standard['delivery'], fast['delivery']) == ('standard', 'fast') and fast['order_qty'] > 0
        assert [p['recommended'] for p in (standard, fast)].count(True) == 1
        chosen = next(p for p in (standard, fast) if p['recommended'])
        assert (chosen['order_qty'], chosen['option']) == (out['chosen']['order_qty'], out['chosen']['option'])
        assert fast['arrives_in_days'] < standard['arrives_in_days']


def test_report_and_dashboard_show_the_choice():
    assert 'Your choice: standard or fast delivery' in build_report(ITEM, STORE)
    page = client.get('/dashboard', params={'item': ITEM, 'store': STORE}).text
    assert 'Your choice: standard or fast delivery' in page and 'Fast' in page


@pytest.mark.needs_db
def test_the_manager_can_pick_the_other_delivery():
    db.init_schema()
    out = batch.run_batch([(ITEM, STORE)], batch_id='test_' + uuid.uuid4().hex[:8])
    try:
        row = db.query('SELECT id, order_qty, delivery_choices FROM inventory.review_queue WHERE batch_id = %s', (out['batch_id'],)).iloc[0]
        other = next(p for p in row['delivery_choices'] if not p['recommended'])
        url = f"/review-queue/{int(row['id'])}/resolve"
        assert client.post(url, json={'decision': 'approve', 'reviewer': 't', 'delivery': 'drone'}).status_code == 422
        done = client.post(url, json={'decision': 'approve', 'reviewer': 't', 'delivery': other['delivery']})
        assert done.status_code == 200 and done.json()['final_qty'] == other['order_qty'] and done.json()['delivery'] == other['delivery']
        saved = db.query('SELECT order_qty, final_qty, delivery FROM inventory.review_queue WHERE id = %s', (int(row['id']),)).iloc[0]
        assert (saved['order_qty'], saved['final_qty'], saved['delivery']) == (row['order_qty'], other['order_qty'], other['delivery'])      # the recommendation is kept
    finally:
        with db.connect() as conn:
            conn.execute('DELETE FROM inventory.batches WHERE batch_id = %s', (out['batch_id'],))


def test_money_you_may_lose_is_explained_and_adds_up():
    out = decide_order(ITEM, STORE)
    header, rows, note = plain.money_lost_table(out)
    assert header[1:] == ['Order nothing', 'Standard (870 units)', 'Fast (1086 units)'] and rows[-1][0] == plain.MONEY_LOST and 'When to pick fast anyway' in note
    for plan in out['delivery_choices']:
        assert sum(plan[k] for k in ('lost_margin', 'waste_cost', 'holding_cost', 'expedite_cost')) == pytest.approx(plan['expected_cost'], abs=0.01)
    for text in (build_report(ITEM, STORE), client.get('/dashboard', params={'item': ITEM, 'store': STORE}).text):
        assert 'money you may lose' in text.lower() and 'estimated cost' not in text.lower() and 'When to pick fast anyway' in text
