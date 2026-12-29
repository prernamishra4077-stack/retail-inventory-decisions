"""Forecast to approval in one go, with a real database and stand-in language-model agents."""
import uuid

import pytest
from fastapi.testclient import TestClient

from app import app
from retail_inventory import batch, db, pipeline

pytestmark = [pytest.mark.needs_data, pytest.mark.needs_db]
client = TestClient(app, raise_server_exceptions=False)


def test_from_batch_to_approval_with_audit_history_and_retries():
    db.init_schema()
    out = batch.run_batch([('FOODS_3_090', 'CA_3')], batch_id='test_' + uuid.uuid4().hex[:8])
    try:
        assert out['n_needs_approval'] == 1
        row = db.query('SELECT id, order_qty, snapshot FROM inventory.review_queue WHERE batch_id = %s', (out['batch_id'],)).iloc[0]
        assert row['snapshot']['versions']['code'] and row['snapshot']['result']['order_qty'] == row['order_qty']
        key, body = uuid.uuid4().hex, {'decision': 'change', 'reviewer': 'tester', 'final_qty': 5, 'note': 'integration test'}
        url = f"/review-queue/{int(row['id'])}/resolve"
        first = client.post(url, json=body, headers={'Idempotency-Key': key})
        retry = client.post(url, json=body, headers={'Idempotency-Key': key})
        assert first.status_code == retry.status_code == 200 and first.json() == retry.json()
        assert client.post(url, json={**body, 'final_qty': 6}, headers={'Idempotency-Key': key}).status_code == 409      # same key, other request
        assert client.post(url, json=body).status_code == 409                                                            # already resolved
        past = batch.history('FOODS_3_090', 'CA_3')
        assert ((past['final_qty'] == 5) & (past['reviewer'] == 'tester') & (past['recommended_qty'] == row['order_qty'])).any()
    finally:
        with db.connect() as conn:
            conn.execute('DELETE FROM inventory.batches WHERE batch_id = %s', (out['batch_id'],))
            conn.execute("DELETE FROM inventory.idempotency WHERE endpoint LIKE 'resolve/%%'")


def test_a_suspicious_question_goes_to_a_person():
    record = {'item': 'FOODS_3_090', 'store': 'CA_3', 'errors': [], 'injection_flags': ['x'],
              'stages': {'analyst': {'status': 'approved', 'order_qty': 1}, 'decision': {'checks': [{'name': 'a', 'passed': True}], 'tool_status': 'order', 'order_qty': 1}}}
    assert pipeline.decide_final_status(record)[0] == 'needs_human'
