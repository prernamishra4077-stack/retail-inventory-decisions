"""API tests that need neither the database nor the language model: input validation only."""
import pytest
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_docs_page_exists():
    assert client.get('/docs').status_code == 200


def test_ask_rejects_bad_settings_and_questions():
    q = 'Should we reorder FOODS_3_090 in CA_3?'
    assert client.post('/ask', json={'question': q, 'settings': {'service_level': 5}}).status_code == 422
    assert client.post('/ask', json={'question': q, 'settings': {'lead_time_days': 1}}).status_code == 422
    assert client.post('/ask', json={'question': 'a'}).status_code == 422
    assert client.post('/ask', json={}).status_code == 422


def test_review_queue_rejects_unknown_state():
    assert client.get('/review-queue', params={'state': 'nonsense'}).status_code == 422


@pytest.mark.needs_data
def test_instant_report_endpoint_html_and_text():
    html = client.get('/report', params={'item': 'FOODS_3_090', 'store': 'CA_3'})
    assert html.status_code == 200 and html.headers['content-type'].startswith('text/html') and 'Money you may lose' in html.text and 'Technical details' in html.text
    text = client.get('/report', params={'item': 'FOODS_3_090', 'store': 'CA_3', 'format': 'text', 'waste_multiplier': 3})
    assert text.status_code == 200 and 'Cost of unsold stock: 3x the usual for this item' in text.text


@pytest.mark.needs_data
def test_report_endpoint_errors():
    assert client.get('/report', params={'item': 'FOODS_9_999', 'store': 'CA_1'}).status_code == 404
    assert client.get('/report', params={'item': 'FOODS_3_090', 'store': 'CA_3', 'format': 'pdf'}).status_code == 422


@pytest.mark.needs_data
def test_cover_days_is_validated_and_used():
    assert client.post('/ask', json={'question': 'Should we reorder FOODS_3_090 in CA_3?', 'settings': {'cover_days': 0}}).status_code == 422
    assert client.post('/ask', json={'question': 'Should we reorder FOODS_3_090 in CA_3?', 'settings': {'cover_days': 61}}).status_code == 422
    assert client.get('/report', params={'item': 'FOODS_3_090', 'store': 'CA_3', 'cover_days': 90}).status_code == 422
    page = client.get('/report', params={'item': 'FOODS_3_090', 'store': 'CA_3', 'cover_days': 30, 'format': 'text'})
    assert page.status_code == 200 and '30 days after it arrives' in ' '.join(page.text.split())


def test_report_and_queue_validate_query_parameters():
    base = {'item': 'FOODS_3_090', 'store': 'CA_3'}
    for bad in ({'service_level': 1.5}, {'waste_multiplier': -1}, {'max_stockout_prob': 2}, {'order_budget': -5}):
        assert client.get('/report', params={**base, **bad}).status_code == 422, bad
    assert client.get('/review-queue', params={'limit': -1}).status_code == 422


@pytest.mark.needs_data
def test_report_formats_and_pickers():
    base = {'item': 'FOODS_3_090', 'store': 'CA_3'}
    md = client.get('/report', params={**base, 'format': 'markdown'})
    assert md.status_code == 200 and md.text.startswith('# Should we reorder') and 'text/markdown' in md.headers['content-type']
    data = client.get('/report', params={**base, 'format': 'json'}).json()
    assert data['status'] in ('order', 'no_order', 'needs_approval') and any(b[0] == 'kpis' for b in data['blocks'])
    html = client.get('/report', params=base).text
    assert 'class="kpis"' in html and '@media print' in html
    assert client.get('/report', params={**base, 'format': 'pdf'}).status_code == 422
    page = client.get('/')
    assert page.status_code == 200 and 'Reorder decisions' in page.text and 'name="order_budget"' in page.text
    assert 'CA_3' in client.get('/stores').json()
    assert 'FOODS_3_090' in client.get('/items', params={'q': 'foods_3_09'}).json()
    assert client.get('/items', params={'q': 'a'}).status_code == 422


def test_old_page_addresses_lead_to_the_one_page():
    for url in ('/ui', '/queue', '/dashboard'):
        out = client.get(url + '?item=FOODS_1_085&store=CA_3', follow_redirects=False)
        assert out.status_code in (302, 307) and out.headers['location'] == '/?item=FOODS_1_085&store=CA_3', url


def test_database_down_is_503_not_500(monkeypatch):
    import psycopg
    from retail_inventory import db

    def broken(*args, **kwargs):
        raise psycopg.OperationalError('connection refused')
    monkeypatch.setattr(db, 'query', broken)
    for url in ('/runs/abc', '/review-queue'):
        out = client.get(url)
        assert out.status_code == 503 and 'database is not reachable' in out.json()['detail'], url


def test_missed_sale_multiplier_in_the_api():
    q = 'Should we reorder FOODS_3_090 in CA_3?'
    assert client.post('/ask', json={'question': q, 'settings': {'missed_sale_multiplier': 21}}).status_code == 422
    assert client.post('/ask', json={'question': q, 'settings': {'missed_sale_multiplier': -1}}).status_code == 422
    assert client.get('/report', params={'item': 'FOODS_3_090', 'store': 'CA_3', 'missed_sale_multiplier': 25}).status_code == 422
    assert 'missed_sale_multiplier' in client.get('/').text


@pytest.mark.needs_data
def test_tuning_page_and_its_checks():
    page = client.get('/tuning', params={'n': 20, 'multipliers': '1,3'})
    assert page.status_code == 200 and 'How much extra stock to hold to avoid empty shelves' in page.text and '<svg' in page.text
    assert client.get('/tuning', params={'multipliers': '1'}).status_code == 422                 # need at least two values to compare
    assert client.get('/tuning', params={'multipliers': '1,99'}).status_code == 422
    assert client.get('/tuning', params={'multipliers': 'a,b'}).status_code == 422
    assert client.get('/tuning', params={'n': 5}).status_code == 422
    assert client.get('/tuning', params={'stores': 'CA/../'}).status_code == 422
    assert client.get('/tuning', params={'n': 20, 'multipliers': '1,3', 'format': 'json'}).json()['series'] == 20
    assert 'href="tuning"' in client.get('/').text


@pytest.mark.needs_data
def test_tuning_with_no_matching_store_is_a_clear_422_not_a_crash():
    page = client.get('/tuning', params={'stores': 'ZZ'})
    assert page.status_code == 422 and 'no series match' in page.json()['detail']


@pytest.mark.needs_data
def test_items_needs_real_text():
    assert client.get('/items', params={'q': '  '}).status_code == 422
    assert 'FOODS_3_090' in client.get('/items', params={'q': ' FOODS_3_09 '}).json()


def test_the_page_handles_an_error_answer_from_the_queue():
    html = client.get('/').text
    assert 'Array.isArray(j)' in html and 'The server did not answer' in html          # a 503 body is not a list: show its message, do not crash
    assert 'docker start retail-agents-pg' not in html
