"""Login, roles and log lines. No database or language model needed."""
import base64
import logging

import pytest
from fastapi.testclient import TestClient

from app import app
from retail_inventory import auth, batch, config

client = TestClient(app, raise_server_exceptions=False)


def login(name, password):
    return {'Authorization': 'Basic ' + base64.b64encode(f'{name}:{password}'.encode()).decode()}


BOSS, LOOKER = login('boss', 'boss-test-pass'), login('looker', 'looker-test-pass')


@pytest.fixture
def users(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'USERS_FILE', tmp_path / 'users.json')
    assert auth.add_user('boss', 'boss-test-pass', 'manager')['ok']
    assert auth.add_user('looker', 'looker-test-pass', 'viewer')['ok']


def test_passwords_are_stored_only_as_hashes(users):
    text = config.USERS_FILE.read_text()
    assert 'boss-test-pass' not in text and 'looker-test-pass' not in text
    assert config.USERS_FILE.stat().st_mode & 0o077 == 0


def test_bad_users_are_refused(users):
    assert not auth.add_user('a', 'long-enough-pass', 'viewer')['ok']
    assert not auth.add_user('carol', 'short', 'viewer')['ok']
    assert not auth.add_user('carol', 'long-enough-pass', 'admin')['ok']
    assert not auth.remove_user('nobody')['ok']


def test_login_is_off_while_there_are_no_users(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'USERS_FILE', tmp_path / 'none.json')
    assert client.get('/whoami').json() == {'login': False, 'user': None, 'role': None}


def test_every_page_needs_a_login_except_health(users):
    for url in ('/', '/docs', '/openapi.json', '/review-queue', '/whoami', '/report?item=a&store=b'):
        out = client.get(url)
        assert out.status_code == 401 and out.headers['www-authenticate'].startswith('Basic'), url
    assert client.get('/health').status_code != 401
    for header in (login('boss', 'wrong-password'), login('nobody', 'boss-test-pass'), {'Authorization': 'Basic ???'}, {'Authorization': 'Bearer x'}):
        assert client.get('/whoami', headers=header).status_code == 401, header
    assert client.get('/whoami', headers=BOSS).json() == {'login': True, 'user': 'boss', 'role': 'manager'}


def test_a_viewer_may_look_but_not_decide(users, monkeypatch):
    monkeypatch.setattr(batch, 'resolve', lambda *a, **k: pytest.fail('a viewer reached the approval code'))
    assert client.get('/whoami', headers=LOOKER).status_code == 200
    assert client.post('/review-queue/1/resolve', json={'decision': 'approve'}, headers=LOOKER).status_code == 403
    assert client.post('/ask', json={'question': 'Should we reorder?'}, headers=LOOKER).status_code == 403


def test_the_logged_in_name_is_saved_not_the_typed_one(users, monkeypatch):
    seen = []
    monkeypatch.setattr(batch, 'resolve', lambda queue_id, decision, reviewer, *rest: seen.append(reviewer) or {'ok': True, 'id': queue_id})
    assert client.post('/review-queue/1/resolve', json={'decision': 'approve', 'reviewer': 'someone else'}, headers=BOSS).status_code == 200
    assert client.post('/review-queue/1/resolve', json={'decision': 'approve'}, headers=BOSS).status_code == 200
    assert seen == ['boss', 'boss']


def test_another_website_cannot_post_with_your_login(users, monkeypatch):
    """A form on another site can only send plain text or form data without the browser asking first: both must be refused."""
    monkeypatch.setattr(batch, 'resolve', lambda *a, **k: pytest.fail('a plain-text post reached the approval code'))
    body = '{"decision":"approve","reviewer":"x"}'
    for kind in ('text/plain', 'application/x-www-form-urlencoded'):
        assert client.post('/review-queue/1/resolve', content=body, headers={**BOSS, 'Content-Type': kind}).status_code == 422, kind


def test_a_damaged_users_file_closes_the_app(users):
    config.USERS_FILE.write_text('not json')
    assert client.get('/whoami', headers=BOSS).status_code == 503


def test_requests_and_failed_logins_are_logged_without_passwords(users, caplog):
    with caplog.at_level(logging.INFO, logger='retail_inventory'):
        client.get('/whoami', headers=login('boss', 'a-wrong-secret'))
        client.get('/whoami', headers=BOSS)
    assert "failed login for 'boss'" in caplog.text and "-> 200" in caplog.text and "(user 'boss')" in caplog.text
    assert 'a-wrong-secret' not in caplog.text and 'boss-test-pass' not in caplog.text
