"""Retried requests must not act twice: the caller sends an Idempotency-Key header and gets the first answer again."""
import hashlib
import json

from . import db


def request_hash(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def claim(endpoint, key, body):
    """('new', None): go ahead. ('replay', response): answer with the stored response. ('conflict'|'running', None): refuse."""
    digest = request_hash(body)
    with db.connect() as conn:
        done = conn.execute('INSERT INTO inventory.idempotency (endpoint, key, request_hash) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING', (endpoint, key, digest))
        if done.rowcount == 1:
            return 'new', None
        row = conn.execute('SELECT request_hash, response FROM inventory.idempotency WHERE endpoint = %s AND key = %s', (endpoint, key)).fetchone()
    if row is None:
        return 'running', None
    if row[0] != digest:
        return 'conflict', None
    return ('running', None) if row[1] is None else ('replay', row[1])


def finish(endpoint, key, response):
    with db.connect() as conn:
        conn.execute('UPDATE inventory.idempotency SET response = %s WHERE endpoint = %s AND key = %s', (json.dumps(response, default=str), endpoint, key))


def release(endpoint, key):
    """The request failed: a retry with the same key may try again."""
    with db.connect() as conn:
        conn.execute('DELETE FROM inventory.idempotency WHERE endpoint = %s AND key = %s AND response IS NULL', (endpoint, key))
