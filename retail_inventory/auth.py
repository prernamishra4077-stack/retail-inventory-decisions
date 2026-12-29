"""Who may use the web app.

Two roles:  'manager' may approve, change, reject and ask the AI;  'viewer' may only look.
Users are kept in data/users.json (never committed). Only a salted scrypt hash of each password is stored.
Create one with:   python main.py add-user NAME --role manager
While no user exists the login is OFF (handy on your own computer, never for a shared server).
"""
import base64
import binascii
import hashlib
import hmac
import json
import os
import re
import secrets

from retail_inventory import config

ROLES = ('manager', 'viewer')
MIN_PASSWORD = 8


def _hash(password, salt):
    return hashlib.scrypt(password.encode('utf-8'), salt=salt, n=2 ** 14, r=8, p=1).hex()


_NOBODY = {'salt': '00' * 16, 'hash': '', 'role': 'viewer'}       # an unknown name costs the same time as a wrong password


def load_users():
    """{name: {'role', 'salt', 'hash'}}. No file = no users. A damaged file raises, so the app never opens up by mistake."""
    try:
        text = config.USERS_FILE.read_text(encoding='utf-8')
    except FileNotFoundError:
        return {}
    users = json.loads(text)
    if not isinstance(users, dict) or not all(isinstance(u, dict) and u.get('role') in ROLES and u.get('salt') and u.get('hash') for u in users.values()):
        raise ValueError(f'{config.USERS_FILE} is not a valid users file')
    return users


def _save(users):
    config.USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp = config.USERS_FILE.with_suffix('.tmp')
    with open(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w', encoding='utf-8') as f:
        json.dump(users, f, indent=1)
    os.replace(temp, config.USERS_FILE)


def add_user(name, password, role):
    """Creates the user, or gives an existing one a new password and role."""
    if not re.fullmatch(r'[A-Za-z0-9_.-]{2,40}', name):
        return {'ok': False, 'error': 'a name is 2 to 40 letters, digits, dot, dash or underscore'}
    if role not in ROLES:
        return {'ok': False, 'error': "role must be 'manager' or 'viewer'"}
    if len(password) < MIN_PASSWORD:
        return {'ok': False, 'error': f'the password needs at least {MIN_PASSWORD} characters'}
    users = load_users()
    salt = secrets.token_bytes(16)
    users[name] = {'role': role, 'salt': salt.hex(), 'hash': _hash(password, salt)}
    _save(users)
    return {'ok': True}


def remove_user(name):
    users = load_users()
    if users.pop(name, None) is None:
        return {'ok': False, 'error': f'no user {name}'}
    _save(users)
    return {'ok': True}


def read_header(header):
    """'Basic <base64 name:password>' -> (name, password), or None."""
    scheme, _, value = (header or '').partition(' ')
    if scheme.lower() != 'basic':
        return None
    try:
        name, separator, password = base64.b64decode(value.strip(), validate=True).decode('utf-8').partition(':')
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    return (name, password) if separator else None


def check(users, name, password):
    """The role when the password is right, otherwise None."""
    user = users.get(name, _NOBODY)
    right = hmac.compare_digest(_hash(password, bytes.fromhex(user['salt'])), user['hash'])
    return user['role'] if right and name in users else None
