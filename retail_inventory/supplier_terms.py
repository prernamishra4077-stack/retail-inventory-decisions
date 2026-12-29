"""Synthetic supplier terms: how full a delivery usually is, the smallest and largest order, and how often the supplier takes orders.

None of this is in the M5 data, so it is made up, steadily per supplier (the same supplier always gets the same terms).
`python main.py make-supplier-terms` writes data/synthetic/supplier_terms.csv; real terms can replace the file."""
import threading
import zlib

import numpy as np
import pandas as pd

from . import config

FILE_NAME = 'supplier_terms.csv'
NEUTRAL = {'fill_rate': 1.0, 'min_order_qty': 0, 'max_order_qty': 100000, 'order_every_days': 1}

_cache = {}
_lock = threading.Lock()


def build(suppliers, seed=11):
    rows = []
    for supplier_id in suppliers['supplier_id']:
        rng = np.random.default_rng(zlib.crc32(f'{supplier_id}_{seed}'.encode()))
        rows.append({'supplier_id': supplier_id, 'fill_rate': round(float(rng.uniform(0.92, 1.0)), 3), 'min_order_qty': int(rng.choice([0, 0, 6, 12, 24])),
                     'max_order_qty': 5000, 'order_every_days': int(rng.choice([1, 1, 1, 3, 7]))})
    return pd.DataFrame(rows)


def save():
    table = build(pd.read_csv(config.SYNTHETIC_DIR / 'suppliers.csv'))
    table.to_csv(config.SYNTHETIC_DIR / FILE_NAME, index=False)
    with _lock:
        _cache.clear()
    return table


def terms(supplier_id):
    """The terms of one supplier (built in memory when the file is missing; neutral terms for an unknown supplier)."""
    with _lock:
        if 'table' not in _cache:
            path = config.SYNTHETIC_DIR / FILE_NAME
            table = pd.read_csv(path) if path.exists() else build(pd.read_csv(config.SYNTHETIC_DIR / 'suppliers.csv'))
            _cache['table'] = {row['supplier_id']: row for row in table.to_dict('records')}
        row = _cache['table'].get(supplier_id)
    if row is None:
        return dict(NEUTRAL)
    return {'fill_rate': float(row['fill_rate']), 'min_order_qty': int(row['min_order_qty']), 'max_order_qty': int(row['max_order_qty']), 'order_every_days': int(row['order_every_days'])}


def ship_wait_days(order_every_days, today):
    """Days until the supplier next takes an order, when it only does so every `order_every_days` days."""
    return (order_every_days - today % order_every_days) % order_every_days if order_every_days > 1 else 0


def fit_quantity(q, pack, min_qty, max_qty):
    """An order the supplier accepts: nothing, or whole packs between the minimum and the maximum."""
    if q <= 0:
        return 0
    q = max(q, min_qty)
    q = int(np.ceil(q / pack) * pack)
    return int(min(q, max_qty // pack * pack))
