"""Synthetic per-item cost of unsold stock, so a person never has to type it in.

`waste_rate` = the share of an item's unit cost that is lost on a leftover unit (written off, spoiled, or sold at a markdown), for units that
the next week's sales do not use up. The decision already counts only those units, so this is a rate on top of the week of normal stock.

How it is made (all synthetic and reproducible, seed 7; replace data/synthetic/item_costs.csv with real finance numbers when you have them):
  - It falls with shelf life: a unit that lasts a year loses little when it waits, a 10-day chilled unit loses a lot.
        base = 5% + 55% * exp(-shelf_life_days / 21)            ->  10 days 39%, 14 days 33%, 30 days 18%, 365 days 5%
  - Each item differs a little (fragile or bulky, easier or harder to mark down): base * a steady random factor between 0.7 and 1.3 per item.
The old flat assumption (food 30%, everything else 5%) is still the fallback when this table is missing.
"""
import math
import zlib

import pandas as pd

from . import config

FILE = config.SYNTHETIC_DIR / 'item_costs.csv'
SEED = 7
FALLBACK = {'FOODS': 0.30, 'HOUSEHOLD': 0.05, 'HOBBIES': 0.05}

_cache = {}


def typical_waste_rate(shelf_life_days):
    return 0.05 + 0.55 * math.exp(-float(shelf_life_days) / 21.0)


def relative_to_typical(item_id, cat_id, shelf_life_days):
    """How costly this item's unsold stock is compared with a typical item of the same shelf life (1 = typical)."""
    return waste_rate(item_id, cat_id) / typical_waste_rate(shelf_life_days or 365)


def waste_rate_for(shelf_life_days, item_id, seed=SEED):
    """The synthetic waste rate of one item (a steady function of its shelf life and id, so the table can be rebuilt exactly)."""
    base = 0.05 + 0.55 * math.exp(-float(shelf_life_days) / 21.0)
    wobble = 0.7 + 0.6 * (zlib.crc32(f'{seed}:{item_id}'.encode()) % 10_000) / 9_999.0
    return round(min(0.95, base * wobble), 4)


def build():
    """The table for every item in the inventory snapshot: item_id, dept_id, cat_id, shelf_life_days, waste_rate."""
    inv = pd.read_csv(config.SYNTHETIC_DIR / 'inventory_snapshot.csv', usecols=['item_id', 'dept_id', 'cat_id', 'shelf_life_days'])
    items = inv.groupby('item_id', as_index=False).agg(dept_id=('dept_id', 'first'), cat_id=('cat_id', 'first'), shelf_life_days=('shelf_life_days', 'min'))
    items['waste_rate'] = [waste_rate_for(s, i) for s, i in zip(items['shelf_life_days'], items['item_id'])]
    return items


def write():
    """Write data/synthetic/item_costs.csv (python main.py make-costs). Returns the table."""
    table = build()
    table.to_csv(FILE, index=False)
    _cache.clear()
    return table


def load():
    """item_id -> row. Read from the CSV when it exists (so real numbers can replace the synthetic ones), else built in memory."""
    stamp = FILE.stat().st_mtime if FILE.exists() else None
    if _cache.get('stamp') != stamp or 'table' not in _cache:
        table = pd.read_csv(FILE) if stamp is not None else build()
        _cache.update(stamp=stamp, table=table.set_index('item_id'))
    return _cache['table']


def waste_rate(item_id, cat_id=None):
    """The waste rate of an item, or the old category value when the item is not in the table."""
    try:
        value = load().at[item_id, 'waste_rate']
        if value == value:
            return float(value)
    except (KeyError, ValueError, TypeError):
        pass
    return FALLBACK.get(cat_id or str(item_id).split('_')[0], 0.05)
