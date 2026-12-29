"""Inventory tools: turn a demand forecast into a reorder recommendation.

The inventory and supplier files are SYNTHETIC (data/synthetic/).
Same rules as the demand tools: dict out, never raise, warnings inside the answer.
"""
import math
import threading

import numpy as np
import pandas as pd

from .. import stock, supplier_terms
from . import forecast as demand

_files = {}
_original_files = {}        # kept apart, so a comparison on the starting day never changes what other requests see


_tables_lock = threading.Lock()


def _tables():
    if stock.frozen():
        if 'inventory' not in _original_files:
            inventory = pd.read_csv(demand.config.SYNTHETIC_DIR / stock.ORIGINAL)
            inventory['key'] = inventory['item_id'] + '_' + inventory['store_id']
            _original_files['suppliers'] = pd.read_csv(demand.config.SYNTHETIC_DIR / 'suppliers.csv').set_index('supplier_id')
            _original_files['inventory'] = inventory.set_index('key')
        return _original_files
    path = stock.current_file()
    changed = (str(path), path.stat().st_mtime_ns) if path.exists() else None         # an approval writes the file again: read it again
    if 'inventory' not in _files or _files.get('changed', changed) != changed:
        with _tables_lock:
            if 'inventory' not in _files or _files.get('changed', changed) != changed:
                inventory = pd.read_csv(path)
                suppliers = pd.read_csv(demand.config.SYNTHETIC_DIR / 'suppliers.csv')
                inventory['key'] = inventory['item_id'] + '_' + inventory['store_id']
                _files['suppliers'] = suppliers.set_index('supplier_id')
                _files['inventory'] = inventory.set_index('key')       # set before the version: it is the "ready" flag
                _files['changed'] = changed
    return _files


def get_inventory(item_id, store_id):
    """Stock position of one item in one store: on hand, on order (with arrival day), supplier, costs, pack size."""
    try:
        files = _tables()
    except Exception as exc:                      # missing files, database down, empty table
        return demand._fail(f'inventory data not available: {exc}')
    if not isinstance(item_id, str) or not isinstance(store_id, str):
        return demand._fail('item_id and store_id must be text, e.g. FOODS_3_090 and CA_3')
    key = f'{item_id}_{store_id}'
    if key not in files['inventory'].index:
        return demand._fail(f'no inventory record for {key}')
    try:
        row = files['inventory'].loc[key]
        supplier = files['suppliers'].loc[row['supplier_id']]
        shelf_life = row['shelf_life_days']
        terms = supplier_terms.terms(row['supplier_id'])
        wait = supplier_terms.ship_wait_days(terms['order_every_days'], demand.today())   # days until the supplier takes the order
        return {'ok': True, 'item_id': item_id, 'store_id': store_id,
                'on_hand': int(row['on_hand']), 'on_order_units': int(row['on_order_units']),
                'on_order_arrives_in_days': int(row['on_order_arrives_in_days']),
                'unit_cost': float(row['unit_cost']), 'sell_price': float(row['sell_price']),
                'pack_size': int(row['pack_size']), 'shelf_life_days': None if shelf_life != shelf_life else int(shelf_life),       # a missing value stays missing
                'supplier_id': row['supplier_id'],
                'supplier_mean_lead_time_days': float(supplier['mean_lead_time_days']) + wait, 'supplier_ship_wait_days': wait,
                'fill_rate': terms['fill_rate'], 'min_order_qty': terms['min_order_qty'], 'max_order_qty': terms['max_order_qty'], 'order_every_days': terms['order_every_days'],
                'supplier_lead_time_std_days': float(supplier['lead_time_std_days']),
                'supplier_on_time_rate': float(supplier['on_time_rate']), 'warnings': []}
    except (KeyError, ValueError, TypeError) as exc:           # an unknown supplier, an empty cell, a bad number in the data
        return demand._fail(f'inventory record for {key} is incomplete or invalid: {type(exc).__name__}: {exc}')


def recommend_order(item_id, store_id, service_level=0.9, review_days=7, lead_time_buffer_std=1.0):
    """How many units to order now? Covers demand until the next order could arrive:
    window = planned lead time (supplier mean + buffer x std) + review_days.
    Order-up-to level = max(forecast of the window, calibrated range of the window at the service level).
    Order = order-up-to - (on hand + on order), rounded up to whole packs."""
    if not demand.whole_number(review_days) or not (1 <= review_days <= demand.MAX_WINDOW):
        return demand._fail(f'review_days must be a whole number from 1 to {demand.MAX_WINDOW}')
    if not demand.real_number(lead_time_buffer_std) or lead_time_buffer_std < 0:
        return demand._fail('lead_time_buffer_std must be a number >= 0')
    if not demand.real_number(service_level) or not (0.5 <= service_level < 1):
        return demand._fail('service_level must be a number, at least 0.5 and below 1')
    inv = get_inventory(item_id, store_id)
    if not inv['ok']:
        return inv
    warn = []
    lead_plan = math.ceil(inv['supplier_mean_lead_time_days'] + lead_time_buffer_std * inv['supplier_lead_time_std_days'])
    window = lead_plan + int(review_days)
    if window > demand.MAX_WINDOW:
        warn.append(f'window_capped: lead time + review is {window} days, capped at {demand.MAX_WINDOW}')
        window = demand.MAX_WINDOW
    if window > demand.HORIZON:
        warn.append(f'long_window: days beyond {demand.HORIZON} use the last forecast week repeated and an uncalibrated range')
    fc = demand.forecast_demand(item_id, store_id)
    if not fc['ok']:
        return fc
    rng_out = demand.forecast_range(item_id, store_id, service_level=service_level, window_days=window)
    if not rng_out['ok']:
        return rng_out
    warn += fc['warnings'] + rng_out['warnings']

    expected = float(np.sum(demand.daily_for_window(fc['forecast_daily'], window)))
    expected_during_lead = float(np.sum(fc['forecast_daily'][:min(lead_plan, demand.HORIZON)]))
    order_up_to = max(expected, rng_out['units_to_cover'])
    position = inv['on_hand'] + inv['on_order_units']
    need = max(0.0, order_up_to - position)
    pack = inv['pack_size']
    order_qty = supplier_terms.fit_quantity(int(math.ceil(need / pack) * pack) if need > 0 else 0, pack, inv['min_order_qty'], inv['max_order_qty'])

    stock_before_arrival = inv['on_hand'] + (inv['on_order_units'] if inv['on_order_arrives_in_days'] <= lead_plan else 0)
    flags = []
    if stock_before_arrival < expected_during_lead:
        flags.append('stockout_likely_before_delivery')
    if inv['supplier_on_time_rate'] < 0.85:
        flags.append('unreliable_supplier')
    return {'ok': True, 'item_id': item_id, 'store_id': store_id, 'cutoff_day': fc['cutoff_day'], 'series_class': fc['series_class'],
            'service_level': service_level, 'planned_lead_time_days': lead_plan, 'window_days': window,
            'expected_demand_window': round(expected, 1), 'units_to_cover_window': rng_out['units_to_cover'],
            'order_up_to': round(order_up_to, 1), 'inventory_position': position,
            'order_qty': order_qty, 'order_cost': round(order_qty * inv['unit_cost'], 2),
            'flags': flags, 'supplier_id': inv['supplier_id'], 'warnings': warn}


_ID = {'item_id': {'type': 'string', 'description': 'e.g. FOODS_3_090'},
       'store_id': {'type': 'string', 'description': 'e.g. CA_3'}}

INVENTORY_TOOLS = {
    'get_inventory': {'function': get_inventory, 'description': get_inventory.__doc__, 'parameters': {**_ID}},
    'recommend_order': {'function': recommend_order, 'description': recommend_order.__doc__,
                        'parameters': {**_ID, 'service_level': {'type': 'number', 'description': '0.8, 0.9 or 0.95'},
                                       'review_days': {'type': 'integer', 'description': 'days between orders, default 7'},
                                       'lead_time_buffer_std': {'type': 'number', 'description': 'extra lead time in supplier std units, default 1'}}},
}
demand.TOOLS.update(INVENTORY_TOOLS)
