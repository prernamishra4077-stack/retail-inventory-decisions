"""Which code, model and data produced a recommendation, so it can be explained and reproduced later."""
import hashlib
import zlib
from functools import lru_cache
from pathlib import Path

from . import config, stock


@lru_cache(maxsize=64)
def _hash(path, mtime, size):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()[:12]


def file_version(path):
    path = Path(path)
    if not path.exists():
        return None
    stat = path.stat()
    return _hash(str(path), stat.st_mtime_ns, stat.st_size)


def model_versions():
    code = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob('*.py')):
        code.update(path.read_bytes())
    data = {'stockout_model': config.PROCESSED_DIR / 'stockout_model.json', 'forecast_weights': config.PROCESSED_DIR / 'forecast_weights.json',
            'lightgbm_forecasts': config.PROCESSED_DIR / 'lightgbm_ca_forecast.npz', 'range_calibration': config.PROCESSED_DIR / 'range_calibration_windows.csv',
            'inventory': stock.current_file(), 'suppliers': config.SYNTHETIC_DIR / 'suppliers.csv',
            'supplier_terms': config.SYNTHETIC_DIR / 'supplier_terms.csv', 'item_costs': config.SYNTHETIC_DIR / 'item_costs.csv'}
    return {'code': code.hexdigest()[:12], **{name: file_version(path) for name, path in data.items()}}


def snapshot(item_id, store_id, settings=None):
    """Everything needed to make the same recommendation again: inputs, business settings, versions, the scenario seed and the result."""
    from .tools.decision import decide_order
    from .tools.inventory import get_inventory
    from .tools import forecast as demand
    names = demand.TOOLS['decide_order']['parameters']
    settings = {k: v for k, v in (settings or {}).items() if k in names}
    out = decide_order(item_id, store_id, **settings)
    result = None
    if out.get('ok'):
        c = out['chosen']
        result = {'option': c['option'], 'order_qty': c['order_qty'], 'order_cost': c['order_cost'], 'stockout_prob': c['stockout_prob'], 'status': out['status']}
    return {'item_id': item_id, 'store_id': store_id, 'settings': settings, 'inputs': get_inventory(item_id, store_id),
            'seed': zlib.crc32(f'{item_id}_{store_id}'.encode()), 'versions': model_versions(), 'result': result}


def reproduce(saved):
    """Make the recommendation again and compare it with a saved snapshot."""
    now = snapshot(saved['item_id'], saved['store_id'], saved['settings'])
    changed = sorted(k for k, v in now['versions'].items() if saved['versions'].get(k) != v)
    return {'same_result': now['result'] == saved['result'], 'changed_versions': changed, 'inputs_changed': now['inputs'] != saved['inputs'],
            'then': saved['result'], 'now': now['result']}
