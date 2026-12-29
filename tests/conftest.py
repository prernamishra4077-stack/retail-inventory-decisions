import os
import sys
import tempfile
from pathlib import Path

import pytest

# tests never use your real logins or write to your log file
os.environ['USERS_FILE'] = str(Path(__file__).parent / '.no-users.json')
os.environ['LOG_DIR'] = ''
os.environ['STOCK_FILE'] = str(Path(tempfile.mkdtemp()) / 'inventory_current.csv')     # tests never change your working stock copy
os.environ['ACTIVITY_LOG'] = 'off'                                                    # ...or add lines to your tracker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # so `import app` and `import retail_inventory` work


def pytest_collection_modifyitems(config, items):
    from retail_inventory import config as cfg
    needed = (cfg.RAW_DIR / 'sales_train_evaluation.csv', cfg.SYNTHETIC_DIR / 'inventory_snapshot.csv', cfg.PROCESSED_DIR / 'lightgbm_ca_forecast.npz')
    if not all(path.exists() for path in needed):
        skip = pytest.mark.skip(reason='M5 data files are missing (see README)')
        for item in items:
            if 'needs_data' in item.keywords:
                item.add_marker(skip)
    if not any('needs_db' in item.keywords for item in items):
        return
    try:
        from retail_inventory import db
        db.query('SELECT 1')
    except Exception:
        skip_db = pytest.mark.skip(reason='the Postgres database is not reachable (make db-up)')
        for item in items:
            if 'needs_db' in item.keywords:
                item.add_marker(skip_db)


@pytest.fixture(autouse=True)
def _starting_stock():
    """Every test starts from the original stock, whatever an earlier test approved."""
    yield
    Path(os.environ['STOCK_FILE']).unlink(missing_ok=True)
