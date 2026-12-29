"""A holdout test of the ordering rule that is run ONCE, with everything fixed before the first run.

The plan, written before any result was seen:
  periods   140 days from day 1661 and from day 1381. No ordering backtest had used either (design used day 1521, the test day 1801).
  products  300 per period, seed 2026, none of the products drawn for the design (seed 11) or the test (seed 3).
  rule      the code as it is when the run starts (its fingerprint is saved with the result). Nothing is tuned afterwards.
  measure   cost at the same share of demand sold (80%, 83.2%, 85%, 87.7%) against the best simple policy, with stockout days and unsold stock at the same
            shares, and a 95% interval from drawing the products again with replacement.
A second run is refused: looking again after a change would make these periods as used-up as the first test period."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .. import batch, config
from . import policies

PERIODS = (1661, 1381)
SEED, SERIES = 2026, 300
USED_SEEDS = (11, 3)
RESULT_FILE = 'holdout.json'
FROZEN = ('ordering.py', 'evaluation/policies.py', 'item_costs.py', 'supplier_terms.py')


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()[:16] for name in FROZEN}


def saved():
    path = config.PROCESSED_DIR / RESULT_FILE
    return json.loads(path.read_text()) if path.exists() else None


def run(progress=print):
    if saved() is not None:                      # any result file counts, even an empty one
        raise RuntimeError(f'the holdout has already been run (data/processed/{RESULT_FILE}); it is only a holdout the first time')
    code = fingerprint()
    used = [pair for seed in USED_SEEDS for pair in batch.pick_pairs(600, '', seed)]
    result = {'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'code': code, 'seed': SEED,
              'periods': {str(day): policies.evaluate(SERIES, SEED, day, progress=progress, exclude=used) for day in PERIODS}}
    (config.PROCESSED_DIR / RESULT_FILE).write_text(json.dumps(result, indent=1))
    return result
