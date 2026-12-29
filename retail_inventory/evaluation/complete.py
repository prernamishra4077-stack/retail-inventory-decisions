"""The complete decision system in the day-by-day backtest, on the two holdout periods (the same 600 products as holdout.py).

The plan, written before this was run: the policy 'complete system' is the optimizer plus the spending limit ($1,500 an order) plus an order instead of
"order nothing" when doing nothing breaks the 50% risk limit. The risk is the simulation's, because the trained stockout model was trained on these very days.
Nothing is tuned afterwards. The core optimizer is run again in the same pass and must give exactly the saved holdout numbers."""
import json
from datetime import datetime, timezone

from .. import batch, config
from . import holdout, policies

RESULT_FILE = 'complete_system.json'


def saved():
    path = config.PROCESSED_DIR / RESULT_FILE
    return json.loads(path.read_text()) if path.exists() else None


def run(progress=print):
    if saved() is not None:
        raise RuntimeError(f'the complete system has already been run (data/processed/{RESULT_FILE})')
    first = holdout.saved()
    if first is None:
        raise RuntimeError('run the holdout first (python main.py holdout)')
    used = [pair for seed in holdout.USED_SEEDS for pair in batch.pick_pairs(600, '', seed)]
    result = {'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'periods': {}, 'core_reproduced': {}}
    for day in holdout.PERIODS:
        period = policies.evaluate(holdout.SERIES, holdout.SEED, day, progress=progress, exclude=used)
        result['periods'][str(day)] = period
        before = {row['level']: row['total_cost'] for row in first['periods'][str(day)]['levels']['optimizer']}
        result['core_reproduced'][str(day)] = before == {row['level']: row['total_cost'] for row in period['levels']['optimizer']}
    (config.PROCESSED_DIR / RESULT_FILE).write_text(json.dumps(result, indent=1))
    return result
