"""Does the ordering rule adapt when business conditions change, or does it only work under the assumptions it was designed around?

Exploratory, and it may be run again. The same 300 products (never used for design, the first test or the holdout) are run day by day from day 1661 under
the normal world and five changed worlds. Every policy is told the truth about the new world: the supplier's spread and reliability, the storage cost and
the lost-sale cost are given to the optimizer and the newsvendor; the other policies cannot use them. For jumpier sales, only the future changes
(the history the forecast sees is as before), so the forecast is surprised. Policies are compared at the same share of demand sold, as everywhere else; here the three shares are chosen per world,
from the least our policies sell up to the most the simple policies reach, because the changed worlds move every policy's range."""
import json
from datetime import datetime, timezone

from .. import batch, config
from . import holdout, policies

RESULT_FILE = 'sensitivity.json'
START, SEED, SERIES = 1661, 77, 300
SCENARIOS = {
    'normal': ({}, 'The world as in all other tests'),
    'reliable supplier': ({'lead_std_x': 0.25, 'on_time': 0.99}, 'Delivery time varies a quarter as much; 99% of deliveries on time'),
    'unreliable supplier': ({'lead_std_x': 2.0, 'lead_std_min': 3.0, 'on_time': 0.6}, 'Delivery time varies twice as much (at least 3 days); only 60% on time, the rest 5 days late'),
    'high storage cost': ({'holding_x': 5.0}, 'Storage costs 5 times as much (125% of the unit cost a year)'),
    'high lost-sale cost': ({'miss_x': 3.0}, 'A missed sale costs 3 times the profit on it (lost customers)'),
    'jumpier sales': ({'sales_noise': 0.7}, 'Daily sales in the test period vary far more than in the history the forecast sees; same average'),
}


def saved():
    path = config.PROCESSED_DIR / RESULT_FILE
    return json.loads(path.read_text()) if path.exists() else None


def run(progress=print):
    used = [pair for seed in (*holdout.USED_SEEDS, holdout.SEED) for pair in batch.pick_pairs(600, '', seed)]
    result = {'finished_utc': None, 'start': START, 'seed': SEED, 'scenarios': {}}
    for name, (settings, note) in SCENARIOS.items():
        progress(f'scenario: {name}')
        period = policies.evaluate(SERIES, SEED, START, progress=progress, exclude=used, scenario=settings, fills='auto')
        result['scenarios'][name] = {'note': note, 'settings': settings, 'period': period}
    result['finished_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    (config.PROCESSED_DIR / RESULT_FILE).write_text(json.dumps(result, indent=1))
    return result
