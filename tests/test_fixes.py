"""Regression tests for the second code review: tool input checks, tuning edge cases, queue and CLI fixes."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import app
from retail_inventory import batch, call_tool, decide_order, tuning
from retail_inventory.tools import forecast, inventory

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app, raise_server_exceptions=False)


# ---------- tuning (no data needed)
def test_check_multipliers():
    assert tuning.check_multipliers([3, 1, 1.0, 0.5]) == (0.5, 1, 3)
    for bad in ([1], [], [1, 99], [-1, 2], [1, float('nan')], ['a', 2], 5, [None, 1], list(range(10))):
        with pytest.raises(ValueError):
            tuning.check_multipliers(bad)


def test_tuning_report_does_not_divide_by_zero_when_nothing_is_ordered():
    summary = pd.DataFrame({'series': [10, 10], 'needs_approval': [10, 4], 'orders': [0, 5], 'order_spend': [0.0, 50.0], 'avg_qty': [0.0, 2.0], 'predicted_stockout_rate': [0.6, 0.3],
                            'real_stockout_rate': [0.6, 0.3], 'real_lost_units': [9.0, 4.0], 'other_cost': [0.0, 3.0]}, index=pd.Index([1, 3], name='multiplier'))
    costs = pd.DataFrame({'u=1': [0.0, 0.0], 'u=2': [0.0, 1.0], 'u=3': [0.0, 2.0], 'u=5': [0.0, 3.0]}, index=pd.Index([1, 3], name='multiplier'))
    blocks = tuning.build_blocks({'summary': summary, 'costs': costs, 'replayed': True, 'series': 10, 'stores': '', 'multipliers': (1, 3), 'settings': {}, 'held_out_only': True})
    assert any(b[0] == 'bullets' for b in blocks)


# ---------- queue rules (the checks run before the database is touched)
def test_resolve_rejects_blank_reviewers_before_touching_the_database():
    for who in ('', '   ', None, 5):
        out = batch.resolve(1, 'approve', who)
        assert out['ok'] is False and out['status'] == 422
    assert batch.resolve(1, 'change', 'ann', final_qty=True, note='x')['ok'] is False
    assert batch.resolve(1, 'change', 'ann', final_qty=-1, note='x')['status'] == 422


def test_cli_validates_its_options():
    def run(*args):
        return subprocess.run([sys.executable, str(ROOT / 'main.py'), *args], capture_output=True, text=True, timeout=120, cwd=ROOT)
    out = run('tune', '--multipliers', '1')
    assert out.returncode == 2 and '--multipliers' in out.stderr
    assert run('tune', '--multipliers', '1,99').returncode == 2
    out = run('tune', '--open')
    assert out.returncode == 2 and '--open needs --out' in out.stderr
    assert run('report', 'FOODS_3_090', 'CA_3', '--open').returncode == 2


# ---------- tools never raise (need the data)
@pytest.mark.needs_data
@pytest.mark.parametrize('call', [
    lambda: forecast.forecast_demand('FOODS_3_090', 'CA_3', horizon=True),
    lambda: forecast.forecast_demand(['FOODS_3_090'], 'CA_3'),
    lambda: forecast.forecast_demand('FOODS_3_090', 'CA_3', cutoff='x'),
    lambda: forecast.forecast_demand('FOODS_3_090', 'CA_3', cutoff=True),
    lambda: forecast.forecast_range('FOODS_3_090', 'CA_3', service_level='x'),
    lambda: forecast.forecast_range('FOODS_3_090', 'CA_3', service_level=True),
    lambda: forecast.forecast_range('FOODS_3_090', 'CA_3', window_days=True),
    lambda: forecast.get_recent_sales('FOODS_3_090', 'CA_3', days=True),
    lambda: forecast.classify_series(None, 'CA_3'),
    lambda: inventory.get_inventory(['a'], 'CA_3'),
    lambda: inventory.recommend_order('FOODS_3_090', 'CA_3', review_days='x'),
    lambda: inventory.recommend_order('FOODS_3_090', 'CA_3', review_days=True),
    lambda: inventory.recommend_order('FOODS_3_090', 'CA_3', lead_time_buffer_std='x'),
    lambda: inventory.recommend_order('FOODS_3_090', 'CA_3', service_level='x'),
    lambda: decide_order('FOODS_3_090', 'CA_3', compare_qty='x'),
    lambda: decide_order('FOODS_3_090', 'CA_3', compare_qty=-5),
    lambda: decide_order('FOODS_3_090', 'CA_3', compare_qty=2.5),
    lambda: decide_order('FOODS_3_090', 'CA_3', compare_qty=True),
    lambda: decide_order(5, 'CA_3'),
    lambda: call_tool('forecast_demand', item_id='FOODS_3_090', store_id='CA_3', horizon=True),
])
def test_tools_answer_bad_input_with_an_error_not_an_exception(call):
    out = call()
    assert out['ok'] is False and out['error']


@pytest.mark.needs_data
def test_a_valid_compare_qty_still_works_and_forecasts_are_cached_safely():
    out = decide_order('FOODS_3_090', 'CA_3', compare_qty=30.0)
    assert out['ok'] and out['compared']['order_qty'] == 30
    a = forecast.forecast_demand('FOODS_3_090', 'CA_3')
    a['forecast_daily'][0] = -1                                          # a caller changing its copy must not change the cache
    assert forecast.forecast_demand('FOODS_3_090', 'CA_3')['forecast_daily'][0] != -1


@pytest.mark.needs_data
def test_incomplete_inventory_data_is_an_error_not_a_crash(monkeypatch):
    files = inventory._tables()
    broken = dict(files)
    broken['inventory'] = files['inventory'].copy()
    broken['inventory'].loc['FOODS_3_090_CA_3', 'supplier_id'] = 'NO_SUCH_SUPPLIER'
    monkeypatch.setattr(inventory, '_tables', lambda: broken)
    out = inventory.get_inventory('FOODS_3_090', 'CA_3')
    assert out['ok'] is False and 'incomplete or invalid' in out['error']
    nan_shelf = dict(files)
    nan_shelf['inventory'] = files['inventory'].copy()
    nan_shelf['inventory']['shelf_life_days'] = nan_shelf['inventory']['shelf_life_days'].astype(float)
    nan_shelf['inventory'].loc['FOODS_3_090_CA_3', 'shelf_life_days'] = float('nan')
    monkeypatch.setattr(inventory, '_tables', lambda: nan_shelf)
    out = inventory.get_inventory('FOODS_3_090', 'CA_3')
    assert out['ok'] and out['shelf_life_days'] is None


# ---------- batch sampling and tuning with real data
@pytest.mark.needs_data
def test_store_prefix_is_case_insensitive_and_unmatched_prefix_is_empty():
    assert len(batch.pick_pairs(5, 'ca', 1)) == 5 and all(s.startswith('CA_') for _, s in batch.pick_pairs(20, 'ca', 1))
    assert batch.pick_pairs(5, 'ZZ') == []
    item, store = batch.pick_pairs(1, 'TX_1', 2)[0]
    assert store == 'TX_1' and item.count('_') == 2


@pytest.mark.needs_data
def test_tune_says_when_no_series_match():
    with pytest.raises(ValueError, match='no series match'):
        tuning.tune(n=10, stores='ZZ', multipliers=(1, 2))


@pytest.mark.needs_data
def test_break_even_section_never_repeats_a_quantity():
    import re
    from retail_inventory.report import build_report
    for item, store in (('FOODS_1_085', 'CA_3'), ('HOBBIES_1_001', 'CA_3'), ('FOODS_3_090', 'CA_3'), ('HOUSEHOLD_2_508', 'CA_4')):
        text = ' '.join(build_report(item, store, {'max_stockout_prob': 1, 'order_budget': 100000}).split())
        if 'How much would a missed sale have to cost' not in text:
            continue
        section = text.split('How much would a missed sale have to cost to justify more stock?')[1].split('Change ')[0]
        quantities = re.findall(r'\((\d+) units, \d+ more\)', section)
        assert len(quantities) == len(set(quantities)), (item, quantities)


# ---------- the API with the database (skipped when Postgres is not running)
@pytest.mark.needs_db
def test_review_queue_returns_valid_json_even_with_null_cells(monkeypatch):
    frame = pd.DataFrame([{'id': 1, 'batch_id': 'b', 'item_id': 'FOODS_3_090', 'store_id': 'CA_3', 'option': 'x', 'order_qty': 3, 'order_cost': float('nan'),
                           'reasons': ['r'], 'state': 'open', 'reviewer': None, 'final_qty': float('nan'), 'note': None, 'settings': {'review_days': 7}}])
    monkeypatch.setattr(batch, 'list_queue', lambda state, limit: frame)
    out = client.get('/review-queue')
    assert out.status_code == 200
    row = json.loads(out.text)[0]
    assert row['order_cost'] is None and row['final_qty'] is None and row['report_url'].startswith('/report?')


@pytest.mark.needs_db
def test_resolve_status_codes():
    assert client.post('/review-queue/999999999/resolve', json={'decision': 'approve', 'reviewer': 'ann'}).status_code == 404
    assert client.post('/review-queue/1/resolve', json={'decision': 'approve', 'reviewer': '   '}).status_code == 422


# ---------- third review
def test_ask_json_prints_only_json(monkeypatch, capsys):
    import main
    from retail_inventory import db, pipeline
    record = {'run_id': 'abc', 'final_status': 'ready', 'final_reason': 'all stages passed', 'seconds': 1.0, 'item': 'FOODS_3_090', 'store': 'CA_3',
              'stages': {'decision': {'option': 'service_0.9', 'order_qty': 40, 'answer': 'Order 40 units.\nDECISION: option=service_0.9 order_qty=40'}}}
    monkeypatch.setattr(db, 'query', lambda *a, **k: None)
    monkeypatch.setattr(db, 'save_run', lambda r: None)
    monkeypatch.setattr(pipeline, 'run_pipeline', lambda q, settings=None: record)
    args = main.build_parser().parse_args(['ask', 'Should we reorder FOODS_3_090 in CA_3?', '--json'])
    assert args.func(args) == 0
    out = capsys.readouterr().out
    data = json.loads(out)                                                     # the whole stdout is one JSON object
    assert data['decision_qty'] == 40 and data['explanation'] == 'Order 40 units.' and 'full breakdown' not in out


def test_the_prompt_and_the_warning_check_agree():
    from retail_inventory.agents import decision_agent
    words = decision_agent.WARNING_WORDS['trained_risk_model_not_used']
    assert any(w in 'the risk comes from what-if scenarios' for w in words) and any(w in 'it uses the what if simulation' for w in words)


def test_stores_is_a_503_when_the_inventory_files_are_missing(monkeypatch):
    from retail_inventory.tools import inventory as inv
    monkeypatch.setattr(inv, '_tables', lambda: (_ for _ in ()).throw(FileNotFoundError('inventory_snapshot.csv')))
    out = client.get('/stores')
    assert out.status_code == 503 and 'inventory data not available' in out.json()['detail']
    assert client.get('/items', params={'q': 'FOODS'}).status_code == 503


@pytest.mark.needs_data
def test_tune_stops_early_when_nothing_can_be_decided(monkeypatch):
    monkeypatch.setattr(tuning, 'sample_pairs', lambda *a, **k: [('NOPE_1_001', 'CA_1')] * 3)
    tuning._tune_cached.cache_clear()
    with pytest.raises(ValueError, match='could not answer'):
        tuning.tune(n=3, multipliers=(1, 2))


def test_the_trained_model_is_not_used_beyond_28_days():
    from retail_inventory import stockout_model
    model = {'review_range': [4, 14]}
    probs, why = stockout_model.option_probabilities('FOODS_3_090', 'CA_3', {'supplier_mean_lead_time_days': 20.0}, [1.0] * 200, 14, [(0, False)], model=model)
    assert probs is None and '28 days' in why and '34' in why


def test_report_details_for_empty_and_edge_cases():
    from retail_inventory import report
    blocks = [('loss_chart', [('Do not order', [0.0, 0.0, 0.0, 0.0])], [('Cost of missed sales', '#b42318')] * 4)]
    assert 'no cost' in report.to_text(blocks) and 'no cost' in report.to_markdown(blocks)
    svg = report._svg_options([(10, 5.0, 0.9, False), (90, 100.0, 0.1, True)], 1, 1500.0, 0.5)
    assert 'text-anchor="end"' in svg and '90 (fast)' in svg and '>10<' in svg


@pytest.mark.needs_data
def test_no_order_report_is_not_styled_as_a_warning():
    from retail_inventory.report import build_blocks
    for item, store in (('FOODS_2_100', 'CA_3'), ('FOODS_3_090', 'CA_3')):
        blocks, status = build_blocks(item, store, {'max_stockout_prob': 1, 'order_budget': 100000})
        kpi = next(b for b in blocks if b[0] == 'kpis')[1][0]
        assert kpi[3] == ('warn' if status == 'needs_approval' else 'good'), (item, status, kpi)


# ---------- leftover wording and risk disagreement
@pytest.mark.needs_data
def test_the_simulation_reports_both_kinds_of_future():
    out = decide_order('FOODS_3_090', 'CA_3', max_stockout_prob=0.2)
    ch = out['chosen']
    assert 0 <= ch['stockout_prob_sim'] <= 1 and ch['leftover_if_surplus'] >= 0 and ch['lost_units_if_short'] >= 0
    p = ch['stockout_prob_sim']                                       # futures with no missed sale are one part of the average leftover (a late delivery can leave stock after a gap)
    assert (1 - p) * ch['leftover_if_surplus'] <= ch['expected_leftover_units'] + 0.01
    assert out['options'][0]['stockout_prob_sim'] is not None


@pytest.mark.needs_data
def test_report_explains_the_average_and_warns_when_the_two_risks_disagree():
    from retail_inventory.report import build_report
    text = ' '.join(build_report('HOUSEHOLD_2_068', 'CA_1').split())
    assert 'That is an average of two different outcomes' in text and 'You will not end up with the average itself' in text
    assert 'The two risk estimates disagree here: the trained model says' in text and 'treat the money figures as rough' in text
    assert 'on average' in text and 'units left over' in text
    from retail_inventory import decide_order
    for item, store in (('FOODS_1_085', 'CA_3'), ('FOODS_3_090', 'CA_3')):            # the warning appears exactly when the estimates are more than 20 points apart
        ch = decide_order(item, store)['chosen']
        other = ' '.join(build_report(item, store).split())
        assert ('The two risk estimates disagree' in other) == (abs(ch['stockout_prob'] - ch['stockout_prob_simulated']) > 0.2)
