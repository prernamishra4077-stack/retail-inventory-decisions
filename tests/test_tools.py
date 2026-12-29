"""Tests of the tools. They need the data files but no database and no language model."""
import pytest

from retail_inventory import (call_tool, classify_series, decide_order, forecast_demand, forecast_range,
                              get_inventory, recommend_order)

pytestmark = pytest.mark.needs_data
ITEM, STORE = 'FOODS_3_090', 'CA_3'


def test_classify_series():
    out = classify_series(ITEM, STORE)
    assert out['ok'] and out['series_class'] in ('smooth', 'erratic', 'intermittent', 'lumpy', 'no sales')


def test_forecast_demand_shape_and_values():
    out = forecast_demand(ITEM, STORE)
    assert out['ok'] and len(out['forecast_daily']) == 28
    assert all(v >= 0 for v in out['forecast_daily'])
    assert out['forecast_total'] == pytest.approx(sum(out['forecast_daily']), abs=0.2)


@pytest.mark.parametrize('call', [
    lambda: forecast_demand('NOT_AN_ITEM', 'CA_1'),
    lambda: forecast_demand(ITEM, STORE, horizon=0),
    lambda: forecast_demand(ITEM, STORE, cutoff=5),
    lambda: forecast_range(ITEM, STORE, service_level=1.5),
    lambda: get_inventory('FOODS_9_999', 'CA_1'),
    lambda: recommend_order('FOODS_9_999', 'CA_1'),
    lambda: decide_order('FOODS_9_999', 'CA_1'),
])
def test_bad_input_returns_error_dict_and_never_raises(call):
    out = call()
    assert out['ok'] is False and out['error']


def test_call_tool_unknown_name_does_not_raise():
    assert call_tool('no_such_tool')['ok'] is False


def test_recommend_order_respects_pack_size():
    out = recommend_order(ITEM, STORE)
    inv = get_inventory(ITEM, STORE)
    assert out['ok'] and out['order_qty'] % inv['pack_size'] == 0


def test_decide_order_is_deterministic_and_inside_its_options():
    a, b = decide_order(ITEM, STORE), decide_order(ITEM, STORE)
    assert a['chosen'] == b['chosen'] and a['status'] == b['status']
    assert a['status'] in ('order', 'no_order', 'needs_approval')
    assert a['chosen']['option'] in [o['option'] for o in a['options']]


def test_decide_order_accepts_a_waste_multiplier():
    out = decide_order('HOUSEHOLD_2_508', 'CA_4', waste_multiplier=5)
    assert out['ok'] and out['chosen']['order_qty'] >= 0


def test_report_contains_settings_options_and_comparison():
    from retail_inventory.report import build_report
    text = build_report(ITEM, STORE, {'waste_multiplier': 3, 'order_budget': 800})
    for part in ('Based on:', 'All settings behind this answer', 'Cost of unsold stock: 3x the usual for this item', 'All options tested', 'Why', 'Money you may lose', 'you set this'):
        assert part in text


def test_report_for_unknown_item_is_a_message_not_an_exception():
    from retail_inventory.report import build_report
    assert build_report('FOODS_9_999', 'CA_1').startswith('No report')


def test_longer_cover_days_gives_a_longer_window_and_a_warning():
    short, long_ = decide_order(ITEM, STORE, review_days=7), decide_order(ITEM, STORE, review_days=30)
    assert long_['ok'] and long_['window_days'] > short['window_days']
    assert long_['expected_demand_window'] > short['expected_demand_window']
    assert any(w.startswith('long_window') for w in long_['warnings'])


def test_report_with_30_cover_days_warns_about_long_planning():
    from retail_inventory.report import build_report
    text = build_report(ITEM, STORE, {'review_days': 30})
    text = ' '.join(text.split())
    assert '30 days after it arrives' in text and 'Be careful' in text


def test_decide_order_rejects_nonsense_settings():
    for bad in ({'review_days': 0}, {'order_budget': -1}, {'max_stockout_prob': 2}, {'waste_multiplier': None}, {'review_days': True}):
        out = decide_order(ITEM, STORE, **bad)
        assert out['ok'] is False and 'must be' in out['error'], bad


def test_report_keeps_fast_delivery_label_and_ignores_none_settings():
    from retail_inventory.report import build_report
    text = build_report(ITEM, STORE, {'review_days': None, 'order_budget': 100000, 'max_stockout_prob': 1, 'waste_multiplier': 0.2})
    assert text.startswith('=') and 'RECOMMENDED' in text


def test_forecast_is_cached_but_callers_get_their_own_copy():
    from retail_inventory.tools import forecast as demand
    demand.clear_caches()
    first = demand.forecast_demand(ITEM, STORE)
    first['forecast_daily'][0] = 999
    first['warnings'].append('changed by caller')
    again = demand.forecast_demand(ITEM, STORE)
    assert again['forecast_daily'][0] != 999 and 'changed by caller' not in again['warnings']
    assert len(demand._FORECASTS) == 1
    assert demand.forecast_demand(ITEM, STORE, horizon=99)['ok'] is False and len(demand._FORECASTS) == 1


def test_cli_report_writes_a_file(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / 'r.md'
    done = subprocess.run([sys.executable, 'main.py', 'report', ITEM, STORE, '--format', 'markdown', '--cover-days', '14', '--out', str(out)], cwd=root, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert out.read_text().startswith('# Should we reorder') and '14 days after it arrives' in out.read_text()
    bad = subprocess.run([sys.executable, 'main.py', 'report', 'NOPE_1_001', STORE], cwd=root, capture_output=True, text=True)
    assert bad.returncode == 1 and 'No report' in bad.stderr


def test_report_has_charts_and_a_sensitivity_table():
    from retail_inventory.report import build_blocks, build_report
    blocks, _ = build_blocks(ITEM, STORE, {'review_days': 14})
    kinds = [b[0] for b in blocks]
    assert 'loss_chart' in kinds and 'options_chart' in kinds
    sens = [b for b in blocks if b[0] == 'table' and b[1][0] == 'Days the order should last']
    assert len(sens) == 1 and [r[0].split(' ')[0] for r in sens[0][2]] == ['7', '14', '30'] and '(your choice)' in sens[0][2][1][0]
    html = build_report(ITEM, STORE, {'review_days': 14}, 'html')
    assert html.count('<svg') == 2 and 'your risk limit' in html and 'spending limit' in html
    assert 'Where the money is lost' in build_report(ITEM, STORE, None, 'text')


def test_batch_runs_once_per_pair_and_always_closes_its_row(monkeypatch):
    from retail_inventory import batch
    calls, sql = [], []

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, query, params=None):
            sql.append(query.split()[0] + ' ' + query.split()[1])

    monkeypatch.setattr(batch.db, 'connect', lambda: FakeConn())
    monkeypatch.setattr(batch, 'CHUNK', 2)

    def fake_decide(item, store, **kw):
        calls.append((item, store))
        if item == 'BOOM':
            raise RuntimeError('database went away')
        return {'ok': False, 'error': 'x'}
    monkeypatch.setattr(batch, 'decide_order', fake_decide)
    out = batch.run_batch([('A', 'CA_1'), ('A', 'CA_1'), ('B', 'CA_1')])
    assert calls == [('A', 'CA_1'), ('B', 'CA_1')] and out['n_series'] == 2 and out['n_errors'] == 2
    assert sql[-1] == 'UPDATE inventory.batches'


def test_pick_pairs_gives_distinct_series_from_the_chosen_stores():
    from retail_inventory import batch
    pairs = batch.pick_pairs(25, 'CA', seed=1)
    assert len(pairs) == len(set(pairs)) == 25 and all(store.startswith('CA') for _, store in pairs)
    assert batch.pick_pairs(25, 'CA', seed=1) == pairs


def test_report_says_chance_of_running_out_and_cost_of_unsold_stock():
    from retail_inventory.report import build_report
    text = ' '.join(build_report(ITEM, STORE, {'review_days': 14, 'order_budget': 100000, 'max_stockout_prob': 1}).split())
    for part in ('Will we run out of stock? And what if we have too much?', 'chance that at least one customer finds the shelf empty',
                 'Cost of unsold stock', 'Value of unsold units (at cost)', 'shelf life'):
        assert part in text, part
    assert 'Chance of running out' in text and '%' in text


def test_missed_sale_multiplier_scales_only_the_cost_of_missed_sales():
    base = decide_order(ITEM, STORE, max_stockout_prob=1, order_budget=100000)
    triple = decide_order(ITEM, STORE, max_stockout_prob=1, order_budget=100000, missed_sale_multiplier=3)
    a, b = ({(o['order_qty'], o['expedite']): o for o in out['options']} for out in (base, triple))
    assert len(a.keys() & b.keys()) >= 5                                 # the best-balance quantity itself moves with the cost of a missed sale
    for key in a.keys() & b.keys():
        assert abs(b[key]['lost_margin'] - 3 * a[key]['lost_margin']) <= 0.002 + 1e-3 * a[key]['lost_margin']     # only this cost changes
        assert b[key]['waste_cost'] == a[key]['waste_cost'] and b[key]['stockout_prob'] == a[key]['stockout_prob'] and b[key]['expected_lost_units'] == a[key]['expected_lost_units']


def test_a_higher_cost_of_a_missed_sale_never_shrinks_the_order():
    for item, store in ((ITEM, STORE), ('FOODS_1_085', 'CA_3'), ('HOBBIES_1_001', 'CA_3')):
        quantities = [decide_order(item, store, max_stockout_prob=1, order_budget=100000, missed_sale_multiplier=m)['chosen']['order_qty'] for m in (0, 1, 3, 10)]
        assert quantities == sorted(quantities), (item, quantities)
    zero = decide_order('FOODS_1_085', 'CA_3', max_stockout_prob=1, order_budget=100000, missed_sale_multiplier=0)
    assert zero['chosen']['order_qty'] == 0 and zero['chosen']['lost_margin'] == 0           # nobody cares about missed sales: do not order


def test_missed_sale_multiplier_is_validated():
    for bad in (-1, 51, None, True, 'x'):
        out = decide_order(ITEM, STORE, missed_sale_multiplier=bad)
        assert out['ok'] is False and 'missed_sale_multiplier must be' in out['error'], bad


def test_report_shows_the_setting_and_the_break_even_price_of_a_missed_sale():
    from retail_inventory.report import build_report
    text = ' '.join(build_report('FOODS_1_085', 'CA_3', {'missed_sale_multiplier': 2, 'max_stockout_prob': 1, 'order_budget': 100000}).split())
    for part in ('Cost of a missed sale: 2x its margin', 'you set this', 'How much would a missed sale have to cost to justify more stock?',
                 'would pay for itself only if one missed sale cost more than', 'Right now one missed sale is counted at', 'plus the customers and goodwill you lose'):
        assert part in text, part


def test_tuning_compares_settings_side_by_side():
    from retail_inventory import tuning
    result = tuning.tune(n=12, multipliers=(0, 1, 5))
    summary = result['summary']
    assert list(summary.index) == [0, 1, 5] and (summary['series'] == summary['series'].iloc[0]).all()
    assert summary['order_spend'].iloc[-1] > summary['order_spend'].iloc[0] and summary['needs_approval'].iloc[-1] <= summary['needs_approval'].iloc[0]   # more care for missed sales: more spend, fewer approvals (supplier minimums make single steps uneven)
    assert result['replayed'] and (summary['real_stockout_rate'].between(0, 1)).all() and result['costs'].shape == (3, len(tuning.TRUE_COSTS))
    text = ' '.join(tuning.build_tuning_report('text', n=12, multipliers=(0, 1, 5)).split())
    for part in ('HOW MUCH EXTRA STOCK TO HOLD TO AVOID EMPTY SHELVES', '1x (profit only, default)', 'Really ran out', 'The cheapest setting if a missed sale really costs', 'How to read this'):
        assert part in text, part
    assert '<svg' in tuning.build_tuning_report('html', n=12, multipliers=(0, 1, 5))
