"""The trained stockout model and its scoring. Toy-data tests need nothing; the rest need the M5 files (needs_data)."""
import json

import numpy as np
import pandas as pd
import pytest

from retail_inventory import stockout_model as sm


def test_a_new_order_counts_from_its_arrival_day():
    sales = np.array([[1, 1, 1, 1, 1]], float)
    args = (sales, np.array([1.0]), np.array([0.0]), np.array([0]), np.array([5]))
    assert sm.realized_stockout(*args)[0]                                                      # 1 unit, 5 sold
    assert not sm.realized_stockout(*args, extra_qty=np.array([4.0]), extra_arrives=np.array([2]))[0]
    assert sm.realized_stockout(*args, extra_qty=np.array([4.0]), extra_arrives=np.array([4]))[0]     # empty on day 2, order arrives too late


def test_realized_stockout_follows_the_real_timeline():
    sales = np.array([[1, 1, 1, 1, 1]], float)
    one = lambda **k: sm.realized_stockout(sales, np.array([k.get('on_hand', 2)], float), np.array([k.get('on_order', 0)], float), np.array([k.get('arrives', 0)]), np.array([k.get('window', 5)]))[0]
    assert one(on_hand=2) and not one(on_hand=5)                                  # 5 sold, stock 2 or 5
    assert not one(on_hand=2, on_order=3, arrives=3)                              # the order arrives on day 3, before stock runs out
    assert one(on_hand=1, on_order=10, arrives=4)                                 # empty on day 2, long before the delivery
    assert not one(on_hand=2, window=2) and one(on_hand=2, window=3)              # only the planning window counts


def test_scores_and_auc_on_known_cases():
    y = np.array([0, 0, 1, 1])
    assert sm.auc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0 and sm.auc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0 and sm.auc(y, [0.5] * 4) == 0.5
    perfect, coin = sm.scores(y, [0, 0, 1, 1]), sm.scores(y, [0.5] * 4)
    assert perfect['brier'] < 1e-6 and abs(coin['brier'] - 0.25) < 1e-9 and np.isnan(sm.auc([1, 1], [0.2, 0.9]))
    table = sm.calibration(y, [0.1, 0.1, 0.9, 0.9])
    assert table['actually_stocked_out'].tolist() == [0.0, 1.0]


def test_logistic_learns_a_simple_rule_and_survives_json():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({name: rng.normal(size=600) for name in sm.FEATURES})
    y = (X['cover28'] + 0.3 * rng.normal(size=600) < 0).astype(int)
    model = sm.fit_logistic(X, y)
    p = sm.predict_logistic(json.loads(json.dumps(model)), X)
    assert sm.auc(y, p) > 0.9 and ((p > 0) & (p < 1)).all()
    assert model['coef'][sm.FEATURES.index('cover28')] < 0                       # more cover, less chance of running out


def test_test_items_are_a_fixed_tenth():
    items = [f'FOODS_1_{n:03d}' for n in range(1, 400)]
    flags = [sm.is_test_item(i) for i in items]
    assert flags == [sm.is_test_item(i) for i in items] and 0.05 < np.mean(flags) < 0.16


@pytest.mark.needs_data
def test_table_has_clean_features_and_a_plausible_stockout_rate():
    table = sm.build_table()
    assert len(table) > 25000 and table[sm.FEATURES].notna().all().all() and np.isfinite(table[sm.FEATURES].to_numpy()).all()
    assert set(table['stockout'].unique()) == {0, 1} and 0.3 < table['stockout'].mean() < 0.9


@pytest.fixture(scope='module')
def quick_model():
    """A small boosting model trained on 4,000 series, so these tests do not depend on the saved model file."""
    arrays = sm.load_arrays()
    small = sm.subset(arrays, np.arange(len(arrays['on_hand'])) % 7 == 0)
    X, y = sm.build_training(small)
    booster = sm.fit_boosting(X, y, rounds=40)
    return {'kind': 'lightgbm', 'features': sm.FEATURES, 'model_string': booster.model_to_string(), 'trained_series': len(small['on_hand']), 'trained_rows': len(y),
            'review_range': list(sm.REVIEW_RANGE),
            'backtest': {'held_out_rows': 100, 'held_out_series': 25, 'actual_rate': 0.45, 'simulation_mean': 0.39, 'model_mean': 0.46, 'brier_model': 0.15, 'brier_simulation': 0.17}}


@pytest.fixture
def with_model(quick_model, tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(quick_model))
    monkeypatch.setattr(sm, 'MODEL_FILE', path)
    return path


@pytest.mark.needs_data
def test_hypothetical_order_of_zero_is_the_no_order_outcome():
    arrays = sm.load_arrays()
    small = sm.subset(arrays, np.arange(len(arrays['on_hand'])) % 11 == 0)
    _, label, qty = sm.hypothetical_orders(small, 0, 0, np.random.default_rng(0), review_days=7)
    direct = sm.realized_stockout(small['future'], small['on_hand'], small['on_order'], small['arrives'], sm.window_for(small['lead_mean'], 7))
    assert (label == direct.astype(int)).all() and (qty == 0).all()


@pytest.mark.needs_data
def test_bigger_or_faster_orders_never_look_riskier(with_model):
    for item, store in (('FOODS_3_090', 'CA_3'), ('FOODS_1_085', 'CA_3'), ('HOBBIES_1_001', 'TX_2')):
        slow = [sm.predict_for(item, store, 7, q, False) for q in (0, 10, 50, 200, 1000)]
        fast = [sm.predict_for(item, store, 7, q, True) for q in (10, 50, 200, 1000)]
        assert all(0 <= p <= 1 for p in slow + fast), item
        assert slow == sorted(slow, reverse=True), (item, slow)
        assert all(f <= s + 1e-12 for f, s in zip(fast, slow[1:])), (item, fast, slow)
    assert sm.predict_for('NOPE_1_001', 'CA_3') is None


@pytest.mark.needs_data
def test_decision_uses_the_trained_risk_but_keeps_the_simulated_money(with_model):
    from retail_inventory.tools.decision import decide_order
    trained = decide_order('FOODS_1_085', 'CA_3')
    simulated = decide_order('FOODS_1_085', 'CA_3', risk_model='simulation')
    assert trained['risk_source'] == 'trained_model' and simulated['risk_source'] == 'simulation'
    by_key = lambda out: {(o['order_qty'], o['expedite']): o for o in out['options']}          # noqa: E731
    a, b = by_key(trained), by_key(simulated)
    assert a.keys() == b.keys()
    for key in a:
        assert a[key]['expected_cost'] == b[key]['expected_cost'] and a[key]['lost_margin'] == b[key]['lost_margin']      # money: the simulation, both times
        assert a[key]['stockout_prob_simulated'] == b[key]['stockout_prob']                                               # the old number is kept next to the new one
    assert any(a[k]['stockout_prob'] != b[k]['stockout_prob'] for k in a)
    assert decide_order('FOODS_1_085', 'CA_3', risk_model='guess')['ok'] is False


@pytest.mark.needs_data
def test_decision_falls_back_to_the_simulation_when_the_model_does_not_apply(with_model, tmp_path, monkeypatch):
    from retail_inventory.tools.decision import decide_order
    far = decide_order('FOODS_1_085', 'CA_3', review_days=30)
    assert far['risk_source'] == 'simulation' and any(w.startswith('trained_risk_model_not_used') and 'covers 4 to 14' in w for w in far['warnings'])
    monkeypatch.setattr(sm, 'MODEL_FILE', tmp_path / 'missing.json')
    none = decide_order('FOODS_1_085', 'CA_3')
    assert none['risk_source'] == 'simulation' and any('has not been built yet' in w for w in none['warnings'])


@pytest.mark.needs_data
def test_report_says_where_the_chance_comes_from(with_model):
    from retail_inventory.report import build_report
    seven = ' '.join(build_report('FOODS_3_090', 'CA_3', {'order_budget': 100000, 'max_stockout_prob': 1}).split())
    assert 'How we estimate this: from what really happened after past orders' in seven and 'Brier' not in seven[:seven.upper().index('TECHNICAL DETAILS')]
    assert 'closer to what really happened than the simulation' in seven and 'Chance from the what-if simulation' in seven and 'trained on about 4,' in seven
    thirty = ' '.join(build_report('FOODS_3_090', 'CA_3', {'review_days': 30, 'order_budget': 100000, 'max_stockout_prob': 1}).split())
    assert 'How we estimate this: from 2,000 what-if scenarios' in thirty and 'the trained model was not used' in thirty
    assert 'Chance from the what-if simulation' not in thirty
