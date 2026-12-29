"""The trained stockout model should behave the way a manager expects: more stock, a bigger or faster order, or lower sales never raise the risk;
a slower or less reliable supplier never lowers it. The constraints are set in the model; these tests check what the saved model really does."""
import numpy as np
import pytest

from retail_inventory import batch, stockout_model as sm
from retail_inventory.tools import forecast as demand
from retail_inventory.tools.inventory import get_inventory

pytestmark = pytest.mark.needs_data
TOLERANCE = 1e-9


@pytest.fixture(scope='module')
def world():
    model = sm.load_model()
    if model is None or model.get('kind') != 'lightgbm':
        pytest.skip('no trained boosting model')
    rows, history = [], []
    for item, store in batch.pick_pairs(300, '', 21):
        inv = get_inventory(item, store)
        y, error = demand._history(item, store, demand.DEFAULT_CUTOFF)
        if inv['ok'] and not error and len(y) >= 91:
            rows.append((item, inv))
            history.append(np.asarray(y[-91:], float))
    inv = [r[1] for r in rows]

    def column(key):
        return np.array([v[key] for v in inv], float)
    window = np.ceil(column('supplier_mean_lead_time_days')).astype(int) + 7

    def features(hist, on_hand):
        return sm.make_features(hist, on_hand, column('on_order_units'), column('on_order_arrives_in_days'), column('supplier_mean_lead_time_days'),
                                column('supplier_lead_time_std_days'), column('supplier_on_time_rate'), window, [r[0].split('_')[0] for r in rows])

    def risk(table):
        return np.asarray(sm._booster(model).predict(table[model['features']]))
    return {'model': model, 'hist': np.stack(history), 'column': column, 'features': features, 'risk': risk, 'n': len(rows)}


def wrong_way(steps, direction):
    """(share of items whose risk moves the wrong way, the largest move in points). direction -1: the risk must not rise as we go along the steps."""
    bad, worst = np.zeros(len(steps[0]), bool), 0.0
    for before, after in zip(steps[:-1], steps[1:]):
        move = (after - before) * -direction
        bad |= move > TOLERANCE
        worst = max(worst, float(move.max()))
    return float(bad.mean()), 100 * worst


@pytest.mark.parametrize('feature', sorted(sm.MONOTONE))
def test_each_constrained_input_moves_the_risk_the_right_way_when_changed_alone(world, feature):
    base = sm.add_order(world['features'](world['hist'], world['column']('on_hand')), 0, False)
    values = base[feature].to_numpy()
    low, high = np.quantile(values, 0.05), np.quantile(values, 0.95)
    steps = []
    for v in np.linspace(low, high, 6):
        changed = base.copy()
        changed[feature] = v
        steps.append(world['risk'](changed))
    assert wrong_way(steps, sm.MONOTONE[feature])[0] == 0.0, feature


def test_a_bigger_order_and_fast_delivery_never_raise_the_risk(world):
    base = world['features'](world['hist'], world['column']('on_hand'))
    demand_window = np.maximum(np.expm1(base['log_demand_window'].to_numpy()), 0.5)
    sizes = [world['risk'](sm.add_order(base, share * demand_window, False)) for share in (0, 0.25, 0.5, 1, 2)]
    assert wrong_way(sizes, -1) == (0.0, 0.0)
    assert wrong_way([world['risk'](sm.add_order(base, demand_window, False)), world['risk'](sm.add_order(base, demand_window, True))], -1) == (0.0, 0.0)


def test_more_stock_and_lower_sales_rarely_raise_the_risk_and_never_by_much(world):
    """End to end, with every input that changes along with stock or sales: a few items still move the wrong way because trend and the
    share of stock on order are not constrained. The bounds are the measured behaviour (1% and 3% to 6% of items, at most 0.4 and 5 points) with some room."""
    f, risk, hist, on_hand = world['features'], world['risk'], world['hist'], world['column']('on_hand')
    more_stock = [risk(sm.add_order(f(hist, on_hand * m), 0, False)) for m in (1, 1.5, 2, 3, 5)]
    share, worst = wrong_way(more_stock, -1)
    assert share <= 0.03 and worst <= 2.0
    higher_sales = [risk(sm.add_order(f(hist * m, on_hand), 0, False)) for m in (1, 1.25, 1.5, 2)]
    share, worst = wrong_way(higher_sales, +1)
    assert share <= 0.10 and worst <= 8.0
