"""The synthetic cost of unsold stock per item."""
import pytest

from retail_inventory import decide_order, item_costs


def test_waste_rate_falls_with_shelf_life_and_is_steady():
    short, medium, long_ = (item_costs.waste_rate_for(d, 'X_1_001') for d in (10, 30, 365))
    assert short > medium > long_ and 0.03 <= long_ <= 0.07 and 0.25 <= short <= 0.52
    assert item_costs.waste_rate_for(14, 'FOODS_1_001') == item_costs.waste_rate_for(14, 'FOODS_1_001')       # the same item always gets the same rate
    assert len({item_costs.waste_rate_for(14, f'FOODS_1_{n:03d}') for n in range(40)}) > 20                      # items differ from each other
    assert all(0.7 * 0.33 <= item_costs.waste_rate_for(14, f'FOODS_1_{n:03d}') <= 1.3 * 0.34 for n in range(100))


@pytest.mark.needs_data
def test_unknown_item_falls_back_to_the_old_category_rate():
    assert item_costs.waste_rate('FOODS_9_999', 'FOODS') == 0.30
    assert item_costs.waste_rate('NOPE_9_999', 'HOBBIES') == 0.05


@pytest.mark.needs_data
def test_table_covers_every_item_and_follows_the_departments():
    table = item_costs.build()
    assert len(table) == 3049 and table['waste_rate'].between(0.02, 0.6).all()
    by_dept = table.groupby('dept_id')['waste_rate'].mean()
    assert by_dept['FOODS_2'] > by_dept['FOODS_1'] > by_dept['FOODS_3'] > by_dept['HOUSEHOLD_1']                  # 10 days > 14 days > 30 days > a year


@pytest.mark.needs_data
def test_the_decision_uses_the_items_own_rate_and_says_so():
    out = decide_order('FOODS_2_100', 'CA_3', max_stockout_prob=1, order_budget=100000)
    assert out['waste_rate'] == item_costs.waste_rate('FOODS_2_100') and out['shelf_life_days'] == 10
    toy = decide_order('HOBBIES_1_001', 'CA_3', max_stockout_prob=1, order_budget=100000)
    assert toy['waste_rate'] < 0.07 < out['waste_rate']
    double = decide_order('FOODS_2_100', 'CA_3', max_stockout_prob=1, order_budget=100000, waste_multiplier=2)
    a, b = ({(o['order_qty'], o['expedite']): o for o in x['options']} for x in (out, double))
    assert all(abs(b[k]['waste_cost'] - 2 * a[k]['waste_cost']) <= 0.002 + 1e-3 * a[k]['waste_cost'] for k in a)    # the multiplier scales the item's own rate


@pytest.mark.needs_data
def test_a_real_file_replaces_the_synthetic_numbers(tmp_path, monkeypatch):
    path = tmp_path / 'item_costs.csv'
    table = item_costs.build()
    table.loc[table['item_id'] == 'FOODS_2_100', 'waste_rate'] = 0.9
    table.to_csv(path, index=False)
    monkeypatch.setattr(item_costs, 'FILE', path)
    item_costs._cache.clear()
    try:
        assert item_costs.waste_rate('FOODS_2_100') == 0.9
    finally:
        item_costs._cache.clear()
