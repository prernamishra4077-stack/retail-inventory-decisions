"""Checks of the input data before it is used (Pandera schemas). `python main.py validate` prints every problem; init-db refuses bad data."""
import pandas as pd
import pandera.pandas as pa

from . import config

ID = pa.Check.str_matches(r'^[A-Z]+(_[A-Za-z0-9]+)+$')          # ids are plain codes: free text could carry instructions to a language model
NONNEG = pa.Check.ge(0)

SCHEMAS = {
    'inventory_snapshot.csv': pa.DataFrameSchema({
        'item_id': pa.Column(str, ID), 'store_id': pa.Column(str, ID), 'supplier_id': pa.Column(str, ID),
        'on_hand': pa.Column(int, NONNEG), 'on_order_units': pa.Column(int, NONNEG), 'on_order_arrives_in_days': pa.Column(int, NONNEG),
        'unit_cost': pa.Column(float, pa.Check.gt(0), coerce=True), 'sell_price': pa.Column(float, pa.Check.gt(0), coerce=True), 'pack_size': pa.Column(int, pa.Check.gt(0))},
        unique=['item_id', 'store_id'], checks=pa.Check(lambda d: d['sell_price'] >= d['unit_cost'], error='sell price below unit cost')),
    'suppliers.csv': pa.DataFrameSchema({
        'supplier_id': pa.Column(str, ID, unique=True), 'mean_lead_time_days': pa.Column(float, pa.Check.in_range(1, 60), coerce=True),
        'lead_time_std_days': pa.Column(float, NONNEG, coerce=True), 'on_time_rate': pa.Column(float, pa.Check.in_range(0, 1))}),
    'supplier_terms.csv': pa.DataFrameSchema({
        'supplier_id': pa.Column(str, ID, unique=True), 'fill_rate': pa.Column(float, pa.Check.in_range(0.8, 1.0), coerce=True),
        'min_order_qty': pa.Column(int, NONNEG), 'max_order_qty': pa.Column(int, pa.Check.gt(0)), 'order_every_days': pa.Column(int, pa.Check.in_range(1, 28))},
        checks=pa.Check(lambda d: d['max_order_qty'] >= d['min_order_qty'], error='maximum order below minimum order')),
    'item_costs.csv': pa.DataFrameSchema({'item_id': pa.Column(str, ID, unique=True), 'waste_rate': pa.Column(float, pa.Check.in_range(0, 1), coerce=True)}),
}


def check_table(name, frame):
    """Problems of one table as plain sentences (an empty list when it is fine)."""
    try:
        SCHEMAS[name].validate(frame, lazy=True)
    except pa.errors.SchemaErrors as exc:
        cases = exc.failure_cases
        return [f"{name}: {column or 'table'} fails '{check}' in {len(rows)} row(s), e.g. {rows['failure_case'].iloc[0]!r}"
                for (column, check), rows in cases.groupby([cases['column'].fillna(''), 'check'])]
    return []


def validate_all(folder=None):
    folder = folder or config.SYNTHETIC_DIR
    problems, tables = [], {}
    for name in SCHEMAS:
        path = folder / name
        if not path.exists():
            if name in ('inventory_snapshot.csv', 'suppliers.csv'):
                problems.append(f'{name}: file is missing')
            continue
        tables[name] = pd.read_csv(path)
        problems += check_table(name, tables[name])
    if 'inventory_snapshot.csv' in tables and 'suppliers.csv' in tables:
        unknown = set(tables['inventory_snapshot.csv'].get('supplier_id', [])) - set(tables['suppliers.csv'].get('supplier_id', []))
        if unknown:
            problems.append(f'inventory_snapshot.csv: unknown suppliers {sorted(map(str, unknown))[:5]}')
    return problems
