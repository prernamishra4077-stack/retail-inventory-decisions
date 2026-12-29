"""Postgres storage. Everything lives in its own schema `inventory`; other schemas in the database are never touched."""
import json
import pandas as pd
import psycopg

from . import config

SCHEMA = 'inventory'

SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS inventory;

CREATE TABLE IF NOT EXISTS inventory.suppliers (
    supplier_id          text PRIMARY KEY,
    dept_id              text NOT NULL,
    mean_lead_time_days  real NOT NULL,
    lead_time_std_days   real NOT NULL,
    on_time_rate         real NOT NULL CHECK (on_time_rate BETWEEN 0 AND 1)
);

CREATE TABLE IF NOT EXISTS inventory.inventory_snapshot (
    item_id text NOT NULL, store_id text NOT NULL, dept_id text, cat_id text,
    supplier_id text REFERENCES inventory.suppliers(supplier_id),
    on_hand integer NOT NULL CHECK (on_hand >= 0),
    on_order_units integer NOT NULL, on_order_arrives_in_days integer NOT NULL,
    unit_cost real NOT NULL, sell_price real NOT NULL, pack_size integer NOT NULL CHECK (pack_size > 0),
    shelf_life_days integer, as_of_day integer NOT NULL,
    PRIMARY KEY (item_id, store_id)
);

CREATE TABLE IF NOT EXISTS inventory.runs (
    run_id text PRIMARY KEY,
    time_utc timestamptz NOT NULL,
    question text NOT NULL,
    item_id text, store_id text,
    settings jsonb NOT NULL,
    final_status text NOT NULL CHECK (final_status IN ('ready','needs_human','failed','refused')),
    final_reason text,
    analyst_status text, analyst_qty integer,
    decision_option text, decision_qty integer, decision_tool_status text,
    tokens integer, seconds real,
    errors jsonb,
    record jsonb NOT NULL               -- the full audit record, as written to the file
);

CREATE TABLE IF NOT EXISTS inventory.tool_calls (
    id bigserial PRIMARY KEY,
    run_id text NOT NULL REFERENCES inventory.runs(run_id) ON DELETE CASCADE,
    stage text NOT NULL, step_no integer NOT NULL, tool text NOT NULL,
    arguments jsonb, ok boolean, flags jsonb, warnings jsonb
);

CREATE TABLE IF NOT EXISTS inventory.checks (
    id bigserial PRIMARY KEY,
    run_id text NOT NULL REFERENCES inventory.runs(run_id) ON DELETE CASCADE,
    name text NOT NULL, passed boolean NOT NULL, detail text
);

CREATE TABLE IF NOT EXISTS inventory.eval_cases (
    eval_name text NOT NULL,
    run_id text NOT NULL REFERENCES inventory.runs(run_id) ON DELETE CASCADE,
    item_id text, store_id text,
    key_status text, key_option text, key_qty integer, key_analyst_qty integer,
    PRIMARY KEY (eval_name, run_id)
);

CREATE TABLE IF NOT EXISTS inventory.batches (
    batch_id text PRIMARY KEY, started_utc timestamptz NOT NULL, finished_utc timestamptz,
    n_series integer NOT NULL, n_needs_approval integer, n_errors integer, seconds real, settings jsonb
);

CREATE TABLE IF NOT EXISTS inventory.batch_items (
    batch_id text NOT NULL REFERENCES inventory.batches(batch_id) ON DELETE CASCADE,
    item_id text NOT NULL, store_id text NOT NULL,
    status text NOT NULL CHECK (status IN ('order','no_order','needs_approval','error')),
    option text, order_qty integer, order_cost real, stockout_prob real, expected_cost real, reasons jsonb,
    PRIMARY KEY (batch_id, item_id, store_id)
);

CREATE TABLE IF NOT EXISTS inventory.review_queue (
    id bigserial PRIMARY KEY,
    batch_id text NOT NULL REFERENCES inventory.batches(batch_id) ON DELETE CASCADE,
    item_id text NOT NULL, store_id text NOT NULL,
    option text, order_qty integer, order_cost real, reasons jsonb,
    state text NOT NULL DEFAULT 'open' CHECK (state IN ('open','approved','rejected','changed')),
    created_utc timestamptz NOT NULL DEFAULT now(), resolved_utc timestamptz,
    reviewer text, final_qty integer, note text,
    UNIQUE (batch_id, item_id, store_id)
);
ALTER TABLE inventory.review_queue ADD COLUMN IF NOT EXISTS snapshot jsonb;      -- inputs, versions and settings behind the recommendation

ALTER TABLE inventory.review_queue ADD COLUMN IF NOT EXISTS delivery_choices jsonb;   -- the standard and the fast plan offered to the reviewer
ALTER TABLE inventory.review_queue ADD COLUMN IF NOT EXISTS delivery text;             -- the one the reviewer picked

CREATE TABLE IF NOT EXISTS inventory.idempotency (
    endpoint text NOT NULL, key text NOT NULL, request_hash text NOT NULL, response jsonb,
    created_utc timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (endpoint, key)
);
CREATE INDEX IF NOT EXISTS review_queue_state_idx ON inventory.review_queue (state);

CREATE TABLE IF NOT EXISTS inventory.activity (
    id bigserial PRIMARY KEY, at timestamptz NOT NULL DEFAULT now(), who text, action text NOT NULL,
    item_id text, store_id text, qty integer, delivery text, note text);

CREATE TABLE IF NOT EXISTS inventory.orders (
    id bigserial PRIMARY KEY, placed_at timestamptz NOT NULL DEFAULT now(), placed_day integer NOT NULL, who text NOT NULL,
    item_id text NOT NULL, store_id text NOT NULL, qty integer NOT NULL, delivery text, arrive_days real, cost real);

CREATE TABLE IF NOT EXISTS inventory.clock (id boolean PRIMARY KEY DEFAULT true CHECK (id), day integer NOT NULL);

ALTER TABLE inventory.review_queue ADD COLUMN IF NOT EXISTS placed_day integer;
ALTER TABLE inventory.review_queue ADD COLUMN IF NOT EXISTS round_no integer;
ALTER TABLE inventory.orders ADD COLUMN IF NOT EXISTS round_no integer;
ALTER TABLE inventory.clock ADD COLUMN IF NOT EXISTS round_no integer NOT NULL DEFAULT 0;
ALTER TABLE inventory.clock ADD COLUMN IF NOT EXISTS done_day integer NOT NULL DEFAULT 0;
ALTER TABLE inventory.clock ADD COLUMN IF NOT EXISTS start_date date;
ALTER TABLE inventory.clock ADD COLUMN IF NOT EXISTS skipped integer NOT NULL DEFAULT 0;
ALTER TABLE inventory.review_queue DROP CONSTRAINT IF EXISTS review_queue_state_check;
ALTER TABLE inventory.review_queue ADD CONSTRAINT review_queue_state_check CHECK (state IN ('open','approved','rejected','changed','expired'));

CREATE INDEX IF NOT EXISTS runs_status_idx ON inventory.runs (final_status);
CREATE INDEX IF NOT EXISTS tool_calls_run_idx ON inventory.tool_calls (run_id);
"""


def connect(**options):
    return psycopg.connect(config.PG_DSN, **options)


def init_schema():
    with connect() as conn:
        conn.execute(SCHEMA_SQL)


def drop_schema():
    """Deletes ONLY the inventory schema (our own tables)."""
    with connect() as conn:
        conn.execute('DROP SCHEMA IF EXISTS inventory CASCADE')


def query(sql, params=None):
    """Run a SELECT and return a DataFrame."""
    with connect() as conn:
        cur = conn.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def load_inventory():
    """Copy the two synthetic CSV files into Postgres (replaces what is there)."""
    suppliers = pd.read_csv(config.SYNTHETIC_DIR / 'suppliers.csv')
    inventory = pd.read_csv(config.SYNTHETIC_DIR / 'inventory_snapshot.csv')
    with connect() as conn:
        conn.execute('TRUNCATE inventory.inventory_snapshot, inventory.suppliers CASCADE')
        with conn.cursor() as cur:
            cur.executemany('INSERT INTO inventory.suppliers VALUES (%s,%s,%s,%s,%s)', suppliers.itertuples(index=False, name=None))
            with cur.copy('COPY inventory.inventory_snapshot FROM STDIN') as copy:
                for row in inventory.itertuples(index=False, name=None):
                    copy.write_row(row)
    return len(suppliers), len(inventory)


def save_run(record, eval_name=None, key=None):
    """One audit record -> rows in runs, tool_calls, checks (and eval_cases). Saving twice is harmless."""
    st = record.get('stages', {})
    analyst, decision = st.get('analyst', {}), st.get('decision', {})
    with connect() as conn:
        old_cases = conn.execute('SELECT * FROM inventory.eval_cases WHERE run_id = %s', (record['run_id'],)).fetchall()
        conn.execute('DELETE FROM inventory.runs WHERE run_id = %s', (record['run_id'],))
        conn.execute(
            'INSERT INTO inventory.runs VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)',
            (record['run_id'], record['time_utc'], record['question'], record.get('item'), record.get('store'),
             json.dumps(record.get('settings_given', {})), record['final_status'], record.get('final_reason'),
             analyst.get('status'), analyst.get('order_qty'), decision.get('option'), decision.get('order_qty'),
             decision.get('tool_status'), record.get('tokens'), record.get('seconds'),
             json.dumps(record.get('errors', [])), json.dumps(record, default=str)))
        for stage in ('analyst', 'decision'):
            for n, step in enumerate(st.get(stage, {}).get('steps', []), start=1):
                conn.execute('INSERT INTO inventory.tool_calls (run_id, stage, step_no, tool, arguments, ok, flags, warnings) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)',
                             (record['run_id'], stage, n, step['tool'], json.dumps(step['arguments']), step['ok'],
                              json.dumps(step['flags']), json.dumps(step['warnings'])))
        for c in decision.get('checks', []):
            conn.execute('INSERT INTO inventory.checks (run_id, name, passed, detail) VALUES (%s,%s,%s,%s)',
                         (record['run_id'], c['name'], c['passed'], c['detail']))
        if not (eval_name and key):                  # saving again must not lose the answer key
            for old in old_cases:
                conn.execute('INSERT INTO inventory.eval_cases VALUES (%s,%s,%s,%s,%s,%s,%s,%s)', old)
        if eval_name and key:
            conn.execute('INSERT INTO inventory.eval_cases VALUES (%s,%s,%s,%s,%s,%s,%s,%s)',
                         (eval_name, record['run_id'], record.get('item'), record.get('store'), key['key_status'],
                          key['key_option'], key['key_qty'], key['key_analyst_qty']))
