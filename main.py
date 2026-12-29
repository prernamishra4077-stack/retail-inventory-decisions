"""Command-line entry point.

    python main.py check                       are data, database and model settings in place?
    python main.py init-db                     create the tables and load the inventory data
    python main.py serve [--port 8010]         start the web API (then open http://127.0.0.1:8010/)
    python main.py report FOODS_3_090 CA_3 [--cover-days 30] [--format html --out r.html --open]   instant report, no model
    python main.py stockout-backtest           trained stockout model vs the simulation, scored on real later sales
    python main.py tune --n 200 --stores CA     compare cost-of-a-missed-sale settings side by side (spend, stockouts, manager queue)
    python main.py ask "Should we reorder FOODS_3_090 in CA_3?"
    python main.py batch --n 500 --stores CA   nightly code-only batch; fills the review queue
    python main.py queue                       show the open review queue
    python main.py resolve 12 approve --reviewer prerna [--qty N --note "why"]
"""
import argparse
import json
import os
import sys

import pandas as pd


def cmd_check(args):
    from retail_inventory import config, db
    needed = [config.RAW_DIR / 'sales_train_evaluation.csv', config.RAW_DIR / 'calendar.csv',
              config.PROCESSED_DIR / 'lightgbm_ca_forecast.npz', config.PROCESSED_DIR / 'range_calibration_windows.csv',
              config.SYNTHETIC_DIR / 'inventory_snapshot.csv', config.SYNTHETIC_DIR / 'suppliers.csv']
    ok = True
    for path in needed:
        found = path.exists()
        ok &= found
        print(('ok       ' if found else 'MISSING  ') + str(path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else path))
    try:
        rows = db.query('SELECT count(*) AS n FROM information_schema.tables WHERE table_schema = %s', (config.DB_SCHEMA,)).iloc[0, 0]
        print(f'ok       database reachable, {rows} tables in schema {config.DB_SCHEMA}' + ('' if rows else '  (run: python main.py init-db)'))
        if rows:
            loaded = db.query('SELECT count(*) AS n FROM inventory.inventory_snapshot').iloc[0, 0]
            ok &= bool(loaded)
            print(('ok       ' if loaded else 'MISSING  ') + f'{loaded} inventory rows in the database' + ('' if loaded else '  (run: python main.py init-db)'))
    except Exception as exc:
        ok = False
        print(f'MISSING  database not reachable ({type(exc).__name__}): start Postgres, see README')
    azure = all([config.AZURE_OPENAI_API_KEY, config.AZURE_OPENAI_ENDPOINT, config.AZURE_OPENAI_MODEL])
    print(('ok       ' if azure else 'MISSING  ') + 'Azure OpenAI settings (needed for ask and the API /ask only)')
    return 0 if ok else 1


def cmd_init_db(args):
    from retail_inventory import db, validation
    problems = validation.validate_all()
    if problems:
        print('input data is not valid, nothing loaded:\n  ' + '\n  '.join(problems))
        return 1
    db.init_schema()
    if args.if_empty and db.query('SELECT count(*) AS n FROM inventory.inventory_snapshot').iloc[0, 0] > 0:
        print('schema ready; inventory already loaded, nothing to do')
        return 0
    suppliers, rows = db.load_inventory()
    print(f'schema ready; loaded {suppliers} suppliers and {rows} inventory rows')
    return 0


def cmd_validate(args):
    from retail_inventory import validation
    problems = validation.validate_all()
    print('\n'.join(problems) if problems else 'input data is valid')
    return 1 if problems else 0


def cmd_make_supplier_terms(args):
    from retail_inventory import supplier_terms
    print(supplier_terms.save().to_string(index=False))
    return 0


def cmd_holdout(args):
    from retail_inventory.evaluation import holdout
    try:
        holdout.run()
    except RuntimeError as exc:
        print(f'Not run: {exc}.', file=sys.stderr)
        return 1
    print('saved: data/processed/holdout.json. Run "python main.py evaluate" to add it to docs/EVALUATION.md.')
    return 0


def cmd_complete_system(args):
    from retail_inventory.evaluation import complete
    try:
        complete.run()
    except RuntimeError as exc:
        print(f'Not run: {exc}.', file=sys.stderr)
        return 1
    print('saved: data/processed/complete_system.json. Run "python main.py evaluate" to add it to docs/EVALUATION.md.')
    return 0


def cmd_sensitivity(args):
    from retail_inventory.evaluation import sensitivity
    sensitivity.run()
    print('saved: data/processed/sensitivity.json. Run "python main.py evaluate" to add it to docs/EVALUATION.md.')
    return 0


def cmd_evaluate(args):
    from retail_inventory import evaluate
    result = evaluate.evaluate(full=args.full)
    print(f"written: {evaluate.REPORT_FILE}\n{evaluate.policy_verdict(result['policies'])}")
    print(f"MLflow run: {result['mlflow_run'] or 'not logged (pip install -r requirements-mlops.txt)'}")
    return 0


def cmd_monitor(args):
    from retail_inventory import monitoring
    report = monitoring.run()
    print(json.dumps(report, indent=1))
    reasons = report['retrain_reasons']
    print('retraining recommended: ' + '; '.join(reasons) if reasons else 'within limits, no retraining needed')
    if reasons and args.retrain:
        from retail_inventory import stockout_model
        from retail_inventory.evaluation import forecasting
        forecasting.evaluate()
        stockout_model.backtest()
    return 2 if reasons and not args.retrain else 0


def cmd_reproduce(args):
    from retail_inventory import db, pipeline, versions
    if args.run_id.isdigit():
        frame = db.query('SELECT snapshot FROM inventory.review_queue WHERE id = %s', (int(args.run_id),))
        saved = None if frame.empty else frame.iloc[0, 0]
    else:
        saved = next((r.get('reproducibility') for r in pipeline.read_audit() if r.get('run_id') == args.run_id), None)
    if not saved:
        print('no saved inputs for that run or queue entry')
        return 1
    out = versions.reproduce(saved)
    print(json.dumps(out, indent=1))
    return 0 if out['same_result'] else 2


def cmd_serve(args):
    import uvicorn
    from retail_inventory import daily, db, stock
    try:
        db.init_schema()                # adds tables that are new in this version
        stock.rebuild()
        if os.getenv('AUTO_RUN', 'on') != 'off':
            daily.keep_up()             # moves the calendar with the date and places the day's orders
    except Exception as exc:            # no database: the pages that do not need it still work
        print(f'database not ready ({type(exc).__name__}): history and the stock copy are not updated yet', file=sys.stderr)
    uvicorn.run('app:app', host=args.host, port=args.port, reload=args.reload, access_log=False)      # the app writes its own request lines


def cmd_daily(args):
    from retail_inventory import daily, db
    db.init_schema()
    if args.again:
        with db.connect() as conn:
            conn.execute('UPDATE inventory.clock SET done_day = day - 1 WHERE done_day = day')
    out = daily.skip_days(args.days) if args.days else daily.catch_up()
    if not out['ok']:
        print(f"Not done: {out['error']}.", file=sys.stderr)
        return 1
    print(f"Round {out['round']}, day {out['day']}. " + (f"Ran {len(out['ran'])} day(s)." if out['ran'] else 'Already up to date.'))
    return 0


def cmd_add_user(args):
    import getpass
    from retail_inventory import auth
    password = getpass.getpass('Password (at least 8 characters, not shown): ')
    if getpass.getpass('Type it again: ') != password:
        print('Not saved: the two passwords differ.', file=sys.stderr)
        return 1
    out = auth.add_user(args.name, password, args.role)
    print(f'Saved {args.name} ({args.role}). Login is on.' if out['ok'] else f"Not saved: {out['error']}.")
    return 0 if out['ok'] else 1


def cmd_remove_user(args):
    from retail_inventory import auth
    out = auth.remove_user(args.name)
    print(f'Removed {args.name}.' if out['ok'] else f"Not removed: {out['error']}.")
    if out['ok'] and not auth.load_users():
        print('No users are left, so login is now OFF.')
    return 0 if out['ok'] else 1


def cmd_report(args):
    from retail_inventory import report
    if args.open and not args.out:
        print('--open needs --out FILE (the report is written there and opened)', file=sys.stderr)
        return 2
    given = {'review_days': args.cover_days, 'service_level': args.service_level, 'waste_multiplier': args.waste_multiplier, 'missed_sale_multiplier': args.missed_sale_multiplier,
             'max_stockout_prob': args.max_stockout_prob, 'order_budget': args.order_budget}
    text = report.build_report(args.item, args.store, {k: v for k, v in given.items() if v is not None}, fmt=args.format)
    if text.startswith('No report'):
        print(text, file=sys.stderr)
        return 1
    if not args.out:
        print(text)
        return 0
    from pathlib import Path
    path = Path(args.out).resolve()
    path.write_text(text, encoding='utf-8')
    print(f'wrote {path}')
    if args.open:
        import webbrowser
        webbrowser.open(path.as_uri())
    return 0


def cmd_stockout_backtest(args):
    import pandas as pd
    from retail_inventory import stockout_model
    metrics, calib, by_size, _ = stockout_model.backtest()
    pd.set_option('display.width', 220)
    print('\nWho predicts real stockouts best? (held-out items, four order sizes; lower brier / log_loss is better, higher auc is better)\n')
    print(metrics.round(3).to_string())
    print('\nBy order size (0 = no order, 1 = an order of one window of usual sales):\n')
    print(by_size.round(3).to_string())
    for name, table in calib.items():
        print(f'\nWhen {name} says X%, how often did a stockout really happen?\n' + table.round(3).to_string(index=False))
    return 0


def cmd_tune(args):
    from retail_inventory import tuning
    if args.open and not args.out:
        print('--open needs --out FILE (the report is written there and opened)', file=sys.stderr)
        return 2
    try:
        multipliers = tuning.check_multipliers([float(x) for x in args.multipliers.split(',') if x.strip()])
    except ValueError as exc:
        print(f'--multipliers: {exc}', file=sys.stderr)
        return 2
    given = {'review_days': args.cover_days, 'waste_multiplier': args.waste_multiplier, 'max_stockout_prob': args.max_stockout_prob, 'order_budget': args.order_budget}
    try:
        text = tuning.build_tuning_report(args.format, n=args.n, stores=args.stores, multipliers=multipliers, settings={k: v for k, v in given.items() if v is not None},
                                          seed=args.seed, held_out_only=not args.all_items)
    except ValueError as exc:
        print(f'tune: {exc}', file=sys.stderr)
        return 1
    if not args.out:
        print(text)
        return 0
    from pathlib import Path
    path = Path(args.out).resolve()
    path.write_text(text, encoding='utf-8')
    print(f'wrote {path}')
    if args.open:
        import webbrowser
        webbrowser.open(path.as_uri())
    return 0


STATUS_TEXT = {'ready': 'ready to use', 'needs_human': 'needs a person to look at it', 'failed': 'a check failed: do not use without review', 'refused': 'could not be answered'}


def cmd_make_costs(args):
    from retail_inventory import item_costs
    table = item_costs.write()
    by_dept = table.groupby('dept_id')['waste_rate'].agg(['count', 'min', 'mean', 'max']).round(3)
    print(f'wrote {item_costs.FILE} ({len(table)} items). Waste rate (share of unit cost lost on a leftover unit) by department:')
    print(by_dept.to_string())
    return 0


def cmd_ask(args):
    from retail_inventory import db, pipeline
    settings = {k: v for k, v in {'service_level': args.service_level, 'order_budget': args.order_budget, 'review_days': args.cover_days,
                                                                                                                                       'waste_multiplier': args.waste_multiplier, 'max_stockout_prob': args.max_stockout_prob,
                                                                                                                                       'missed_sale_multiplier': args.missed_sale_multiplier}.items() if v is not None}
    try:
        db.query('SELECT 1')                    # fail in one second, not after the 20-second pipeline
    except Exception as exc:
        print(f'the database is not reachable ({type(exc).__name__}): start Postgres first, see README (python main.py check)', file=sys.stderr)
        return 1
    record = pipeline.run_pipeline(args.question, settings=settings)
    try:
        db.save_run(record)
    except Exception as exc:                    # the answer is still shown; the audit file already has the record
        print(f'warning: the run could not be saved to the database ({type(exc).__name__}: {exc})', file=sys.stderr)
    decision = record['stages'].get('decision', {})
    from retail_inventory import plain
    if args.json:                                   # only JSON on stdout, so a script can parse it
        print(json.dumps({'run_id': record['run_id'], 'final_status': record['final_status'], 'reason': record['final_reason'],
                          'decision_option': decision.get('option'), 'decision_qty': decision.get('order_qty'), 'seconds': record['seconds'],
                          'explanation': plain.strip_decision_line(decision.get('answer'))}, indent=2))
        return 0
    else:
        verdict = f"order {plain.units_text(decision.get('option'), decision['order_qty'])}" if decision.get('order_qty') else 'no order' if decision.get('order_qty') == 0 else 'no recommendation'
        print(f"Verdict: {verdict}")
        print(f"Status:  {STATUS_TEXT.get(record['final_status'], record['final_status'])}" + (f" ({plain.run_reason_text(record['final_reason'])})" if record.get('final_reason') else ''))
        print(f"Run ID:  {record['run_id']}  ({record['seconds']:.0f} seconds)")
    if decision.get('answer'):
        print('\n' + plain.strip_decision_line(decision['answer']))
    if record.get('item'):
        if args.full:
            from retail_inventory import report
            print('\n' + report.build_report(record['item'], record['store'], settings))
        else:
            print(f"\nFor the full breakdown run:  python main.py report {record['item']} {record['store']}   (or add --full here)")
    return 0


def cmd_batch(args):
    from retail_inventory import batch
    chosen = batch.pick_pairs(args.n, args.stores, args.seed)
    if not chosen:
        print(f'no series match stores starting with {args.stores!r} (store ids look like CA_1, TX_2, WI_3)', file=sys.stderr)
        return 1
    print(batch.run_batch(chosen))
    return 0


def cmd_queue(args):
    from retail_inventory import batch
    queue = batch.list_queue(args.state, limit=args.limit)
    if not len(queue):
        print('queue is empty')
        return 0
    from retail_inventory import plain
    table = pd.DataFrame({'id': queue['id'], 'item': queue['item_id'], 'store': queue['store_id'],
                          'order': [plain.units_text(o, q or 0) for o, q in zip(queue['option'], queue['order_qty'])],
                          'cost': [f'${c:,.2f}' if c == c and c is not None else '' for c in queue['order_cost']],
                          'why it needs a manager': ['; '.join(plain.reason_tags(r)) for r in queue['reasons']]})
    print(table.to_string(index=False, justify='left', formatters={c: (lambda v, w=int(table[c].astype(str).str.len().max()): str(v).ljust(w)) for c in table.columns if c != 'id'}))
    return 0


def cmd_resolve(args):
    from retail_inventory import batch
    out = batch.resolve(args.id, args.decision, args.reviewer, final_qty=args.qty, note=args.note, delivery=args.delivery)
    if out['ok']:
        print(f"Entry #{out['id']} {out['state']} (final quantity: {out['final_qty']}).")
        return 0
    print(f"Not saved: {out['error']}.", file=sys.stderr)
    return 1


def build_parser():
    parser = argparse.ArgumentParser(description='Retail inventory decision service')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('check', help='check data files, database and settings').set_defaults(func=cmd_check)
    p = sub.add_parser('init-db', help='create tables, load inventory data')
    p.add_argument('--if-empty', action='store_true', help='load the inventory only when the table is empty (safe to run at every start)')
    p.set_defaults(func=cmd_init_db)
    p = sub.add_parser('serve', help='start the web API')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8010)
    p.add_argument('--reload', action='store_true')
    p.set_defaults(func=cmd_serve)
    p = sub.add_parser('daily', help='bring the demo calendar to today and place the orders (the server does this by itself)')
    p.set_defaults(func=cmd_daily, days=0, again=False)
    p = sub.add_parser('redo-today', help="work out today's orders again, after a rule was changed")
    p.set_defaults(func=cmd_daily, days=0, again=True)
    p = sub.add_parser('skip-days', help='for demonstrations: act as if this many more days had passed')
    p.add_argument('days', type=int)
    p.set_defaults(func=cmd_daily, again=False)
    p = sub.add_parser('add-user', help='add a web login, or give one a new password (turns login on)')
    p.add_argument('name')
    p.add_argument('--role', choices=['manager', 'viewer'], default='viewer')
    p.set_defaults(func=cmd_add_user)
    p = sub.add_parser('remove-user', help='delete a web login')
    p.add_argument('name')
    p.set_defaults(func=cmd_remove_user)
    sub.add_parser('validate', help='check the input data files').set_defaults(func=cmd_validate)
    sub.add_parser('make-supplier-terms', help='write data/synthetic/supplier_terms.csv (synthetic fill rate, order limits, order days)').set_defaults(func=cmd_make_supplier_terms)
    p = sub.add_parser('evaluate', help='measure every part and write docs/EVALUATION.md')
    p.add_argument('--full', action='store_true', help='run the backtests again (about 20 minutes)')
    p.set_defaults(func=cmd_evaluate)
    sub.add_parser('holdout', help='test the ordering rule on periods never used before; can be run only once').set_defaults(func=cmd_holdout)
    sub.add_parser('complete-system', help='the whole decision system (spending limit and risk override) on the holdout periods; run once').set_defaults(func=cmd_complete_system)
    sub.add_parser('sensitivity', help='the ordering rule under five changed business conditions (exploratory, about an hour)').set_defaults(func=cmd_sensitivity)
    p = sub.add_parser('monitor', help='forecast error, calibration and input drift; says when to retrain (exit code 2)')
    p.add_argument('--retrain', action='store_true', help='retrain when recommended (run this from cron)')
    p.set_defaults(func=cmd_monitor)
    p = sub.add_parser('reproduce', help='make a past recommendation again from its saved inputs')
    p.add_argument('run_id', help='a run id from the audit log, or a review queue number')
    p.set_defaults(func=cmd_reproduce)
    sub.add_parser('make-costs', help='write data/synthetic/item_costs.csv: the synthetic cost of unsold stock per item (replace it with real numbers when you have them)').set_defaults(func=cmd_make_costs)
    sub.add_parser('stockout-backtest', help='train a stockout model and compare it with the simulation on real outcomes (about 3 minutes)').set_defaults(func=cmd_stockout_backtest)
    p = sub.add_parser('tune', help='compare several values of "cost of a missed sale" on a sample of series (about 20 seconds for 200 series)')
    p.add_argument('--n', type=int, default=200, help='series in the sample')
    p.add_argument('--stores', default='', help='only stores starting with this, e.g. CA')
    p.add_argument('--multipliers', default='0,1,2,3,5,10', help='comma-separated values to compare')
    p.add_argument('--format', choices=['text', 'html', 'markdown', 'json'], default='text')
    p.add_argument('--out')
    p.add_argument('--open', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--all-items', action='store_true', help='also use items the stockout model trained on (the real columns then look slightly better than they should)')
    p.add_argument('--cover-days', type=int)
    p.add_argument('--waste-multiplier', type=float)
    p.add_argument('--max-stockout-prob', type=float)
    p.add_argument('--order-budget', type=float)
    p.set_defaults(func=cmd_tune)
    p = sub.add_parser('report', help='instant report for one item and store (no language model, no database)')
    p.add_argument('item')
    p.add_argument('store')
    p.add_argument('--format', choices=['text', 'html', 'markdown', 'json'], default='text')
    p.add_argument('--out', help='write to this file instead of printing')
    p.add_argument('--open', action='store_true', help='open the written file in the browser (needs --out)')
    p.add_argument('--cover-days', type=int)
    p.add_argument('--service-level', type=float)
    p.add_argument('--waste-multiplier', type=float)
    p.add_argument('--missed-sale-multiplier', type=float)
    p.add_argument('--max-stockout-prob', type=float)
    p.add_argument('--order-budget', type=float)
    p.set_defaults(func=cmd_report)
    p = sub.add_parser('ask', help='ask one question (about 20 seconds)')
    p.add_argument('question')
    p.add_argument('--service-level', type=float)
    p.add_argument('--order-budget', type=float)
    p.add_argument('--waste-multiplier', type=float)
    p.add_argument('--missed-sale-multiplier', type=float, help='cost of one missed sale as a multiple of its margin (1 = only the lost margin)')
    p.add_argument('--max-stockout-prob', type=float)
    p.add_argument('--cover-days', type=int, help='days the order should last after it arrives (7 = weekly, 30 = monthly)')
    p.add_argument('--full', action='store_true', help='also print the full report')
    p.add_argument('--json', action='store_true', help='print the run summary as JSON (for scripts)')
    p.set_defaults(func=cmd_ask)
    p = sub.add_parser('batch', help='nightly code-only batch')
    p.add_argument('--n', type=int, default=500)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--stores', default='CA', help='store prefix: CA, TX or WI')
    p.set_defaults(func=cmd_batch)
    p = sub.add_parser('queue', help='show the review queue')
    p.add_argument('--state', default='open', choices=['open', 'approved', 'rejected', 'changed'])
    p.add_argument('--limit', type=int, default=20)
    p.set_defaults(func=cmd_queue)
    p = sub.add_parser('resolve', help='approve, reject or change a queue entry')
    p.add_argument('id', type=int)
    p.add_argument('decision', choices=['approve', 'reject', 'change'])
    p.add_argument('--reviewer', required=True)
    p.add_argument('--qty', type=int)
    p.add_argument('--note', default='')
    p.add_argument('--delivery', choices=['standard', 'fast'], help='which of the two offered delivery plans you pick')
    p.set_defaults(func=cmd_resolve)
    return parser


MEASUREMENTS = {'cmd_evaluate', 'cmd_holdout', 'cmd_complete_system', 'cmd_sensitivity', 'cmd_monitor', 'cmd_stockout_backtest', 'cmd_tune'}


def main(argv=None):
    from retail_inventory import logs
    logs.setup()
    args = build_parser().parse_args(argv)
    if args.func.__name__ in MEASUREMENTS:              # measurements always use the starting day, whatever the demo calendar shows
        from retail_inventory import config
        config.STOCK_FILE = config.PROCESSED_DIR / 'no-stock-copy'
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
