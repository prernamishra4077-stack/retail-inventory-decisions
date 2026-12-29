"""The evaluation framework: one command that measures every part and writes docs/EVALUATION.md, data/processed/evaluation.json and an MLflow run.

    python main.py evaluate          forecasts, stockout model (later period) and policy backtest are read from their saved results if present
    python main.py evaluate --full   run all of them again (about 20 minutes)"""
import json
import os
import platform
import time
from datetime import datetime, timezone

import numpy as np

from .evaluation.policies import OURS
from . import config, pipeline, stockout_model as sm, tracking, versions
from .tools import forecast as demand
from .tools.decision import decide_order

HISTORY_NOTE = ('How this rule was found, so the numbers can be judged: the first optimizer lost to a simple safety-stock rule in this backtest (cost $34,070, 85.4% of demand sold). '
                'The new rule was designed on an earlier period and different products (day 1521). Its first version ignored sales lost before a delivery lands; that was '
                'found and fixed after one look at this test period, so the period has been seen twice. A later bug fix (the shelf life of new units now starts at delivery, not at ordering) was made after that and this table was re-run, a third look. '
                'Treat the margin as optimistic.')
MONOTONE_COST = 'Adding the stock, sales and supplier constraints cost a little accuracy (Brier 0.154 to 0.158, PR-AUC 0.840 to 0.828 on unseen products); it still beats the simulation on Brier.'
RESULT_FILE = config.PROCESSED_DIR / 'evaluation.json'
REPORT_FILE = config.ROOT / 'docs' / 'EVALUATION.md'


def _saved(name, build, full):
    path = config.PROCESSED_DIR / name
    if path.exists() and not full:
        return json.loads(path.read_text())
    result = build()
    path.write_text(json.dumps(result, indent=1))
    return result


def system_timing(n=100):
    """Speed and failure rate of the code-only decision on a sample."""
    from . import batch
    pairs = batch.pick_pairs(n, '', 5)
    demand.clear_caches()
    seconds, failures = [], 0
    for item, store in pairs:
        started = time.time()
        failures += not decide_order(item, store).get('ok')
        seconds.append(time.time() - started)
    return {'decisions': len(pairs), 'failure_rate': failures / len(pairs), 'median_seconds': float(np.median(seconds)), 'p95_seconds': float(np.quantile(seconds, 0.95)),
            'per_minute': float(60 / np.mean(seconds)), 'cpu_count': os.cpu_count(), 'platform': platform.platform()}


def agent_summary():
    """From the audit log: how the language-model runs went (facts, rules, latency, tokens)."""
    records = [r for r in pipeline.read_audit() if r.get('final_status') != 'refused']
    if not records:
        return None
    checks = [c for r in records for c in r.get('stages', {}).get('decision', {}).get('checks', [])]
    grounded = [c['passed'] for c in checks if c['name'] == 'numbers_are_grounded']
    structured = [c for r in records for c in r.get('stages', {}).get('structured', {}).get('checks', [])]
    seconds = [r['seconds'] for r in records if r.get('seconds')]
    tokens = [r['tokens'] for r in records if r.get('tokens')]
    return {'runs_in_audit_log': len(records), 'failed_runs': sum(r.get('final_status') == 'failed' for r in records),
            'rule_checks_passed': float(np.mean([c['passed'] for c in checks])) if checks else None, 'grounded_answers': float(np.mean(grounded)) if grounded else None,
            'structured_checks_passed': float(np.mean([c['passed'] for c in structured])) if structured else None,
            'rule_checks_counted': len(checks), 'grounded_answers_counted': len(grounded), 'structured_checks_counted': len(structured),
            'median_seconds': float(np.median(seconds)) if seconds else None, 'median_tokens': float(np.median(tokens)) if tokens else None}


def evaluate(full=False, progress=print):
    from .evaluation import complete, forecasting, holdout, policies, sensitivity, stockout
    if full or not (config.PROCESSED_DIR / demand.WEIGHTS_FILE).exists():
        progress('forecast evaluation (rolling origin) ...')
        forecasting.evaluate(progress=progress)
    forecast = demand.saved_weights()
    progress('stockout model: later period ...')
    later = _saved('stockout_time_validation.json', lambda: stockout.evaluate(progress), full)
    progress('ordering policies ...')
    backtest = _saved('policy_backtest.json', lambda: policies.evaluate(progress=progress), full)
    progress('system timing ...')
    model = sm.load_model() or {}
    result = {'time_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'versions': versions.model_versions(),
              'forecast': {k: forecast[k] for k in ('series', 'origins_scored', 'methods', 'use_weights', 'weights', 'coverage', 'interval_by_class', 'by_class', 'per_origin')},
              'stockout_unseen_items': {**model.get('backtest', {}), 'calibration_compared': model.get('calibration_compared'), 'curve': model.get('curve'),
                                        'precision_recall': model.get('precision_recall')},
              'stockout_later_period': later, 'policies': backtest, 'holdout': holdout.saved(), 'complete_system': complete.saved(), 'sensitivity': sensitivity.saved(), 'agents': agent_summary(), 'system': system_timing()}
    RESULT_FILE.write_text(json.dumps(result, indent=1))
    REPORT_FILE.parent.mkdir(exist_ok=True)                 # docs/ is not in git, so a fresh copy has none
    REPORT_FILE.write_text(markdown(result))
    flat = {'forecast_wape': forecast['methods']['weighted_by_class' if forecast['use_weights'] else 'equal_average']['wape_28d'],
            'forecast_p10_p90_coverage': forecast['coverage']['inside_p10_p90'], 'stockout_brier': model.get('backtest', {}).get('brier_model'),
            'optimizer_total_cost': backtest['policies']['optimizer (as used)']['total_cost'], 'optimizer_fill_rate': backtest['policies']['optimizer (as used)']['fill_rate'],
            'decision_p95_seconds': result['system']['p95_seconds']}
    result['mlflow_run'] = tracking.log_run('evaluation', flat, {'full': full})
    return result


def _table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
    return '\n'.join(out + ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in rows])


def markdown(r):
    f, s, later, p = r['forecast'], r['stockout_unseen_items'], r['stockout_later_period'], r['policies']
    lines = ['# Evaluation results', '', f"Written by `python main.py evaluate` on {r['time_utc'][:10]}. Sales are real recorded sales (M5), which are not necessarily true demand: "
             'when a shelf was empty the sale could not happen, and M5 does not say when. Stock, suppliers and costs are made up, so stockout and cost results hold only under those assumptions.', '',
             '## Forecasting', '', f"{f['series']} series, forecast from days {', '.join(map(str, f['origins_scored']))}, 28 days each. All {f['series']} series are scored at every date; the first two dates only teach the weights and ranges, "
             f"so {len(f['origins_scored'])} are scored. "
             'Weights are learned from earlier dates only.', '',
             _table(['Method', 'RMSSE', '28-day WAPE', 'Bias'], [[n.replace('_', ' '), f"{m['rmsse']:.3f}", f"{m['wape_28d']:.3f}", f"{m['bias']:+.1%}"] for n, m in f['methods'].items()]), '',
             f"Learned weights {'are used' if f['use_weights'] else 'are NOT used (no gain)'}. Weekly P10 to P90 range held {f['coverage']['inside_p10_p90']:.0%} of real weeks (target 80%).", '',
             _table(['Demand type', 'RMSSE', '28-day WAPE', 'Bias'], [[c, f"{m['rmsse']:.3f}", f"{m['wape_28d']:.3f}", f"{m['bias']:+.1%}"] for c, m in f['by_class'].items()]), '',
             *interval_lines(f),
             '## Stockout model', '', '**What a stockout means here:** at least one sale is lost between today and the end of the plan (the supplier\'s delivery wait plus the days between orders, never more than 28 days). '
             'The label is what really happened in later M5 sales against made-up stock.', '', 'Two different questions, checked separately: does the model work for **products** it never saw, and does it still work in a **later period**?', '',
             '### Validation 1: unseen products, same time period', '', f"Unseen products (same period): Brier {s.get('brier_model', 0):.3f} (simulation {s.get('brier_simulation', 0):.3f}), "
             f"PR-AUC {s.get('pr_auc_model', 0):.3f} (simulation {s.get('pr_auc_simulation', 0):.3f}), AUC {s.get('auc_model', 0):.3f}. Calibration used: {s.get('calibration_used')}.", '',
             _table(['Calibration', 'Brier', 'Log loss', 'PR-AUC'], [[n, f"{m['brier']:.4f}", f"{m['log_loss']:.4f}", f"{m['pr_auc']:.3f}"] for n, m in (s.get('calibration_compared') or {}).items()]), '',
             '**Calibration curve**', '', _table(['Model says', 'Cases', 'Average said', 'Really ran out'], [[c['predicted_range'], c['series'], f"{c['mean_predicted']:.0%}", f"{c['actually_stocked_out']:.0%}"] for c in s.get('curve') or []]), '',
             calibration_note(s.get('curve')), '',
             '**Precision and recall**', '', _table(['Warn above', 'Warnings right', 'Stockouts caught'], [[f"{c['threshold']:.0%}", f"{c['precision']:.0%}", f"{c['recall']:.0%}"] for c in s.get('precision_recall') or []]), '',
             '**Monotone behaviour:** a bigger order, fast delivery, more stock, lower sales, a faster and a more reliable supplier are set never to raise the risk '
             '(and the opposite never to lower it). `tests/test_stockout_monotone.py` checks every constrained input and the end-to-end effect of more stock or lower sales '
             f"(a few items still move by up to about 5 points, because trend and the share of stock on order are not constrained). {MONOTONE_COST}", '',
             '### Validation 2: future period', '', f"The model is learned from days {later['train_days']} only and scored on day {later['test_day']}, which comes after. The first row "
             'tests time alone; the second tests new products and new time together.', '',
             _table(['Scored on', 'Cases', 'Brier', 'PR-AUC', 'AUC', 'Model said', 'Really ran out'],
                    [[n.replace('later_period_', '').replace('_', ' ') + ' in the later period', m['rows'], f"{m['brier']:.3f}", f"{m['pr_auc']:.3f}", f"{m['auc']:.3f}",
                      f"{m['mean_predicted']:.0%}", f"{m['actual_rate']:.0%}"] for n, m in later.items() if isinstance(m, dict)]), '',
             '## Ordering policies (full-system backtest)', '', '### Exploratory: the first test period', '',
             '**Treat this comparison as exploratory.** The period was looked at three times while the rule was being fixed, so it is not an independent test.', '',
             f"{p['series']} series, {p['days']} days from day {p['first_day']}, an order every {p['review_days']} days, same suppliers and delivery luck for all.", '',
             '**Cost at the same share of demand sold** (read off between each policy\'s stock levels; a dash means it does not reach that share):', '',
             _table(['Demand sold', *next(iter(p['at_same_fill'].values()))], [[f'{float(f):.1%}', *('-' if c is None else f'${c:,}' for c in costs.values())] for f, costs in p['at_same_fill'].items()]), '',
             '**Each policy at its normal setting** (they sell different shares, so do not compare these costs alone). Total cost = lost profit on missed sales + storage + expired and excess stock '
             '+ the fast-delivery fee. The price paid to the supplier is not a cost here, because it comes back when the units sell.', '',
             _table(['Policy', 'Total cost', 'Lost sales', 'Storage', 'Expired and excess', 'Fast delivery', 'Fill rate', 'Days with a stockout', 'Average stock value'],
                    [[n, f"${m['total_cost']:,}", f"${m['lost_sales_cost']:,}", f"${m['holding_cost']:,}", f"${m['expired_and_excess_cost']:,}", f"${m['fast_delivery_cost']:,}", f"{m['fill_rate']:.1%}",
                      f"{m['stockout_day_rate']:.1%}", f"${m['average_stock_value']:,}"] for n, m in p['policies'].items()]), '',
             '**Cost, stockouts and unsold stock at the same share of demand sold**', '', matched_table(p), '',
             'Exploratory: ' + policy_verdict(p), '', *(['Complete system, exploratory: ' + policy_verdict(p, 'complete system'), ''] if 'complete system' in p['at_same_fill'].get(next(iter(p['at_same_fill'])), {}) else []),
             HISTORY_NOTE, '', *holdout_lines(r.get('holdout')), *complete_lines(r.get('complete_system')), *sensitivity_lines(r.get('sensitivity'))]
    a, t = r['agents'], r['system']
    lines += ['## AI agents (from the audit log)', '']
    lines += [_table(['Measure', 'Value'], [[k.replace('_', ' '), 'none yet' if v is None else (f'{v:.0%}' if k.endswith(('passed', 'answers')) else round(v, 1))] for k, v in a.items()])] if a else ['No runs in the audit log yet.']
    lines += ['', '*Counts are the denominators: a percentage is the share of that many checks (or runs) in the audit log. They describe this small sample, not a production rate.*', '',
              '## System', '', f"Code-only decision on {t['decisions']} series (the decision engine alone: no AI call, no database), on {t.get('cpu_count', '?')} CPU cores, {t.get('platform', 'unknown platform')}: "
              f"median {t['median_seconds']:.2f} s, 95th percentile {t['p95_seconds']:.2f} s, about {t['per_minute']:.0f} a minute in one process, failure rate {t['failure_rate']:.1%}. "
              'Data and models are loaded during the first decision, so that one is slower than the median. The sample is small: no failures in it is not evidence of production reliability.', '']
    return '\n'.join(lines)


def calibration_note(curve):
    """Said plainly: how close the stated chances were to what happened, and where they were furthest apart."""
    if not curve:
        return ''
    worst = max(curve, key=lambda c: abs(c['mean_predicted'] - c['actually_stocked_out']))
    return (f"The model is close to calibrated but not perfect. The largest gap is in the {worst['predicted_range']} group: it said {worst['mean_predicted']:.0%} "
            f"and {worst['actually_stocked_out']:.0%} really ran out. A calibration method is used only if it lowers the Brier score by more than 0.0005; none did.")


def interval_lines(forecast):
    """How wide the P10 to P90 range is, and how often the real week fell inside it, for each type of demand."""
    table = forecast.get('interval_by_class')
    if not table:
        return []
    return ['**The P10 to P90 range by demand type** (target: 80% of real weeks inside; the range is learned from earlier dates only). A narrow range with low coverage is overconfident; '
            'a wide one says little.', '',
            _table(['Demand type', 'Product-weeks', 'Real weeks inside', 'Average width (units)', 'Average weekly sales', 'Width / sales'],
                   [[c, f"{m['weeks']:,}", f"{m['coverage']:.0%}", f"{m['mean_width_units']:.1f}", f"{m['mean_weekly_sales']:.1f}", f"{m['width_over_sales']:.2f}"] for c, m in table.items()]), '']


def matched_table(backtest):
    """Every policy at the same share of demand sold: cost, days with a stockout and unsold stock."""
    rows = []
    for fill, at in backtest['matched'].items():
        for name, m in at.items():
            if m['total_cost'] is None:
                rows.append([f'{float(fill):.1%}', name, 'does not reach', '-', '-', '-', '-'])
            else:
                rows.append([f'{float(fill):.1%}', name, f"${m['total_cost']:,}", f"{m['stockout_day_rate']:.1%}", f"{m['unsold_units']:,}", f"${m['expired_and_excess_cost']:,}",
                             f"${m['average_stock_value']:,}"])
    return _table(['Demand sold', 'Policy', 'Total cost', 'Days with a stockout', 'Unsold units', 'Cost of unsold', 'Average stock value'], rows)


def holdout_lines(result):
    """The run-once test on periods never used before (retail_inventory/evaluation/holdout.py)."""
    if not result:
        return ['### Holdout', '', 'Not run yet (`python main.py holdout`).', '']
    out = ['### Holdout: periods never used before', '',
           f"Run once on {result['started_utc'][:10]}, with periods, products and measures fixed beforehand and the code frozen (fingerprint of ordering.py: `{result['code']['ordering.py']}`). "
           'The rule was designed on days 1521 to 1661: the holdout from day 1661 is the period right after it; the holdout from day 1381 is before it, so it shows generalisation to other products and weeks, '
           'not a forecast of the future. No later untouched period exists (the data ends at day 1941 and days 1801 to 1941 are the first test). Costs, stock and suppliers are still made up, and the step that turns "order nothing" into '
           'a safe order above the risk limit is not part of this backtest.', '']
    for day, p in result['periods'].items():
        out += [f"**{p['series']} products, {p['days']} days from day {day}.** " + policy_verdict(p), '']
        if p['saving_interval']:
            out += [_table(['Demand sold', 'Saving against the best simple policy', '95% interval (products drawn again)', 'Draws with any saving'],
                           [[f'{float(f):.1%}', _saving(p, f), f'{low:.1%} to {high:.1%}', f'{share:.0%}'] for f, (low, high, share) in p['saving_interval'].items()]), '']
        out += [matched_table(p), '']
    return out


def sensitivity_lines(result):
    """The ordering rule under changed business conditions: does it keep its edge when the world is not the one it was designed for?"""
    if not result:
        return ['### Sensitivity to business conditions', '', 'Not run yet (`python main.py sensitivity`).', '']
    out = ['### Sensitivity to business conditions (exploratory)', '',
           f"The same {next(iter(result['scenarios'].values()))['period']['series']} products (never used for design, the first test or the holdout), {result['start']} onward, run in a normal world and five changed worlds. "
           'Every policy is told the truth about the new world where it can use it (the optimizer and newsvendor get the new costs and supplier spread). For "jumpier sales" only the future changes, so the forecast is surprised. '
           'The cheapest simple policy is chosen separately at each demand-sold level.', '']
    out += [_table(['World', 'What changes'], [[name, sc['note']] for name, sc in result['scenarios'].items()]), '']
    rows = []
    for name, sc in result['scenarios'].items():
        p = sc['period']
        for fill in p['at_same_fill']:
            interval = p['saving_interval_complete'].get(fill)
            rows.append([name, f'{float(fill):.1%}', _saving(p, fill), _saving(p, fill, 'complete system'),
                         f'{interval[0]:.1%} to {interval[1]:.1%}' if interval else '-', f'{interval[2]:.0%}' if interval else '-'])
    out += [_table(['World', 'Demand sold', 'Core saving', 'Complete system saving', '95% interval (complete)', 'Draws with any saving (complete)'], rows), '',
            'Saving = how much cheaper than the cheapest simple policy at the same share of demand sold. A negative number means the rule is more expensive. '
            'The three shares are chosen per world, from the least our policies sell up to the most the simple policies reach.', '']
    return out


def complete_lines(result):
    """The whole decision system (spending limit and the risk override) on the holdout periods, next to the core optimizer."""
    if not result:
        return ['### Complete system', '', 'Not run yet (`python main.py complete-system`).', '']
    reproduced = ', '.join('day ' + d + (' yes' if ok else ' NO') for d, ok in result['core_reproduced'].items())
    out = ['### Complete system compared with the core optimizer (holdout periods)', '',
           'The core optimizer is the money rule alone. The complete system adds what the decision engine adds: the $1,500 spending limit on an order, and an order instead of "order nothing" '
           'when doing nothing breaks the 50% risk limit. Here the risk is the simulation\'s, because the trained stockout model was trained on these days. The trained model only flags orders '
           'for approval in the real system, so it is not part of either backtest. Run once, plan fixed beforehand. '
           f"The core optimizer reproduced the saved holdout numbers exactly: {reproduced}.", '']
    for day, p in result['periods'].items():
        rows = []
        for fill in p['at_same_fill']:
            for name in ('safety stock', 'moving average', 'newsvendor', 'optimizer', 'complete system'):
                m = p['matched'][fill].get(name)
                if m and m['total_cost'] is not None:
                    rows.append([f'{float(fill):.1%}', name, f"${m['total_cost']:,}", f"{m['stockout_day_rate']:.1%}", f"{m['unsold_units']:,}", f"${m['average_stock_value']:,}"])
        out += [f"**Days {day} to {int(day) + p['days']}.** Core: " + policy_verdict(p) + ' Complete: ' + policy_verdict(p, 'complete system'), '']
        if p.get('saving_interval_complete'):
            out += [_table(['Demand sold', 'Core saving', 'Complete system saving', '95% interval (complete)', 'Draws with any saving (complete)'],
                           [[f'{float(f):.1%}', _saving(p, f), _saving(p, f, 'complete system'), f'{low:.1%} to {high:.1%}', f'{share:.0%}'] for f, (low, high, share) in p['saving_interval_complete'].items()]), '',
                    'The products are drawn again with replacement 2,000 times (the unit is the product-store series); the interval is the middle 95% of the savings.', '']
        out += [_table(['Demand sold', 'Policy', 'Total cost', 'Days with a stockout', 'Unsold units', 'Average stock value'], rows), '']
    return out


def _saving(backtest, fill, subject='optimizer'):
    costs = backtest['at_same_fill'][fill]
    simple = [c for name, c in costs.items() if name not in OURS and c is not None]
    return f"{1 - costs[subject] / min(simple):.0%}" if costs.get(subject) is not None and simple else '-'


def policy_verdict(backtest, subject='optimizer'):
    """Said plainly, at the same share of demand sold, also when the answer is not the one we wanted."""
    savings, lost = [], []
    for fill, costs in backtest['at_same_fill'].items():
        simple = [c for name, c in costs.items() if name not in OURS and c is not None]
        if costs.get(subject) is None or not simple:
            continue
        saving = 1 - costs[subject] / min(simple)
        savings.append((float(fill), saving))
        if saving <= 0:
            lost.append(f'{float(fill):.0%}')
    if not savings:
        return 'The policies do not reach a common share of demand sold, so they cannot be compared.'
    if lost:
        return (f"**The optimizer does not beat the simple policies** at {', '.join(lost)} of demand sold. Its saving at each share: "
                + ', '.join(f'{saving:.0%} at {fill:.0%}' for fill, saving in savings) + '.')
    return ('**At the same share of demand sold the ' + ('complete system' if subject == 'complete system' else 'optimizer') + ' is cheaper than the best simple policy:** '
            + ', '.join(f'{saving:.0%} at {fill:.0%}' for fill, saving in savings) + '.')
