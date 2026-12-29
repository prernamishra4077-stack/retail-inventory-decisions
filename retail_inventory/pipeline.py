"""End to end pipeline: question -> analyst -> verifier -> decision agent -> audit record."""
import logging
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import config, guard, versions
from .agents import base as agent, verifier, decision_agent, structured
from .tools import forecast as demand
from .tools.decision import decide_order

log = logging.getLogger(__name__)

AUDIT_FILE = config.AUDIT_FILE
ITEM_PATTERN = re.compile(r'\b(FOODS|HOBBIES|HOUSEHOLD)_\d_\d{3}\b')
STORE_PATTERN = re.compile(r'\b(CA|TX|WI)_\d\b')


def parse_question(question):
    """Find the item id and store id in the text. Returns (item, store); either may be None."""
    item = ITEM_PATTERN.search(question or '')
    store = STORE_PATTERN.search(question or '')
    return (item.group(0) if item else None, store.group(0) if store else None)


def _compact_steps(steps):
    out = []
    for s in steps:
        out.append({'tool': s['tool'], 'arguments': s['arguments'], 'ok': s['ok'],
                    'flags': s['flags'], 'warnings': s['warnings'],
                    'result': agent.compact_for_model(s['result'])})
    return out


def write_audit(record, path=AUDIT_FILE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        f.write(json.dumps(record, default=str) + '\n')


def read_audit(path=AUDIT_FILE):
    path = Path(path)
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run_pipeline(question, settings=None, audit_path=AUDIT_FILE, use_llm_reviewer=True, use_structured=True):
    """Runs all stages and ALWAYS writes one audit record, also when something fails."""
    started = time.time()
    record = {'run_id': uuid.uuid4().hex[:12], 'time_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'question': question, 'settings_given': settings or {}, 'stages': {}, 'errors': []}
    item, store = parse_question(question)
    record['item'], record['store'] = item, store
    record['injection_flags'] = guard.suspicious(question)
    if not item or not store:
        record['final_status'] = 'refused'
        record['final_reason'] = 'could not find an item id and a store id in the question'
        record['seconds'] = round(time.time() - started, 1)
        write_audit(record, audit_path)
        return record
    tokens = 0
    # stage 1: analyst + verifier
    try:
        t0 = time.time()
        q1 = f'Should we reorder {item} in {store}? Recommend an order quantity.'
        out = verifier.answer_with_verification(q1, settings=settings, use_llm=use_llm_reviewer)
        tokens += out['run']['tokens'] if out['run'] else 0
        record['stages']['analyst'] = {'status': out['status'], 'answer': out['answer'], 'history': out['history'],
                                       'order_qty': agent.parse_decision(out['answer']),
                                       'steps': _compact_steps(out['run']['steps']) if out['run'] else [],
                                       'seconds': round(time.time() - t0, 1)}
    except Exception as exc:
        log.exception('run %s: the analyst stage failed', record.get('run_id'))
        record['errors'].append(f'analyst stage: {exc}')
    # stage 2: decision agent
    try:
        t0 = time.time()
        q2 = f'What should we order for {item} in {store}? Choose an option and explain.'
        run = decision_agent.run_decision_agent(q2, settings=settings)
        tokens += run['tokens']
        checks = decision_agent.check_decision_answer(q2, run['answer'], run['steps'], settings) if run['answer'] else []
        option, qty = decision_agent.parse_decision_line(run['answer'])
        tool_step = [s for s in run['steps'] if s['tool'] == 'decide_order']
        record['stages']['decision'] = {'answer': run['answer'], 'option': option, 'order_qty': qty,
                                        'tool_status': tool_step[-1]['result'].get('status') if tool_step else None,
                                        'tool_reasons': tool_step[-1]['result'].get('reasons') if tool_step else None,
                                        'checks': [{'name': n, 'passed': p, 'detail': d} for n, p, d in checks],
                                        'steps': _compact_steps(run['steps']), 'seconds': round(time.time() - t0, 1)}
    except Exception as exc:
        log.exception('run %s: the decision stage failed', record.get('run_id'))
        record['errors'].append(f'decision stage: {exc}')
    # stage 3: explanation and risk agents with a fixed format. They only add text: a problem here sends the case to a person, never hides it.
    try:
        record['reproducibility'] = versions.snapshot(item, store, settings)
        if use_structured:
            out = decide_order(item, store, **record['reproducibility']['settings'])
            if out.get('ok'):
                record['stages']['structured'] = structured.run(out)
                tokens += record['stages']['structured']['tokens']
    except Exception as exc:
        log.exception('run %s: the explanation stage failed', record.get('run_id'))
        record['structured_error'] = f'{type(exc).__name__}: {exc}'
    record['tokens'] = tokens
    record['final_status'], record['final_reason'] = decide_final_status(record)
    record['seconds'] = round(time.time() - started, 1)
    write_audit(record, audit_path)
    return record


def decide_final_status(record):
    """Plain rules. ready = nobody needs to look. needs_human = a person must approve. failed = do not use."""
    if not record.get('item') or not record.get('store'):
        return 'refused', 'could not find an item id and a store id in the question'
    analyst = record['stages'].get('analyst')
    decision = record['stages'].get('decision')
    if record['errors'] or not analyst or not decision:
        return 'failed', 'a stage crashed or is missing: ' + '; '.join(record['errors'])
    failed = [c['name'] for c in decision['checks'] if not c['passed']]
    if not decision['checks'] or failed:
        return 'failed', f'decision checks failed: {failed or "no checks ran"}'
    if analyst['status'] == 'rejected after revisions':
        return 'failed', 'analyst answer rejected by the verifier'
    if analyst['status'] == 'escalated to a human':
        return 'needs_human', 'verifier escalated the analyst answer'
    if record.get('injection_flags'):
        return 'needs_human', 'the question contains text that looks like an attempt to instruct the system'
    extra = record['stages'].get('structured')
    if extra:
        bad = [c['name'] for c in extra['checks'] if not c['passed']]
        if bad or extra['disagreements']:
            return 'needs_human', f"the explanation agents failed a check or disagree: {bad + extra['disagreements']}"
    if decision['tool_status'] == 'needs_approval':
        return 'needs_human', 'decision tool says needs_approval: ' + '; '.join(decision['tool_reasons'] or [])
    # the cost-based choice normally orders LESS than the service-level rule (81% of cases in notebook 14);
    # ordering more is rare (2%) and worth a human look. A big gap in either direction is normal, so it is not a rule.
    if analyst['order_qty'] is not None and decision['order_qty'] is not None and decision['order_qty'] > analyst['order_qty']:
        return 'needs_human', f"decision orders more ({decision['order_qty']}) than the service-level rule ({analyst['order_qty']})"
    return 'ready', 'all stages passed'


def expected_status_by_code(item, store, settings=None):
    """What a pure-code run says, used as the answer key in the evaluation: no language model involved."""
    kwargs = {k: v for k, v in (settings or {}).items() if k in demand.TOOLS['decide_order']['parameters']}
    out = decide_order(item, store, **kwargs)
    if not out.get('ok'):
        return 'failed', out
    return ('needs_human' if out['status'] == 'needs_approval' else 'ready'), out


REQUIRED_FIELDS = ['run_id', 'time_utc', 'question', 'item', 'store', 'settings_given', 'stages', 'final_status', 'final_reason', 'seconds']


def audit_problems(record):
    """What is wrong with an audit record? An audit trail is only useful if it is complete."""
    problems = [f'missing {k}' for k in REQUIRED_FIELDS if k not in record]
    if record.get('final_status') in ('ready', 'needs_human', 'failed'):
        for stage in ('analyst', 'decision'):
            if stage not in record.get('stages', {}):
                problems.append(f'no {stage} stage')
    return problems
