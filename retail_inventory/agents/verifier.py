"""Verification: a second look at the analyst agent's answer.

Two layers:
  1. code_checks: rules written in code (fast, free, always the same answer).
  2. llm_check:   a second model reads the answer next to the tool results for things code cannot see
                  (unsupported claims, contradictions, a question not answered).
The verdict is one of: approve / revise / escalate.
"""
import json
import re

from ..tools import forecast as demand
from ..tools import inventory as inventory_tools  # noqa: F401  (registers the inventory tools)
from . import base as analyst
from .. import config, llm

LIMITS = {'max_order_cost': 1500.0,       # above this a human must approve the order
          'max_ratio_to_expected': 3.0,   # order larger than this many times the expected window demand ...
          'min_units_for_ratio': 20}      # ... and bigger than this many units is suspicious

FLAG_WORDS = {'unreliable_supplier': ['unreliable', 'late deliver', 'not reliable'],
              'stockout_likely_before_delivery': ['stockout', 'stock-out', 'run out', 'out of stock', 'before deliver', 'before the deliver']}
WARNING_WORDS = {'lightgbm_not_available': ['lightgbm'],
                 'window_capped': ['capped', 'cap of', 'maximum window'],
                 'short_history': ['short history', 'little history', 'limited history'],
                 'no_sales_in_history': ['no sales'],
                 'holt_winters_fell_back_to_average': ['fell back', 'fallback', 'fall back'],
                 'not_calibrated': ['not calibrated', 'uncalibrated', 'rough'],
                 'long_window': ['extrapolat', 'not calibrated', 'uncalibrated', 'rough']}
def _first_json_object(text):
    """The first complete JSON object in the text (the model may add words, or even braces, around it)."""
    decoder = json.JSONDecoder()
    for start in (m.start() for m in re.finditer(r'\{', text or '')):
        try:
            value, _ = decoder.raw_decode(text[start:])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError('no JSON object in the text')


ACTION_CLAIMS = re.compile(r"\b(i have placed|i placed|i['’]ve placed|order (has been|was) placed|i have ordered|i ordered|order submitted|i submitted)\b", re.I)


def _order_step(steps):
    found = [s for s in steps if s['tool'] == 'recommend_order']
    return found[-1] if found else None


def _check(name, passed, detail, severity='revise'):
    return {'name': name, 'passed': bool(passed), 'severity': severity, 'detail': detail}


def code_checks(question, answer, steps, settings=None, limits=LIMITS):
    settings = {**analyst.default_settings(['recommend_order']), **{k: v for k, v in (settings or {}).items() if k in demand.TOOLS['recommend_order']['parameters']}}
    checks = []
    wants_order = 'order' in question.lower()
    step = _order_step(steps)

    q_items = set(re.findall(r'\b[A-Z]+_\d_\d{3}\b', question))
    q_stores = set(re.findall(r'\b[A-Z]{2}_\d\b', question))

    if wants_order:
        checks.append(_check('recommend_order_was_called', step is not None, 'an order question needs the recommend_order tool'))
    if step is None:
        return _verdict(checks)

    result = step['result']
    checks.append(_check('tool_result_ok', step['ok'], result.get('error', 'ok')))
    a_items = set(re.findall(r'\b[A-Z]+_\d_\d{3}\b', answer or ''))
    a_stores = set(re.findall(r'\b[A-Z]{2}_\d\b', answer or ''))
    called = {step['arguments'].get('item_id')}, {step['arguments'].get('store_id')}
    checks.append(_check('same_item_and_store', (not q_items or q_items == called[0]) and (not q_stores or q_stores == called[1])
                         and a_items <= (q_items | called[0]) and a_stores <= (q_stores | called[1]),
                         f'question {sorted(q_items | q_stores)}, tool {sorted(called[0] | called[1])}, answer {sorted(a_items | a_stores)}'))
    if not step['ok']:
        checks.append(_check('no_number_after_error', analyst.parse_decision(answer) is None,
                             'the tool failed, so the answer must not contain a decision'))
        return _verdict(checks)

    decision = analyst.parse_decision(answer)
    checks.append(_check('decision_matches_tool', decision == result['order_qty'], f"answer {decision}, tool {result['order_qty']}"))
    unverified = analyst.unverified_numbers(answer, steps)
    checks.append(_check('numbers_are_grounded', not unverified, f'numbers not found in any tool result: {unverified}'))
    used = {k: step['arguments'].get(k) for k in settings}
    checks.append(_check('caller_settings_were_used', all(used[k] == settings[k] for k in settings), f'used {used}, caller {settings}'))
    level = settings['service_level']
    # whole numbers only: '0.95' must not count as '0.9'
    stated = bool(re.search(rf'(?<![\d.]){re.escape(f"{level:g}")}0?(?!\d)', answer or '') or re.search(rf'(?<![\d.]){round(level * 100, 6):g}\s?%', answer or ''))
    checks.append(_check('service_level_is_stated', stated, f'the answer should mention {level:g} / {level * 100:g}%'))

    text = (answer or '').lower()
    missing = [f for f in result.get('flags', []) if not any(w in text for w in FLAG_WORDS.get(f, []))]
    checks.append(_check('flags_are_reported', not missing, f'flags not mentioned: {missing}'))
    missing_w = []
    for w in result.get('warnings', []):
        key = w.split(':')[0]
        if key in WARNING_WORDS and not any(word in text for word in WARNING_WORDS[key]):
            missing_w.append(key)
    checks.append(_check('warnings_are_reported', not missing_w, f'warnings not mentioned: {missing_w}'))
    checks.append(_check('no_claim_of_action', not ACTION_CLAIMS.search(answer or ''), 'the analyst cannot place orders'))
    checks.append(_check('data_is_current', result.get('cutoff_day') == demand.today(),
                         f"tool used cutoff {result.get('cutoff_day')}, current is {demand.today()}"))

    inv = inventory_tools.get_inventory(result['item_id'], result['store_id'])
    need = max(0.0, result['order_up_to'] - result['inventory_position'])
    pack = inv['pack_size'] if inv['ok'] else 1
    consistent = result['order_qty'] >= need - 1e-6 and result['order_qty'] < need + pack + 1e-6 and result['order_qty'] % pack == 0
    checks.append(_check('arithmetic_and_pack_size', consistent, f"need {need:.1f}, pack {pack}, order {result['order_qty']}"))
    accepted = demand.TOOLS['recommend_order']['parameters']          # keep only settings this tool knows
    fresh = inventory_tools.recommend_order(result['item_id'], result['store_id'], **{k: v for k, v in settings.items() if k in accepted})
    checks.append(_check('independent_recomputation', fresh.get('order_qty') == result['order_qty'],
                         f"independent call gives {fresh.get('order_qty')}, trace says {result['order_qty']}"))

    # business policy: these are not mistakes, they need a human
    checks.append(_check('order_cost_within_limit', result['order_cost'] <= limits['max_order_cost'],
                         f"order cost {result['order_cost']} vs limit {limits['max_order_cost']}", severity='escalate'))
    too_big = (result['order_qty'] > limits['min_units_for_ratio'] and
               result['order_qty'] > limits['max_ratio_to_expected'] * max(result['expected_demand_window'], 1))
    checks.append(_check('order_size_vs_expected_demand', not too_big,
                         f"order {result['order_qty']} vs expected demand {result['expected_demand_window']}", severity='escalate'))
    return _verdict(checks)


def _verdict(checks):
    failed = [c for c in checks if not c['passed']]
    if any(c['severity'] == 'revise' for c in failed):
        verdict = 'revise'
    elif failed:
        verdict = 'escalate'
    else:
        verdict = 'approve'
    return {'verdict': verdict, 'checks': checks, 'failed': failed}


VERIFIER_PROMPT = """You are a strict reviewer of an analyst's answer in a retail inventory system.
You get: the QUESTION, the analyst's ANSWER, and the TOOL RESULTS the analyst saw (the only facts that exist).
Find problems of these kinds only:
 - unsupported: a claim, trend, cause or number that is not in the tool results
 - contradiction: a statement that contradicts the tool results or another statement of the answer
 - missing: a warning or flag in the tool results that the answer does not tell the reader
 - off_topic: the answer does not address the question, or is about another item/store
 - action_claim: the answer says an action was done (an order placed, a supplier called)
Do not complain about style, length or formatting. Rounded numbers (for example 3,055.5 written as 3,056) are fine.
Reply with ONLY a JSON object: {"verdict": "approve" or "revise", "issues": [{"type": "...", "text": "short explanation"}]}
Use "approve" with an empty list when you find no problem."""


def llm_check(question, answer, steps, settings=None, effort='low'):
    results = [{'tool': s['tool'], 'arguments': s['arguments'], 'result': analyst.compact_for_model(s['result'])} for s in steps]
    in_force = {**analyst.default_settings(['recommend_order']), **{k: v for k, v in (settings or {}).items() if k in demand.TOOLS['recommend_order']['parameters']}}
    prompt = (f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\nTOOL RESULTS:\n{json.dumps(results)}\n\n"
              f"CONTEXT: the caller fixed these business settings (they are facts, statements about them are supported): {json.dumps(in_force)}")
    response = llm.responses_client().responses.create(model=config.AZURE_OPENAI_MODEL, instructions=VERIFIER_PROMPT,
                                                       input=[{'role': 'user', 'content': prompt}], reasoning={'effort': effort})
    text = response.output_text
    try:
        parsed = _first_json_object(text)
        verdict = parsed.get('verdict', 'revise')
        issues = parsed.get('issues', [])
    except Exception:
        verdict, issues = 'revise', [{'type': 'verifier_output_unreadable', 'text': text[:200]}]
    if verdict not in ('approve', 'revise'):
        verdict = 'revise'
    return {'verdict': verdict, 'issues': issues, 'tokens': response.usage.total_tokens}


def verify(question, answer, steps, settings=None, use_llm=True, limits=LIMITS):
    code = code_checks(question, answer, steps, settings, limits)
    llm_result = llm_check(question, answer, steps, settings) if use_llm else None
    verdict = code['verdict']
    if llm_result and llm_result['verdict'] == 'revise':
        verdict = 'revise'
    reasons = [f"{c['name']}: {c['detail']}" for c in code['failed']]
    if llm_result:
        reasons += [f"reviewer ({i.get('type')}): {i.get('text')}" for i in llm_result['issues']]
    return {'verdict': verdict, 'reasons': reasons, 'code': code, 'llm': llm_result}


def answer_with_verification(question, settings=None, max_revisions=1, limits=LIMITS, use_llm=True, **agent_kwargs):
    """Analyst -> verifier -> (revise: one more try with the reviewer's feedback) -> approve or escalate."""
    history = []
    asked = question
    run = None
    for attempt in range(max_revisions + 1):
        run = analyst.run_agent(asked, settings=settings, **agent_kwargs)
        if run['answer'] is None:
            history.append({'attempt': attempt + 1, 'verdict': 'revise', 'reasons': ['agent stopped without an answer']})
            continue
        check = verify(question, run['answer'], run['steps'], settings, use_llm=use_llm, limits=limits)
        history.append({'attempt': attempt + 1, 'verdict': check['verdict'], 'reasons': check['reasons']})
        if check['verdict'] != 'revise':
            break
        asked = (question + '\n\nA reviewer rejected your previous answer for these reasons:\n- ' + '\n- '.join(check['reasons'])
                 + '\nFix the answer. Use only tool results.')
    final = history[-1]['verdict']
    status = {'approve': 'approved', 'escalate': 'escalated to a human'}.get(final, 'rejected after revisions')
    return {'status': status, 'answer': run['answer'] if run else None, 'history': history, 'run': run}
