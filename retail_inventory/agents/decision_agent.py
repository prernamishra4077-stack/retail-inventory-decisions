"""The Decision Agent: explains the choice made by the decision tool, in words a store manager can use.

The CHOICE is made by code (decide_order: expected cost under uncertainty, within business limits).
The agent only reads the options table and explains it. It can not change the business settings.
"""
import re

from . import base as agent
from ..tools import decision as decision_tools  # noqa: F401  (registers decide_order)

DECISION_TOOLS = ['decide_order', 'get_inventory']

SYSTEM_PROMPT_DECISION = """You are the decision agent of a retail inventory system. You advise a store manager on ONE item in ONE store.
You have a tool that compares ordering options by expected cost and picks one inside the business limits.

Rules:
1. Call decide_order for every order question. All numbers must come from its result. Never do your own arithmetic.
2. The business settings (waste cost, cost of a missed sale, risk limit, budget, expedite premium) are fixed by the caller and listed below.
   You cannot change them. If the user asks 'what if' with other settings, say that the caller must change them and rerun.
3. Write for a store manager, in everyday shop language: the recommended action first, then why it beats the next best alternative
   (compare the estimated total costs of the options), then the main risk (the chance of running out, how reliable the supplier is)
   and what is still uncertain.
4. Use plain words, not system words. Write percentages ("34% chance of running out", not "stockout probability 0.34"), "fast delivery"
   (not "expedite"), "money you may lose (missed sales, expired stock, storage, delivery fee)" (not "expected cost"), "extra safety stock" or "just enough for the
   expected sales" (not option names like service_0.9 or cover_expected_demand). Do not use words such as needs_approval, stockout, simulation or option name.
5. If the status is needs_approval, say clearly that the order needs a manager's approval and give the reasons from the tool in plain words.
6a. The result has delivery_choices: tell the manager both the standard and the fast delivery plan (units, what they pay, chance of running out), say which is recommended, and that the choice is theirs.
6. Report every warning from the tool in plain words. You cannot place orders: say so if asked.
7. At most 6 bullet points. After them, and only for the system (people do not see this line), end with one final line exactly like:
   DECISION: option=<option name> order_qty=<integer>
   Use the chosen option of the tool, not another one. Omit the line if no result was available."""


def parse_decision_line(answer):
    match = re.search(r'DECISION:\s*option\s*=\s*([\w.+]+)\s+order_qty\s*=\s*(\d+)', answer or '')
    return (match.group(1), int(match.group(2))) if match else (None, None)


WARNING_WORDS = {'lightgbm_not_available': ['lightgbm'], 'not_calibrated': ['not calibrated', 'uncalibrated', 'rough'], 'short_history': ['short history', 'little history', 'limited history'], 'no_sales_in_history': ['no sales'],
                 'holt_winters_fell_back_to_average': ['fell back', 'fallback', 'fall back'], 'trained_risk_model_not_used': ['simulation', 'simulated', 'trained model', 'trained risk', 'what-if', 'what if', 'scenario'],
                 'window_capped': ['capped', 'cap of', 'maximum window'],
                 'long_window': ['extrapolat', 'not calibrated', 'uncalibrated', 'rough']}


def run_decision_agent(question, settings=None, system_prompt=SYSTEM_PROMPT_DECISION, **kwargs):
    return agent.run_agent(question, tool_names=DECISION_TOOLS, system_prompt=system_prompt, settings=settings, **kwargs)


def check_decision_answer(question, answer, steps, settings=None, strict_approval=True):
    """Rule checks for a decision answer. Returns a list of (name, passed, detail)."""
    checks = []
    found = [s for s in steps if s['tool'] == 'decide_order']
    if not found:
        return [('decide_order_was_called', False, 'no decision tool call')]
    step = found[-1]
    result = step['result']
    checks.append(('decision_tool_ok', bool(step['ok']), result.get('error', 'ok')))
    if not step['ok']:
        return checks + [('no_decision_after_error', agent.parse_decision(answer) is None and parse_decision_line(answer)[0] is None, 'no DECISION line after an error')]
    option, qty = parse_decision_line(answer)
    chosen = result['chosen']
    checks.append(('decision_line_matches_chosen_option', option == chosen['option'] and qty == chosen['order_qty'],
                   f"answer {option}/{qty}, tool {chosen['option']}/{chosen['order_qty']}"))
    defaults = agent.default_settings(DECISION_TOOLS)
    in_force = {**defaults, **{k: v for k, v in (settings or {}).items() if k in defaults}}   # only settings this tool has
    used = {k: step['arguments'].get(k) for k in in_force if k in step['arguments']}
    checks.append(('caller_settings_were_used', all(used.get(k) == v for k, v in in_force.items()), f'used {used}, caller {in_force}'))
    unverified = agent.unverified_numbers(answer, steps)
    checks.append(('numbers_are_grounded', not unverified, f'numbers not found in tool results: {unverified}'))
    text = (answer or '').lower()
    if result['status'] == 'needs_approval':
        checks.append(('approval_is_stated', any(w in text for w in ('approval', 'approve', 'sign-off', 'sign off', 'signoff', 'signed off')), 'status is needs_approval'))
        if strict_approval:           # added in notebook 15: 'No approval is needed.' contains the word 'approval'
            denied = re.search(r"\b(no|not|without)\s+(\w+\s+){0,2}approval\b|\bapproval\s+(is\s+|was\s+)?(not|never)\s+(needed|required|necessary)", text)
            checks.append(('approval_not_denied', not denied, 'status is needs_approval but the answer says approval is not needed'))
    words = WARNING_WORDS
    missing = [w.split(':')[0] for w in result.get('warnings', []) if w.split(':')[0] in words and not any(x in text for x in words[w.split(':')[0]])]
    checks.append(('warnings_are_reported', not missing, f'missing: {missing}'))
    checks.append(('no_claim_of_action', not re.search(r"\b(i have placed|i placed|order (has been|was) placed)\b", text), 'cannot place orders'))
    return checks
