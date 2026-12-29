"""A small tool-calling agent: the model decides which tool to call, OUR code runs the tool.

The loop:  question -> model -> (tool call -> our code runs it -> result back to the model)* -> final answer.
The model never runs code and never sees the data files; it only sees what the tools return.
"""
import json
import re

from ..tools import forecast as demand
from ..tools import inventory as inventory_tools  # noqa: F401  (registers the inventory tools)

from .. import config, llm

SYSTEM_PROMPT = """You are a demand and inventory analyst for a retail chain (Walmart-like stores in CA, TX, WI).
You answer questions about ONE item in ONE store using the tools you are given.

Rules:
1. Every number in your answer must come from a tool result. Never estimate, guess or do hidden arithmetic.
2. If the question does not name both an item id and a store id, ask for the missing one instead of guessing.
3. For an order question call recommend_order. Call classify_series or get_recent_sales only when they help to explain.
4. Report every warning and flag in the tool results in plain words (for example a missing model or an unreliable supplier).
5. If a tool returns ok=false, read the error. Fix the call once if you can; otherwise say what is wrong.
6. State the assumptions you used (service level, lead time, review days).
7. Keep the answer short: a one-line recommendation, then at most 5 bullet points.
8. For an order question, end with one final line exactly like:  DECISION: order_qty=<integer>
   (use order_qty=0 when no order is needed, and omit the line when you could not get a recommendation)."""


BUSINESS_SETTINGS = ('service_level', 'review_days', 'lead_time_buffer_std',
                     'waste_multiplier', 'max_stockout_prob', 'order_budget', 'expedite_premium', 'missed_sale_multiplier', 'target_service_level')
ANALYST_TOOLS = ['classify_series', 'forecast_demand', 'forecast_range', 'get_recent_sales', 'get_inventory', 'recommend_order']


def tool_specs(names=None, hide=()):
    """Our TOOLS dict -> the list the model API expects. `hide` removes parameters from the menu."""
    specs = []
    names = ANALYST_TOOLS if names is None else names
    for name, spec in demand.TOOLS.items():
        if name not in names:
            continue
        properties = {key: {'type': value['type'], 'description': value['description']}
                      for key, value in spec['parameters'].items() if key not in hide}
        specs.append({'type': 'function', 'name': name, 'description': ' '.join(spec['description'].split()),
                      'parameters': {'type': 'object', 'properties': properties,
                                     'required': ['item_id', 'store_id'], 'additionalProperties': False}})
    return specs


def compact_for_model(result):
    """Shorter tool output for the model: a 28-number daily list becomes 4 weekly totals."""
    result = dict(result)
    if 'forecast_daily' in result:
        daily = result.pop('forecast_daily')
        result['forecast_weekly_totals'] = [round(sum(daily[i:i + 7]), 1) for i in range(0, len(daily), 7)]
    return result


def default_settings(tool_names=None):
    """The defaults of the business settings of the tools in the menu, read from their signatures
    (so the text can never go out of date)."""
    import inspect
    names = ANALYST_TOOLS if tool_names is None else tool_names
    found = {}
    for name in names:
        for pname, p in inspect.signature(demand.TOOLS[name]['function']).parameters.items():
            if pname in BUSINESS_SETTINGS and p.default is not inspect.Parameter.empty:
                found.setdefault(pname, p.default)
    return found


def run_agent(question, max_steps=8, tool_names=None, system_prompt=SYSTEM_PROMPT, effort='low',
              settings=None, let_model_choose_settings=False):
    """Run the agent loop.
    settings: business settings fixed by the CALLER (for example {'service_level': 0.95}). Unless
    let_model_choose_settings=True they are not in the tool menu, and our code adds them to every call."""
    client = llm.responses_client()
    history = [{'role': 'user', 'content': question}]
    steps = []
    tokens = 0
    hide = () if let_model_choose_settings else BUSINESS_SETTINGS
    specs = tool_specs(tool_names, hide=hide)
    in_force = {}
    if not let_model_choose_settings:
        defaults = default_settings(tool_names)
        in_force = {**defaults, **{k: v for k, v in (settings or {}).items() if k in defaults}}   # settings of tools this agent does not have are not mentioned
        system_prompt = (system_prompt + '\n\nBusiness settings fixed by the caller (you cannot change them, state them in your answer): '
                         + json.dumps(in_force))
    for step in range(max_steps):
        response = client.responses.create(model=config.AZURE_OPENAI_MODEL, instructions=system_prompt,
                                           input=history, tools=specs, reasoning={'effort': effort})
        tokens += getattr(getattr(response, 'usage', None), 'total_tokens', 0) or 0
        history += [item.model_dump(exclude_none=True) for item in response.output]
        calls = [item for item in response.output if item.type == 'function_call']
        if not calls:
            return {'answer': response.output_text, 'steps': steps, 'tokens': tokens, 'stopped_because': 'answered'}
        for call in calls:
            try:
                arguments = json.loads(call.arguments)
                if not let_model_choose_settings:
                    # our code decides the business settings: drop anything the model sent, add the caller's values
                    arguments = {k: v for k, v in arguments.items() if k not in BUSINESS_SETTINGS}
                    if call.name in demand.TOOLS:
                        allowed = demand.TOOLS[call.name]['parameters']
                        arguments.update({k: v for k, v in in_force.items() if k in allowed})
                result = demand.call_tool(call.name, **arguments)
            except Exception as exc:                      # a bad tool call must not crash the agent
                arguments = {}
                result = {'ok': False, 'error': f'could not run tool: {exc}'}
            steps.append({'tool': call.name, 'arguments': arguments, 'ok': result.get('ok'),
                          'warnings': result.get('warnings', []), 'flags': result.get('flags', []), 'result': result})
            history.append({'type': 'function_call_output', 'call_id': call.call_id,
                            'output': json.dumps(compact_for_model(result))})
    return {'answer': None, 'steps': steps, 'tokens': tokens, 'stopped_because': 'max_steps'}


def parse_decision(answer):
    """The integer after 'DECISION: order_qty=' or None."""
    match = re.search(r'DECISION:\s*order_qty\s*=\s*(\d+)', answer or '')
    return int(match.group(1)) if match else None


def numbers_in(text):
    return [float(x.replace(',', '')) for x in re.findall(r'-?\d[\d,]*\.?\d*', text or '') if x.replace(',', '').replace('.', '').replace('-', '').isdigit()]


def numbers_in_results(steps):
    found = set()
    def walk(value):
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            found.add(round(float(value), 2))
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v)
        elif isinstance(value, str):
            for x in numbers_in(value):
                found.add(round(x, 2))
    for step in steps:
        walk(compact_for_model(step['result']))
        walk(step['arguments'])
    return found


def unverified_numbers(answer, steps, tolerance=0.06):
    """Numbers in the answer (decision line excluded) that match no tool number, even after rounding."""
    text = re.sub(r'DECISION:.*', '', answer or '')
    known = numbers_in_results(steps)
    unverified = []
    for number in numbers_in(text):
        if number in (0, 1, 2, 3, 4, 5, 6, 7):
            continue
        candidates = [number, number / 100]               # '95%' in the text is 0.95 in a tool result
        if not any(abs(c - k) <= max(tolerance / 10 if c is not number else tolerance, 0.006 * abs(k)) for c in candidates for k in known):
            unverified.append(number)
    return unverified
