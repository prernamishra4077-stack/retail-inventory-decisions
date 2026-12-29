"""Tests of the plain-code rules around the agents (no data, no database, no language model needed)."""
import pytest

from retail_inventory import pipeline
from retail_inventory.agents import base, decision_agent


def test_parse_question_finds_ids():
    assert pipeline.parse_question('Should we reorder FOODS_3_090 in CA_3?') == ('FOODS_3_090', 'CA_3')
    assert pipeline.parse_question('Should we reorder milk?') == (None, None)


def _record(analyst_status='approved', analyst_qty=10, decision_qty=8, tool_status='order', checks_ok=True):
    return {'item': 'FOODS_3_090', 'store': 'CA_3', 'errors': [],
            'stages': {'analyst': {'status': analyst_status, 'order_qty': analyst_qty},
                       'decision': {'checks': [{'name': 'x', 'passed': checks_ok, 'detail': ''}], 'tool_status': tool_status,
                                    'tool_reasons': [], 'order_qty': decision_qty}}}


def test_final_status_ready():
    assert pipeline.decide_final_status(_record())[0] == 'ready'


def test_final_status_failed_check_is_never_hidden():
    assert pipeline.decide_final_status(_record(checks_ok=False, tool_status='needs_approval'))[0] == 'failed'


def test_final_status_needs_human_for_escalation_and_approval_and_bigger_decision():
    assert pipeline.decide_final_status(_record(analyst_status='escalated to a human'))[0] == 'needs_human'
    assert pipeline.decide_final_status(_record(tool_status='needs_approval'))[0] == 'needs_human'
    assert pipeline.decide_final_status(_record(analyst_qty=5, decision_qty=9))[0] == 'needs_human'


def test_final_status_refused_without_ids():
    assert pipeline.decide_final_status({'item': None, 'store': None, 'errors': [], 'stages': {}})[0] == 'refused'


def test_audit_problems_detects_missing_fields():
    assert pipeline.audit_problems({'run_id': 'x'})


def test_parse_decision_lines():
    assert base.parse_decision('text\nDECISION: order_qty=12') == 12
    assert decision_agent.parse_decision_line('DECISION: option=service_0.9 order_qty=40') == ('service_0.9', 40)
    assert decision_agent.parse_decision_line('no line here') == (None, None)


def test_verifier_reads_the_first_json_object_even_with_extra_braces():
    from retail_inventory.agents.verifier import _first_json_object
    text = 'Here is {my view} first: {"verdict": "approve", "issues": []} and a {trailing} note'
    assert _first_json_object(text) == {'verdict': 'approve', 'issues': []}
    with pytest.raises(ValueError):
        _first_json_object('no json here {at all}')


def test_dsn_escapes_special_characters(monkeypatch):
    import importlib
    from retail_inventory import config
    monkeypatch.setenv('PG_PASSWORD', 'p@ss/w:rd')
    try:
        assert 'p%40ss%2Fw%3Ard@' in importlib.reload(config).PG_DSN
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_llm_client_refuses_to_start_without_settings(monkeypatch):
    from retail_inventory import config, llm
    monkeypatch.setattr(llm, '_responses_client', None)
    monkeypatch.setattr(config, 'AZURE_OPENAI_API_KEY', '')
    with pytest.raises(RuntimeError, match='not configured'):
        llm.responses_client()


def test_every_warning_the_tools_emit_is_checked_by_the_agents():
    """A warning key that does not match what the tools emit is silently never checked (it happened with holt_winters and lightgbm)."""
    import re
    from pathlib import Path
    from retail_inventory.agents import verifier
    tools = Path(base.__file__).resolve().parents[1] / 'tools'

    def emitted(*names):
        found = set()
        for name in names:
            found |= set(re.findall(r"warn(?:ings)?\.append\(f?'([a-z_]+)", (tools / f'{name}.py').read_text()))
        return found
    assert emitted('forecast', 'decision', 'inventory') - set(decision_agent.WARNING_WORDS) == set()          # the decision agent sees every tool's warnings
    assert emitted('forecast', 'inventory') - set(verifier.WARNING_WORDS) == set()                           # the analyst uses the forecast and ordering tools
    assert 'missed_sale_multiplier' in base.BUSINESS_SETTINGS and 'cost of a missed sale' in decision_agent.SYSTEM_PROMPT_DECISION
