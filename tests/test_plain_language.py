"""Plain wording: names, statuses, reasons and warnings are translated; the report puts technical material last."""
import re

import pytest

from retail_inventory import plain


def test_option_and_units_text():
    assert plain.option_text('no_order', 0) == 'Do not order'
    assert plain.option_text('cover_expected_demand', 18) == 'Order 18 units: just enough for the expected sales'
    assert plain.option_text('service_0.9+expedite', 40) == 'Order 40 units: extra safety stock (covers demand 90% of the time), fast delivery'
    assert plain.units_text('service_0.9+expedite', 40) == '40 units (fast delivery)' and plain.units_text('no_order', 0) == 'no order' and plain.units_text('service_0.8', 7) == '7 units'


def test_reasons_become_plain_tags_and_sentences():
    over_limit = 'no option within budget keeps the stockout probability under 0.5: chose the lowest risk within budget'
    cheapest = 'the cheapest option (service_0.9) has stockout probability 0.57, above the limit 0.5'
    budget = 'the cheapest option on expected cost (cover_expected_demand, order cost 2300.5) is above the budget 1500.0'
    assert plain.reason_text(over_limit, short=True) == 'Sell-out risk above your 50% limit'
    assert plain.reason_text(cheapest, short=True) == 'Sell-out risk 57%, above your 50% limit'
    assert plain.reason_text(budget, short=True) == 'Over the $1,500 spending limit' and 'more than the $1,500.00 spending limit' in plain.reason_text(budget)
    assert plain.reason_text('no option fits the budget', short=True) == 'Over the spending limit'
    assert plain.reason_tags([over_limit, cheapest]) == ['Sell-out risk 57%, above your 50% limit']          # the specific tag replaces the generic one
    assert plain.reason_tags(None) == [] and plain.reason_text('something new') == 'something new'
    assert 'above your 50.4%' not in plain.reason_text('has stockout probability 0.504, above the limit 0.5', short=True)
    assert plain.reason_text('has stockout probability 0.504, above the limit 0.5', short=True) == 'Sell-out risk 50.4%, above your 50% limit'


def test_the_decision_line_is_removed_for_people():
    answer = 'Order 40 units.\n- the risk is 30%\n\nDECISION: option=service_0.9 order_qty=40'
    assert plain.strip_decision_line(answer) == 'Order 40 units.\n- the risk is 30%'
    assert plain.strip_decision_line('**DECISION:** option=a order_qty=1').strip() == ''
    assert plain.strip_decision_line(None) is None and 'DECISION' not in plain.strip_decision_line('x\n  DECISION: option=a order_qty=1')


def test_flags_and_warnings_have_plain_sentences():
    assert 'less than 85%' in plain.flag_text('unreliable_supplier')
    for key in ('long_window', 'window_capped', 'short_history', 'no_sales_in_history', 'holt_winters_fell_back_to_average', 'lightgbm_not_available', 'not_calibrated'):
        text = plain.warning_text(f'{key}: some technical detail')
        assert '_' not in text and 'technical detail' not in text and text.endswith('.'), key
    assert plain.warning_text('trained_risk_model_not_used: the trained model covers 4 to 14 days between orders, not 30; the risk check uses the simulation') == \
        'The trained risk model was not used, so the chance of selling out comes from the what-if simulation (the trained model covers 4 to 14 days between orders, not 30).'


def test_the_decision_agent_prompt_asks_for_plain_words():
    from retail_inventory.agents import decision_agent
    prompt = decision_agent.SYSTEM_PROMPT_DECISION
    for part in ('everyday shop language', '34% chance of running out', 'fast delivery', 'estimated total cost', "manager's approval", 'people do not see this line'):
        assert part in prompt, part


@pytest.mark.needs_data
def test_report_main_part_is_plain_and_technical_material_comes_last():
    from retail_inventory.report import build_report
    text = ' '.join(build_report('FOODS_1_085', 'CA_3', {'missed_sale_multiplier': 3, 'max_stockout_prob': 0.3}).split())
    cut = text.upper().index('TECHNICAL DETAILS')
    main, details = text[:cut], text[cut:]
    assert 'Based on: 7 days between orders' in main and 'Also changed from the usual: cost of a missed sale: 3x its margin' in main
    for jargon in ('imagined', 'imagine', 'simple rule', 'Simple rule', 'Expected loss', 'EXPECTED LOSS', 'service_0', 'cover_expected_demand', 'Flag:', 'Warning:', 'needs_approval', 'stockout probability'):
        assert jargon not in text, jargon
    assert 'Brier' not in main and 'Brier' in details
    assert 'All settings behind this answer' in details and 'How this compares to a basic safety-stock rule' in details
    assert 'The settings behind' not in main and 'Safety level of the basic rule' in details and 'Safety level' not in main


@pytest.mark.needs_data
def test_report_explains_warnings_in_plain_words_and_the_chart_says_fast():
    from retail_inventory.report import build_report
    text = ' '.join(build_report('FOODS_1_085', 'CA_3', {'review_days': 30, 'max_stockout_prob': 1, 'order_budget': 100000}).split())
    assert 'The plan covers more than 28 days' in text and 'long_window' not in text
    html = build_report('FOODS_1_085', 'CA_3', {'max_stockout_prob': 0.3}, 'html')
    assert '(fast)' in html and not re.search(r'>\d+F</text>', html) and 'fast = fast delivery' in html.replace('(fast)', 'fast')


def test_run_reasons_in_plain_words():
    assert plain.run_reason_text('all stages passed') == 'all checks passed'
    text = plain.run_reason_text('decision tool says needs_approval: no option fits the budget')
    assert text == "the order needs a manager's approval: no option fits inside the spending limit"
    assert 'needs_approval' not in plain.run_reason_text('decision tool says needs_approval: ')
    assert plain.run_reason_text('a stage crashed: boom') == 'a stage crashed: boom'


def test_the_approval_check_accepts_signoff_wording():
    from retail_inventory.agents import decision_agent
    source = open(decision_agent.__file__).read()
    assert "'sign-off'" in source and "approval_is_stated" in source
