from models.audit_cause_rules import audit
from models.rules import apply_rules, evaluate_rules


def test_rule_catalog_contracts_do_not_claim_field_accuracy():
    report = audit('config/cause_rule_catalog.json', 'config/cause_rule_cases.json')
    assert report['case_count'] == 10
    assert report['behavior_contract_passed']
    assert report['physical_cause_accuracy_evaluated'] is False
    assert report['model_promotion_allowed'] is False


def test_context_does_not_hide_diagnostic_phase_mismatch():
    row = {'fault_count': 2, 'faulted_phases': 'A+B', 'fault_type': '3PH', 'fault_duration_ms': 100,
           'peak_fault_current_a': 5000, 'reclose_successful': False, 'soe_phase_mismatch': True,
           'healthy_phase_voltage_ratio': .99}
    assert len(evaluate_rules(row)) == 3
    assert apply_rules(row).rule_name == 'soe_waveform_phase_mismatch'
