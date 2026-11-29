"""Versioned rule behavior audit. Passing contracts is not field accuracy."""
import argparse
import hashlib
import json
from pathlib import Path

from models.rules import RULES_VERSION, RULES_SHA256, evaluate_rules, select_rule


def audit(catalog_path, cases_path, output=None):
    catalog_path, cases_path = Path(catalog_path), Path(cases_path)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if catalog["version"] != RULES_VERSION:
        raise ValueError("Rule catalog version does not match the engine")
    if cases.get("case_kind") != "synthetic_behavior_contracts_not_physical_ground_truth":
        raise ValueError("Declare synthetic contract cases explicitly; field validation is separate")
    ids = [case["id"] for case in cases["cases"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs")
    registry = {rule["id"]: rule for rule in catalog["rules"]}
    if len(registry) != len(catalog["rules"]):
        raise ValueError("Duplicate rule IDs")
    for rule in registry.values():
        if not rule.get("case_ids") or not set(rule["case_ids"]) <= set(ids):
            raise ValueError("Every catalog rule needs existing positive/negative case references")
    results = []
    for case in cases["cases"]:
        matches = evaluate_rules(case["features"])
        selected = select_rule(matches)
        for rule in matches:
            if rule.rule_name not in registry or registry[rule.rule_name]["scope"] != rule.scope:
                raise ValueError("Matched rule is missing or has a different scope in the catalog")
        actual = {"selected": selected.rule_name if selected else None,
                  "scope": selected.scope if selected else None,
                  "matches": [rule.rule_name for rule in matches]}
        passed = actual == {"selected": case["expected_selected"], "scope": case["expected_scope"],
                            "matches": case["expected_matches"]}
        results.append({"id": case["id"], "passed": passed, "actual": actual})
    by_case = {case["id"]: case["actual"]["matches"] for case in results}
    for rule in registry.values():
        outcomes = [rule["id"] in by_case[case_id] for case_id in rule["case_ids"]]
        if not any(outcomes) or all(outcomes):
            raise ValueError("Every catalog rule requires a matching case and a non-matching control")
    report = {"rules_version": RULES_VERSION, "rules_sha256": RULES_SHA256,
        "catalog_sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
        "cases_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(), "case_count": len(results),
        "behavior_contract_passed": all(result["passed"] for result in results),
        "physical_cause_accuracy_evaluated": False, "model_promotion_allowed": False, "cases": results}
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("config/cause_rule_catalog.json"))
    parser.add_argument("--cases", type=Path, default=Path("config/cause_rule_cases.json"))
    parser.add_argument("--output", type=Path, default=Path("data/training-runs/cause-rule-audit.json"))
    args = parser.parse_args()
    report = audit(args.catalog, args.cases, args.output)
    print(json.dumps(report, indent=2))
    if not report["behavior_contract_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
