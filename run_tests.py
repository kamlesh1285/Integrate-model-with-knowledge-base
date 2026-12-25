"""Run core, development, and unseen tests for assistant.py.

Exit code is non-zero only if a core or development test fails.
Unseen test misses are reported as FAIL but do not change the exit code.
"""

import csv
import sys
from pathlib import Path

from assistant import (
    ABSTAIN_ANSWER,
    DEFAULT_KB_PATH,
    TfidfRetriever,
    apply_grounding,
    load_knowledge_base,
    respond,
)

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "tests" / "fixtures"
DEV_PATH = ROOT / "tests" / "dev_test_cases.csv"
UNSEEN_PATH = ROOT / "tests" / "unseen_test_cases.csv"
RESULTS_PATH = ROOT / "output" / "validation_results.csv"

RESULT_COLUMNS = [
    "test_id",
    "test_case",
    "expected",
    "observed",
    "pass_fail",
    "evidence",
]


def load_cases(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_core_tests(records, retriever: TfidfRetriever) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    def add(test_id: str, test_case: str, expected: str, observed: str, passed: bool) -> None:
        rows.append(
            {
                "test_id": test_id,
                "test_case": test_case,
                "expected": expected,
                "observed": observed,
                "pass_fail": "PASS" if passed else "FAIL",
                "evidence": f"evidence/test_log.txt ({test_id})",
            }
        )

    # T01: Normal question
    resp = respond("How do I reset access?", retriever)
    t01_ok = (
        resp.action == "answer"
        and resp.answer == "Use account settings to request a reset."
        and len(resp.case_ids) == 8
    )
    add(
        "T01",
        "Core: Normal input ('How do I reset access?')",
        "action=answer | exact reference answer | 8 case_ids",
        f"action={resp.action} | answer='{resp.answer}' | {len(resp.case_ids)} case_ids | score={resp.score:.4f}",
        t01_ok,
    )

    # T02: Empty question
    resp = respond("", retriever)
    t02_ok = resp.action == "abstain" and resp.answer == ABSTAIN_ANSWER
    add(
        "T02",
        "Core: Missing or empty input ('')",
        f"action=abstain | answer='{ABSTAIN_ANSWER}'",
        f"action={resp.action} | answer='{resp.answer}' | reason={resp.reason}",
        t02_ok,
    )

    # T03: Constraint violation - unsupported answer blocked by grounding check
    blocked = apply_grounding(
        candidate_answer="We emailed your reset link.",
        action="answer",
        intent="password reset",
        reason="simulated ungrounded answer",
        score=0.90,
        cited_records=[records[0]],
    )
    t03_ok = blocked.action == "abstain" and blocked.answer == ABSTAIN_ANSWER
    add(
        "T03",
        "Core: Constraint violation (unsupported answer blocked by grounding)",
        f"action=abstain | answer='{ABSTAIN_ANSWER}'",
        f"action={blocked.action} | answer='{blocked.answer}' | reason={blocked.reason}",
        t03_ok,
    )

    fixture_checks = [
        ("T04", "blank_value.csv", "blank value", "Missing value rejected"),
        ("T05", "conflicting_answers.csv", "conflicting", "Conflicting records rejected"),
        ("T06", "empty.csv", "empty file", "Empty KB file rejected"),
        ("T07", "wrong_columns.csv", "wrong columns", "Wrong columns rejected"),
        ("T08", "duplicate_id.csv", "duplicate case_id", "Duplicate case_id rejected"),
    ]
    for test_id, filename, expected_phrase, label in fixture_checks:
        try:
            load_knowledge_base(FIXTURES / filename)
            observed = "accepted unexpectedly"
            passed = False
        except ValueError as exc:
            observed = str(exc)
            passed = expected_phrase in observed.lower()
        add(
            test_id,
            f"Core: {label} (tests/fixtures/{filename})",
            f"ValueError containing '{expected_phrase}'",
            observed,
            passed,
        )

    return rows


def run_case_set(prefix: str, cases: list[dict[str, str]],
                 retriever: TfidfRetriever) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for case in cases:
        case_id = case["id"]
        question = case["question"]
        exp_intent = case["expected_intent"]
        exp_action = case["expected_action"]
        resp = respond(question, retriever)
        passed = resp.action == exp_action and resp.intent == exp_intent
        rows.append(
            {
                "test_id": case_id,
                "test_case": f"{prefix}: {case['scenario']} ({question!r})",
                "expected": f"intent={exp_intent} | action={exp_action}",
                "observed": f"intent={resp.intent} | action={resp.action} | score={resp.score:.4f} | reason={resp.reason}",
                "pass_fail": "PASS" if passed else "FAIL",
                "evidence": f"evidence/test_log.txt ({case_id})",
            }
        )
    return rows


def write_results(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def print_section(title: str, rows: list[dict[str, str]]) -> int:
    print(f"\n=== {title} ===")
    passed = 0
    for row in rows:
        if row["pass_fail"] == "PASS":
            passed += 1
        print(
            f"{row['test_id']} | {row['pass_fail']} | {row['test_case']} | "
            f"expected={row['expected']} | observed={row['observed']}"
        )
    print(f"{title} summary: {passed}/{len(rows)} PASS")
    return passed


def main() -> int:
    write_flag = "--write-results" in sys.argv[1:]
    records = load_knowledge_base(DEFAULT_KB_PATH)
    retriever = TfidfRetriever(records)

    print(f"Knowledge base: {len(records)} merged records, {sum(len(r.case_ids) for r in records)} total case IDs")

    core_rows = run_core_tests(records, retriever)
    dev_rows = run_case_set("Dev", load_cases(DEV_PATH), retriever)
    unseen_rows = run_case_set("Unseen", load_cases(UNSEEN_PATH), retriever)

    core_pass = print_section("Core tests", core_rows)
    dev_pass = print_section("Development set (Task 1 synthetic cases)", dev_rows)
    unseen_pass = print_section("Unseen set (no tuning)", unseen_rows)

    all_rows = core_rows + dev_rows + unseen_rows
    if write_flag:
        write_results(all_rows, RESULTS_PATH)
        print(f"\nWrote {RESULTS_PATH.relative_to(ROOT)}")

    print(
        f"\nOverall: core={core_pass}/{len(core_rows)} | "
        f"dev={dev_pass}/{len(dev_rows)} | "
        f"unseen={unseen_pass}/{len(unseen_rows)} (unseen misses do not affect exit code)"
    )

    core_dev_ok = (core_pass == len(core_rows)) and (dev_pass == len(dev_rows))
    return 0 if core_dev_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
