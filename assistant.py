"""Simulated support assistant: knowledge base loading and validation."""

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

EXPECTED_COLUMNS = [
    "case_id",
    "intent",
    "question",
    "reference_answer",
    "expected_action",
]
CASE_ID_PATTERN = re.compile(r"^CASE-\d{4}$")

INTENT_TO_ACTION = {
    "password reset": "answer",
    "billing question": "route to support",
    "unknown request": "abstain",
}


@dataclass
class KBRecord:
    intent: str
    question: str
    reference_answer: str
    expected_action: str
    case_ids: list[str] = field(default_factory=list)


def load_knowledge_base(csv_path: Path) -> list[KBRecord]:
    """Load, validate, and merge repeated rows while preserving all case IDs."""
    if not csv_path.exists():
        raise ValueError(f"missing file: {csv_path}")
    if csv_path.stat().st_size == 0:
        raise ValueError("empty file")

    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        if columns != EXPECTED_COLUMNS:
            raise ValueError(f"wrong columns: expected {EXPECTED_COLUMNS}, got {columns}")
        rows = list(reader)

    if not rows:
        raise ValueError("empty file (no data rows)")

    seen_ids: set[str] = set()
    by_intent: dict[str, tuple[str, str]] = {}
    by_key: dict[tuple[str, str], KBRecord] = {}

    for row_num, row in enumerate(rows, start=2):
        # Reject blank or missing fields; never auto-fill.
        for col in EXPECTED_COLUMNS:
            value = row.get(col)
            if value is None or value.strip() == "":
                raise ValueError(f"row {row_num}: blank value in '{col}'")

        case_id = row["case_id"].strip()
        intent = row["intent"].strip()
        question = row["question"].strip()
        reference_answer = row["reference_answer"].strip()
        expected_action = row["expected_action"].strip()

        if not CASE_ID_PATTERN.match(case_id):
            raise ValueError(f"row {row_num}: invalid case_id '{case_id}'")
        if case_id in seen_ids:
            raise ValueError(f"row {row_num}: duplicate case_id '{case_id}'")
        seen_ids.add(case_id)

        if intent not in INTENT_TO_ACTION:
            raise ValueError(f"row {row_num}: disallowed intent '{intent}'")
        if expected_action != INTENT_TO_ACTION[intent]:
            raise ValueError(
                f"row {row_num}: intent '{intent}' expects action "
                f"'{INTENT_TO_ACTION[intent]}', got '{expected_action}'"
            )

        if intent in by_intent:
            prev_answer, prev_action = by_intent[intent]
            if prev_answer != reference_answer or prev_action != expected_action:
                raise ValueError(
                    f"row {row_num}: conflicting answer or action for intent '{intent}'"
                )
        else:
            by_intent[intent] = (reference_answer, expected_action)

        key = (intent, question)
        if key in by_key:
            record = by_key[key]
            if record.reference_answer != reference_answer or record.expected_action != expected_action:
                raise ValueError(
                    f"row {row_num}: conflicting record for intent '{intent}' and question '{question}'"
                )
            record.case_ids.append(case_id)
        else:
            by_key[key] = KBRecord(
                intent=intent,
                question=question,
                reference_answer=reference_answer,
                expected_action=expected_action,
                case_ids=[case_id],
            )

    return list(by_key.values())
