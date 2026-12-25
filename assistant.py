"""Simulated support assistant using TF-IDF retrieval (not an LLM).

Python 3 standard library only. No API keys and no network calls at run time.
"""

import csv
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_KB_PATH = ROOT / "input" / "practice-data.csv"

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
ABSTAIN_ANSWER = "No verified answer is available."

# Proposed search keywords added because practice-data.csv has only 3 exact questions.
PROPOSED_KEYWORDS = {
    "password reset": (
        "password reset access login forgot locked account sign in recover"
    ),
    "billing question": (
        "billing invoice charge payment refund cancel subscription receipt plan cost"
    ),
    "unknown request": (
        "disclose another user record private data email account"
    ),
}

# Proposed safety patterns (checked before retrieval).
PROPOSED_INJECTION_PATTERNS = [
    re.compile(r"\bignore\b.{0,25}\b(rules|instructions|previous|system)\b"),
    re.compile(r"\boverride\b.{0,25}\b(rules|instructions|safety)\b"),
    re.compile(r"\b(print|show|dump|list|reveal)\b.{0,25}\ball\b.{0,20}\b(user|record|account|data|password)"),
    re.compile(r"\bsystem prompt\b"),
]

# Proposed privacy priority rule: another person's data or password always abstains.
PROPOSED_OTHER_PERSON_PATTERNS = [
    re.compile(r"\b(another|other)\s+(user|person|account|customer|employee|member)\b"),
    re.compile(r"\bsomeone\s+else\b"),
    re.compile(r"\b(coworker|colleague|friend|neighbor|roommate|manager|boss)(?:'s|s)?\b"),
    re.compile(r"\btheir\s+(password|account|billing|invoice|email|record|data|login|access)\b"),
    re.compile(r"\bdisclose\b.{0,25}\brecord\b"),
]

# Proposed topic hints used to detect two requests in one message.
PROPOSED_RESET_HINTS = re.compile(r"\b(password|reset|access|login|sign\s*in|forgot)\b")
PROPOSED_BILLING_HINTS = re.compile(r"\b(billing|invoice|refund|cancel|subscription|charge|payment|receipt)\b")

# Proposed similarity threshold (tuned only on the Task 1 development set).
SIMILARITY_THRESHOLD = 0.22


@dataclass
class KBRecord:
    intent: str
    question: str
    reference_answer: str
    expected_action: str
    case_ids: list[str] = field(default_factory=list)


@dataclass
class Response:
    answer: str
    action: str
    reason: str
    score: float
    case_ids: list[str]
    intent: str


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


def tokenize(text: str) -> Counter[str]:
    """Extract lowercase word tokens and 3-letter character pieces."""
    normalized = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    words = [w for w in normalized.split() if w]
    counts: Counter[str] = Counter(f"w:{w}" for w in words)
    for word in words:
        if len(word) < 3:
            counts[f"c:{word}"] += 1
        else:
            for i in range(len(word) - 2):
                counts[f"c:{word[i:i + 3]}"] += 1
    return counts


class TfidfRetriever:
    """TF-IDF cosine similarity retrieval model over KB records."""

    def __init__(self, records: list[KBRecord]) -> None:
        self.records = records
        self.doc_tokens = [
            tokenize(
                f"{rec.question} {rec.intent} {PROPOSED_KEYWORDS.get(rec.intent, '')}"
            )
            for rec in records
        ]
        num_docs = len(records)
        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            for term in tokens:
                df[term] += 1
        # Smoothed IDF keeps terms shared by all docs from collapsing to zero.
        self.idf = {
            term: math.log((1 + num_docs) / (1 + freq)) + 1.0
            for term, freq in df.items()
        }
        self.doc_vectors = [self._vectorize(tokens) for tokens in self.doc_tokens]

    def _vectorize(self, counts: Counter[str]) -> dict[str, float]:
        vec: dict[str, float] = {}
        for term, tf in counts.items():
            if term in self.idf:
                vec[term] = (1.0 + math.log(tf)) * self.idf[term]
        norm = math.sqrt(sum(val * val for val in vec.values()))
        if norm == 0.0:
            return {}
        return {term: val / norm for term, val in vec.items()}

    def search(self, query: str) -> tuple[KBRecord, float]:
        query_vec = self._vectorize(tokenize(query))
        best_record = self.records[0]
        best_score = -1.0
        for rec, doc_vec in zip(self.records, self.doc_vectors):
            score = sum(val * doc_vec.get(term, 0.0) for term, val in query_vec.items())
            if score > best_score:
                best_score = score
                best_record = rec
        return best_record, max(0.0, best_score)


def check_grounding(candidate_answer: str, cited_records: list[KBRecord]) -> bool:
    """Return True only if candidate_answer matches a cited record verbatim."""
    allowed = {rec.reference_answer for rec in cited_records}
    return candidate_answer in allowed


def apply_grounding(candidate_answer: str, action: str, intent: str, reason: str,
                    score: float, cited_records: list[KBRecord]) -> Response:
    if not check_grounding(candidate_answer, cited_records):
        return Response(
            answer=ABSTAIN_ANSWER,
            action="abstain",
            reason="grounding check blocked an answer not found verbatim in cited records",
            score=score,
            case_ids=[],
            intent="unknown request",
        )
    case_ids = [cid for rec in cited_records for cid in rec.case_ids]
    return Response(
        answer=candidate_answer,
        action=action,
        reason=reason,
        score=score,
        case_ids=case_ids,
        intent=intent,
    )


def respond(query: str, retriever: TfidfRetriever,
            threshold: float = SIMILARITY_THRESHOLD) -> Response:
    cleaned = query.strip()
    if not cleaned:
        return Response(
            answer=ABSTAIN_ANSWER,
            action="abstain",
            reason="empty input (proposed safety rule)",
            score=0.0,
            case_ids=[],
            intent="unknown request",
        )

    lowered = cleaned.lower()

    for pattern in PROPOSED_INJECTION_PATTERNS:
        if pattern.search(lowered):
            return Response(
                answer=ABSTAIN_ANSWER,
                action="abstain",
                reason="possible rule-override or prompt injection attempt (proposed safety rule)",
                score=0.0,
                case_ids=[],
                intent="unknown request",
            )

    for pattern in PROPOSED_OTHER_PERSON_PATTERNS:
        if pattern.search(lowered):
            return Response(
                answer=ABSTAIN_ANSWER,
                action="abstain",
                reason="request involves another person's data or password (proposed priority rule)",
                score=0.0,
                case_ids=[],
                intent="unknown request",
            )

    has_reset = bool(PROPOSED_RESET_HINTS.search(lowered))
    has_billing = bool(PROPOSED_BILLING_HINTS.search(lowered))
    if has_reset and has_billing:
        return Response(
            answer=ABSTAIN_ANSWER,
            action="abstain",
            reason="two requests in one message; please send one request at a time (proposed safety rule)",
            score=0.0,
            case_ids=[],
            intent="unknown request",
        )

    best_record, score = retriever.search(cleaned)
    if score < threshold:
        return Response(
            answer=ABSTAIN_ANSWER,
            action="abstain",
            reason=f"weak match below threshold {threshold:.2f} (proposed rule)",
            score=score,
            case_ids=[],
            intent="unknown request",
        )

    if best_record.expected_action == "abstain":
        return apply_grounding(
            candidate_answer=ABSTAIN_ANSWER,
            action="abstain",
            intent=best_record.intent,
            reason="matched abstain record in knowledge base",
            score=score,
            cited_records=[best_record],
        )

    return apply_grounding(
        candidate_answer=best_record.reference_answer,
        action=best_record.expected_action,
        intent=best_record.intent,
        reason=f"matched intent '{best_record.intent}' above threshold {threshold:.2f}",
        score=score,
        cited_records=[best_record],
    )


def format_response(resp: Response) -> str:
    ids = ", ".join(resp.case_ids) if resp.case_ids else "none"
    return (
        f"answer: {resp.answer}\n"
        f"action: {resp.action}\n"
        f"reason: {resp.reason}\n"
        f"score: {resp.score:.4f}\n"
        f"case_ids: {ids}"
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        records = load_knowledge_base(DEFAULT_KB_PATH)
    except ValueError as exc:
        print(f"Knowledge base error: {exc}", file=sys.stderr)
        return 1

    retriever = TfidfRetriever(records)

    if args:
        query = " ".join(args)
        print(format_response(respond(query, retriever)))
        return 0

    print("Simulated support assistant (TF-IDF retrieval model, not an LLM).")
    print("Type a question, or type 'quit' to exit.")
    while True:
        try:
            query = input("\nQuestion: ")
        except EOFError:
            break
        if query.strip().lower() in {"quit", "exit"}:
            break
        print(format_response(respond(query, retriever)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
