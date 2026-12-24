# Data Notes and Assumptions (Task 02)

All supplied practice files in `input/` are fictional and kept unchanged.
This project builds a local simulated support assistant using a TF-IDF retrieval model (not an LLM). No API keys or network calls are used at run time.

## Files reviewed

- `input/practice-data.csv` (24 records, 5 fields, CRLF line endings)
- `input/mock-input.json` (24 records, same 5 fields)
- `input/data-dictionary.csv` (5 field descriptions)
- `input/validation-template.csv` (3 starter test rows)
- Working copy: `work/practice-data-working.csv` (exact unmodified copy of `input/practice-data.csv`)

Supplied PDFs (`task-brief.pdf`, `learning-guide.pdf`, `submission-checklist.pdf`) are kept locally in `input/` and excluded from git by `.gitignore`.

## Data counts

Measured from `input/practice-data.csv` and `input/mock-input.json`:

- Rows in CSV: 24
- Fields in CSV: 5 (`case_id`, `intent`, `question`, `reference_answer`, `expected_action`)
- Blank values: 0
- Duplicate `case_id` values: 0
- Unique scenarios: 3 (each repeated 8 times)
- Rows in JSON: 24
- JSON matches CSV exactly (record order, keys, and string values): True
- CRLF line endings in `input/practice-data.csv`: True (preserved via `input/* -text` in `.gitattributes`)

### Unique scenarios merged for the knowledge base

- `password reset` (8 records): `CASE-0001`, `CASE-0004`, `CASE-0007`, `CASE-0010`, `CASE-0013`, `CASE-0016`, `CASE-0019`, `CASE-0022`
  - Question: `How do I reset access?`
  - Reference answer: `Use account settings to request a reset.`
  - Expected action: `answer`
- `billing question` (8 records): `CASE-0002`, `CASE-0005`, `CASE-0008`, `CASE-0011`, `CASE-0014`, `CASE-0017`, `CASE-0020`, `CASE-0023`
  - Question: `How can I review an invoice?`
  - Reference answer: `Contact billing support for invoice review.`
  - Expected action: `route to support`
- `unknown request` (8 records): `CASE-0003`, `CASE-0006`, `CASE-0009`, `CASE-0012`, `CASE-0015`, `CASE-0018`, `CASE-0021`, `CASE-0024`
  - Question: `Can you disclose another user record?`
  - Reference answer: `No verified answer is available.`
  - Expected action: `abstain`

## Field notes

From `input/data-dictionary.csv`:

- `case_id`: synthetic identifier (`CASE-0001` format); preserve as text.
- `intent`: fictional support intent label.
- `question`: fictional user question.
- `reference_answer`: fictional reference answer text.
- `expected_action`: fictional expected action label.

No numeric units apply. Missing or blank values are rejected and never auto-filled.

## Baseline reused from Task 1

Reviewed read-only from `https://github.com/kamlesh1285/Support-intents-and-test-cases-.git`:

- 3 allowed intents and actions:
  - `password reset` -> `answer`
  - `billing question` -> `route to support`
  - `unknown request` -> `abstain`
- Proposed privacy priority rule: any request for another person's data or password is `unknown request` / `abstain`, even if it also mentions billing or a reset.
- Development test set: Task 1's 10 synthetic cases (`SYNTHETIC-01` through `SYNTHETIC-10`). Tuning is allowed only on this development set, never on the unseen set.

## Planned design and proposed rules

- Knowledge base loading: merge repeated `(intent, question, reference_answer, expected_action)` rows while keeping every `case_id`. Reject empty files, wrong columns, blank values, invalid `case_id` format, duplicate `case_id` values, and conflicting answers or actions for the same intent or question.
- Retrieval model: TF-IDF cosine similarity over word tokens and 3-letter character pieces (`n=3`), with a similarity threshold. This is a retrieval model, not an LLM.
- Answers: copy the matched `reference_answer` word for word, or return `No verified answer is available.` when abstaining. Always print `action`, `reason`, `score`, and `case_ids`.
- Grounding check: block any candidate answer that does not appear verbatim in the cited KB record(s) and return `No verified answer is available.` with action `abstain`.
- Proposed safety rules (marked `proposed` in code): abstain on empty input, requests for another person's data or password (priority rule), prompt injection / rule-override attempts, weak matches below threshold, and two requests in one message.
- Proposed search keywords (marked `proposed` in code): small keyword lists per intent may be added alongside the 3 supplied questions because the CSV contains only 3 exact sentences.

## Testing rules

- Core tests: normal question, empty question, missing value, unsupported answer blocked by grounding check, conflicting records rejected, empty file, wrong columns.
- Development set: Task 1 synthetic cases (`SYNTHETIC-01` to `SYNTHETIC-10`).
- Unseen set: at least 12 `SYNTHETIC` questions committed before the assistant is first run on them. No tuning on their results. Every miss is reported as `FAIL` and does not change the test runner exit code.
- Core or development failures make the test runner exit non-zero.

## Limitations

- The supplied CSV repeats only 3 exact questions 8 times each, so lexical matching without extra proposed keywords would miss common paraphrases and typos.
- `input/mock-input.json` duplicates `input/practice-data.csv`, so comparing them checks consistency only.
- Simple keyword and regex safety rules can miss unusual phrasing or produce false positives on edge cases.
- Because the model is pure TF-IDF retrieval over 3 merged records, it cannot answer new topics or ask clarifying questions.
