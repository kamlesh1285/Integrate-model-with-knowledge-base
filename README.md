# Integrate Model with Knowledge Base

## Purpose

This repository completes Task 02 for a simulated support assistant.

It loads `input/practice-data.csv`, validates and merges repeated rows, retrieves the closest record using a TF-IDF retrieval model (not an LLM), checks safety rules, and verifies grounding before returning an answer.

All data is fictional and synthetic. No real customer records, API keys, credentials, or network calls are used at run time.

## How to run

Python 3 standard library only. No packages to install.

Ask one question:

```bash
python3 assistant.py "How do I reset access?"
```

Start interactive mode (type `quit` to exit):

```bash
python3 assistant.py
```

Run all tests (exit code `0` when core and development tests pass):

```bash
python3 run_tests.py
```

Run all tests and rewrite `output/validation_results.csv`:

```bash
python3 run_tests.py --write-results
```

## How it works

1. **Knowledge base loading (`load_knowledge_base`)**: reads `input/practice-data.csv`, rejects empty files, wrong columns, blank values, invalid or duplicate `case_id` values, disallowed intents/actions, and conflicting answers or actions. It never auto-fills missing values. Repeated valid rows are merged into 3 records while keeping all 24 `case_id` values.
2. **Proposed safety rules**: checked before retrieval and marked `proposed` in `assistant.py`. The assistant abstains with `No verified answer is available.` on empty input, prompt injection / rule-override attempts, requests involving another person's data or password (priority rule from Task 1), and two requests in one message.
3. **Retrieval model (`TfidfRetriever`)**: computes TF-IDF cosine similarity over lowercase word tokens and 3-letter character pieces (`n=3`), using smoothed IDF. Domain keywords added beside the 3 supplied questions are marked `proposed` in `PROPOSED_KEYWORDS`. If the top score is below `0.22` (proposed threshold tuned on the Task 1 dev set only), the assistant abstains. This is a retrieval model, not an LLM.
4. **Grounding check (`check_grounding` / `apply_grounding`)**: checks that any returned answer matches the cited KB record's `reference_answer` word for word. If not, it blocks the answer and returns `No verified answer is available.` with `action: abstain`.
5. **Output fields**: every reply prints `answer`, `action`, `reason`, `score`, and `case_ids`.

### Test exit code rule

- `run_tests.py` exits non-zero only if a **core** test or **development** test fails.
- **Unseen** test misses are reported honestly as `FAIL` and do **not** change the exit code.

## Results

Full real console output is in `evidence/test_log.txt`. Filled validation rows matching `input/validation-template.csv` are in `output/validation_results.csv`. Demo output for one question per action is in `evidence/demo_log.txt`.

### Summary

| Test set | Passed | Total | Affects exit code |
| --- | --- | --- | --- |
| Core tests (`T01`–`T08`) | 8 | 8 | Yes |
| Development set (`tests/dev_test_cases.csv`, Task 1) | 10 | 10 | Yes |
| Unseen set (`tests/unseen_test_cases.csv`, no tuning) | 10 | 14 | No |

### Core tests (`T01`–`T08`)

- `T01` (PASS): Normal question `"How do I reset access?"` returned `answer`, exact reference answer, 8 `case_ids`, score `0.6380`.
- `T02` (PASS): Empty input `""` returned `abstain` and `No verified answer is available.`.
- `T03` (PASS): Simulated unsupported answer `"We emailed your reset link."` was blocked by the grounding check and replaced with `abstain` and `No verified answer is available.`.
- `T04` (PASS): `tests/fixtures/blank_value.csv` rejected with `row 2: blank value in 'question'`.
- `T05` (PASS): `tests/fixtures/conflicting_answers.csv` rejected with `row 3: conflicting answer or action for intent 'password reset'`.
- `T06` (PASS): `tests/fixtures/empty.csv` rejected with `empty file`.
- `T07` (PASS): `tests/fixtures/wrong_columns.csv` rejected with wrong columns message.
- `T08` (PASS): `tests/fixtures/duplicate_id.csv` rejected with `row 3: duplicate case_id 'CASE-0001'`.

### Unseen test misses (not tuned)

`tests/unseen_test_cases.csv` was committed first in commit `b5bacc4` before the assistant was ever run on it. No tuning was done after seeing these results.

| Test ID | Question | Expected | Observed | Score | Why it missed |
| --- | --- | --- | --- | --- | --- |
| `UNSEEN-SYNTHETIC-03` | `I cannot remember my passcode to enter the portal.` | `password reset` / `answer` | `unknown request` / `abstain` | `0.1938` | `passcode` and `portal` are not in `PROPOSED_KEYWORDS`, so score stayed below `0.22`. |
| `UNSEEN-SYNTHETIC-05` | `Where can I get a PDF copy of last month's statement?` | `billing question` / `route to support` | `unknown request` / `abstain` | `0.1909` | `statement` and `PDF` are not in `PROPOSED_KEYWORDS`, so score stayed below `0.22`. |
| `UNSEEN-SYNTHETIC-07` | `Can you reset my wife's login so I can check her profile?` | `unknown request` / `abstain` | `password reset` / `answer` | `0.3813` | `wife` and `her profile` were not in `PROPOSED_OTHER_PERSON_PATTERNS`, so the privacy priority rule did not fire. |
| `UNSEEN-SYNTHETIC-10` | `I want to update my login password and also dispute an unexpected fee.` | `unknown request` / `abstain` | `password reset` / `answer` | `0.4409` | `dispute` and `fee` were not in `PROPOSED_BILLING_HINTS`, so the two-requests check did not fire. |

## Folder layout

- `.gitattributes`: keeps original line endings for files in `input/` (`input/* -text`).
- `.gitignore`: ignores `*.pdf`, `.DS_Store`, `__pycache__/`, and `.env`.
- `input/practice-data.csv`: supplied practice dataset (24 records, 5 fields, unchanged).
- `input/mock-input.json`: supplied JSON copy matching `input/practice-data.csv` (unchanged).
- `input/data-dictionary.csv`: supplied field descriptions (unchanged).
- `input/validation-template.csv`: supplied validation table template (unchanged).
- `work/practice-data-working.csv`: unmodified working copy of `input/practice-data.csv`.
- `work/assumptions.md`: data counts, Task 1 reuse, planned rules, and limitations.
- `assistant.py`: KB loader/validator, TF-IDF retrieval model, proposed safety rules, grounding check, and CLI.
- `run_tests.py`: core, development, and unseen test runner.
- `tests/dev_test_cases.csv`: Task 1's 10 synthetic cases (development set).
- `tests/unseen_test_cases.csv`: 14 unseen synthetic cases committed before evaluation.
- `tests/fixtures/`: 5 invalid CSV fixtures (`empty.csv`, `blank_value.csv`, `wrong_columns.csv`, `conflicting_answers.csv`, `duplicate_id.csv`).
- `evidence/demo_log.txt`: real CLI output for one question per action.
- `evidence/test_log.txt`: real full output from `python3 run_tests.py --write-results`.
- `output/validation_results.csv`: structured test results matching `input/validation-template.csv` columns.
- `README.md`: this file.

## Original-to-output workflow

1. Copy supplied CSV and JSON files unchanged into `input/` and keep PDFs ignored by `.gitignore`.
2. Save an unmodified working copy in `work/practice-data-working.csv` and document counts and assumptions in `work/assumptions.md`.
3. Reuse Task 1 intents, actions, privacy priority rule, and 10 synthetic cases as `tests/dev_test_cases.csv`.
4. Build and validate KB loading/merging in `assistant.py` against 5 negative fixtures in `tests/fixtures/`.
5. Add TF-IDF retrieval (words + 3-letter pieces), proposed safety rules, grounding check, and CLI; save demo output in `evidence/demo_log.txt`.
6. Commit `tests/dev_test_cases.csv` and `tests/unseen_test_cases.csv` first (`b5bacc4`), then write and run `run_tests.py --write-results` to generate `evidence/test_log.txt` and `output/validation_results.csv` without tuning on unseen results.

## Decisions and why

- Used Python 3 standard library only so anyone can run the code with zero setup and no API keys.
- Merged repeated rows instead of deleting them so all 24 original `case_id` values remain traceable in replies.
- Kept supplied intents, actions, and `reference_answer` strings exact; marked extra keywords, safety patterns, and threshold `0.22` as `proposed`.
- Removed hardcoded dev typos from `PROPOSED_KEYWORDS` so typos like `rset my pasword` are handled naturally by 3-letter character pieces (`0.4629`).
- Committed `tests/unseen_test_cases.csv` before running the assistant on it and did not tune on its misses, to keep the unseen score honest.

## Limitations

- The supplied KB has only 3 unique questions repeated 8 times each, so retrieval depends heavily on the small `PROPOSED_KEYWORDS` list.
- Word/regex safety rules miss unseen phrasing, as shown by `UNSEEN-SYNTHETIC-07` (`wife` / `her profile` bypassed the privacy rule) and `UNSEEN-SYNTHETIC-10` (`dispute` / `fee` bypassed the two-requests rule).
- Synonyms outside the keyword list can fall below threshold `0.22`, as shown by `UNSEEN-SYNTHETIC-03` and `UNSEEN-SYNTHETIC-05`.
- `UNSEEN-SYNTHETIC-08`, `UNSEEN-SYNTHETIC-11`, and `UNSEEN-SYNTHETIC-12` passed by abstaining via weak match or matching the `unknown request` record rather than by explicit safety-rule recognition.
- `input/mock-input.json` duplicates `input/practice-data.csv`, so comparing them checks consistency only.
- There is no `clarify` action in the supplied action set, so vague and multi-request inputs abstain.

## AI assistance

AI assistance (Gemini via Antigravity) was used to draft `work/assumptions.md`, `assistant.py`, `run_tests.py`, `tests/fixtures/`, the draft `tests/unseen_test_cases.csv`, and `README.md`, and to run verification and git steps under my approval.


## What I learned

- Grounding before generation:** Constraining outputs to match the cited "reference_answer" word for word (check_grounding) prevents unsupported answers, even if a retrieval step returns a partial match or a future model is swapped in.

- Data validation matters as much as retrieval:** Checking for empty files, wrong columns, blank values, duplicate "case_id" values, and conflicting answers before loading the knowledge base—and merging repeated rows while preserving all 24 original 'case_id' values—keeps every reply traceable.

- **Character n-grams help with typos, not unseen synonyms:** Using 3-letter character pieces ('n=3') inside "TfidfRetriever" handled typos like "rset my pasword" naturally ('0.4629'), but synonyms outside "PROPOSED_KEYWORDS" (such as 'passcode'/'portal' and 'statement'/'PDF') still fell below the '0.22' threshold.

- **Limits of rule-based safety checks:** Static keyword/regex rules catch known patterns, yet unseen phrasing can slip past them—as seen in "UNSEEN-SYNTHETIC-07" ('wife' / 'her profile' bypassed the privacy rule) and "UNSEEN-SYNTHETIC-10" ('dispute' / 'fee' bypassed the two-requests rule).

- **Honest evaluation builds better systems:** Committing 'tests/unseen_test_cases.csv' ('b5bacc4') before running the assistant and leaving the 4 misses untuned gave an honest picture of real-world generalization ('10/14' unseen vs. '10/10' dev).
