# Task 2 — Inbox Agent

Python-only async customer inbox triage, human review workflow, simulated outbound sender, 20-consecutive-unedited-draft autonomy rule, and versioned feedback learning.

## Key Modules

- `inbox_agent/dataset.py` — 56 labeled customer emails across 7 categories (`dev` and held-out `eval` splits)
- `inbox_agent/knowledge_client.py` — Async HTTP client calling Task 1 (`GET /health`, `POST /query`, `POST /escalations`)
- `inbox_agent/guardrails.py` — Policy/commercial guardrails and untrusted email sanitization
- `inbox_agent/pipeline.py` — Async Claude intake classification and grounded drafting
- `inbox_agent/autonomy.py` — 20-consecutive-unedited-draft streak tracker and high-risk category locks
- `inbox_agent/feedback.py` — Versioned prompt instructions, recurring correction analysis, regression eval gate, and rollback
- `inbox_agent/sender.py` — Controlled simulated outbound sender with link validation and duplicate-send lock
- `inbox_agent/review_service.py` — End-to-end review lifecycle & audit trail
- `inbox_agent/app.py` — FastAPI REST service (`uvicorn inbox_agent.app:app --port 8002`)
- `inbox_agent/review_cli.py` — Pure-Python CLI review & autonomy tool

## Running Tests

```powershell
python -m pytest task2-inbox-agent/tests -v
```
