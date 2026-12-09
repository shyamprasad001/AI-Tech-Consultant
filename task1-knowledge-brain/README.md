# Task 1 — Knowledge Brain

Grounded product knowledge brain API foundation built with FastAPI, Pydantic v2, and SQLAlchemy 2.0 (SQLite default).

## Local Startup

From the repository root (`d:\BusinessLabs`):

```powershell
python start.py
```

Or directly from `task1-knowledge-brain/`:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8001
```

## Implemented Endpoints (Prompt #1 Contract)

- `GET /health` — Service and database connectivity check
- `POST /query` — Grounded Q&A contract (returns explicit insufficient-evidence stub until retrieval pipeline is built)
- `POST /ingestion/run` — Queues an ingestion run record in the database (crawler deferred)
- `GET /ingestion/status` — Retrieves queued/recent ingestion run statuses
- `POST /escalations` — Creates a human escalation record
- `POST /escalations/{escalation_id}/resolve` — Resolves an open escalation record

## Running Tests

```powershell
python -m pytest task1-knowledge-brain/tests
```
