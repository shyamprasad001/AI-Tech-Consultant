# AI Tech Consultant Capstone

Integrated three-part AI Tech Consultant platform with HTTP-only cross-task boundaries, `X-Request-ID` correlation, bounded retries, idempotency keys, and structured audit logs.

## Repository Layout

- `task1-knowledge-brain/` — Grounded multimodal product knowledge brain API (`http://127.0.0.1:8001`)
- `task2-inbox-agent/` — Python-only async inbox triage, review workflow, simulated sender, and 20-draft autonomy API (`http://127.0.0.1:8002`)
- `task3-meeting-to-scope/` — Python-only async meeting-to-scope, Task 1 feasibility, SOW/estimates/proposal, baseline diff, and approval API (`http://127.0.0.1:8003`)
- `ui/` — Pure-Python FastAPI + Jinja2 Web UI for Knowledge Brain, Inbox Review, and Scope & Proposal Builder (`http://127.0.0.1:8000`)
- `tests/` — Cross-task end-to-end HTTP integration & UI smoke tests
- `shared-docs/` — Architecture design, evaluation plan, and AI engineering log

## Quick Start (All Services)

1. Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` (never commit `.env`):
   ```powershell
   Copy-Item .env.example .env
   ```
2. Start Task 1, Task 2, Task 3, and the Web UI together with one command:
   ```powershell
   python start.py
   ```
   Open the UI at `http://127.0.0.1:8000` (or start only the UI with `python start.py --service ui`).
3. Verify all `/health` endpoints:
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8000/health
   Invoke-RestMethod http://127.0.0.1:8001/health
   Invoke-RestMethod http://127.0.0.1:8002/health
   Invoke-RestMethod http://127.0.0.1:8003/health
   ```

## Running Tests

- Full unit + end-to-end integration suites:
  ```powershell
  python -m pytest task1-knowledge-brain/tests -v
  python -m pytest task2-inbox-agent/tests -v
  python -m pytest task3-meeting-to-scope/tests -v
  python -m pytest tests -v
  ```

## Documentation

See [`shared-docs/README.md`](shared-docs/README.md) and [`shared-docs/DESIGN.md`](shared-docs/DESIGN.md).
