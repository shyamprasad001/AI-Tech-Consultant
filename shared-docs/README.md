# AI Tech Consultant Capstone

An integrated three-service Python platform (plus web UI) that answers product questions with verified citations, drafts safe customer inbox replies under human review, and converts client meeting transcripts into baseline-tracked Scopes of Work and proposals.

## Repository Layout

| Folder | Role | Default Port |
|---|---|---|
| `task1-knowledge-brain/` | Product knowledge crawler, hybrid RAG, vision captions, escalations | `8001` |
| `task2-inbox-agent/` | Email triage, policy guardrails, 20-draft streak, feedback versions | `8002` |
| `task3-meeting-to-scope/` | Transcript extraction, Task 1 feasibility, SOW/estimates, baseline diff | `8003` |
| `ui/` | Pure-Python FastAPI + Jinja2 web UI across all three workflows | `8000` |
| `eval_harness/` | Frozen datasets (`22`/`25`/`22` cases), model comparison & telemetry CSV | CLI |
| `tests/` | Cross-task HTTP integration, UI smoke, and eval harness tests | pytest |
| `shared-docs/` | Architecture, evaluation metrics, and AI engineering log | Docs |

## Prerequisites & Setup

- **Python 3.11+** (tested on Python 3.13.14 on Windows) with `fastapi`, `uvicorn`, `httpx`, `pydantic-settings`, `sqlalchemy`, `chromadb`, `beautifulsoup4`, `jinja2`, `python-multipart`, and `pytest`.
- Copy `.env.example` to `.env` and add your Anthropic key (never commit `.env`):
  ```powershell
  Copy-Item .env.example .env
  ```
- Optional offline embeddings: set `EMBEDDING_PROVIDER=local-hashing` in `.env` when running without outbound model downloads; leave `sentence-transformers` (`BAAI/bge-small-en-v1.5`) when network/cache is available.

## Start the Application (One Command)

```powershell
python start.py
```

Open **`http://127.0.0.1:8000`** for the UI (or use `python start.py --exit-after-health` to verify `/health` on `8000`–`8003` and exit).

## Run Tests & Evaluations

> Note: Run Task 1 and Task 3 pytest suites in separate invocations because both define a top-level `app` package.

```powershell
python -m pytest task1-knowledge-brain/tests -v
python -m pytest task2-inbox-agent/tests -v
python -m pytest task3-meeting-to-scope/tests -v
python -m pytest tests -v
python -m eval_harness.run_evals --include-live-pending
```

Further reading: [DESIGN.md](./DESIGN.md) · [EVALS.md](./EVALS.md) · [AI_LOG.md](./AI_LOG.md)
