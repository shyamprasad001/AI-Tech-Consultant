# AI Engineering Log (`AI_LOG.md`)

Concise record of key Antigravity prompts and real cases where AI-generated code or behavior was rejected and corrected during verification.

## 1. Five Most Useful Antigravity Prompts

1. **Prompt #1 — Strictly Scoped Foundation & Typed Contracts:** Established clean top-level task boundaries (`task1-knowledge-brain/`, `task2-inbox-agent/`, `task3-meeting-to-scope/`, `shared-docs/`), SQLite + SQLAlchemy defaults, `.env.example`, and Pydantic schemas without prematurely writing the crawler, RAG, or UI.
2. **Prompts #2–#5 — Politeness, Context-Preserving Chunking & Escalation Feedback Loop (Task 1):** Built the 15-page resumable crawler (`robots.txt`, backoff, manifest diffing), HTML noise stripping linking screenshots to surrounding headings, hybrid Chroma/SQLite retrieval with XML untrusted-data framing, and human escalation resolution publishing back into retrieval.
3. **Prompts #6–#10 — Guardrails, 20-Draft Autonomy Rule & Approved-Baseline Diffing (Tasks 2–3):** Enforced HTTP-only Task 1 dependencies, 56-email dev/eval separation, commercial/legal reply locks, 20-consecutive-unedited-draft streak resets, and Task 3 follow-up diffing against **approved baselines** (`HTTP 403` release gate).
4. **Prompt #11 — Cross-Task Observability & Multi-Process Fault Testing:** Added `start.py`, `X-Request-ID` propagation into audit tables across all three services, idempotency headers, bounded retries, and real multi-process TCP integration tests including Task 1 downtime injection.
5. **Prompts #12–#13 — Pure-Python UI & Reproducible Multi-Model Evaluation:** Added a dependency-light FastAPI + Jinja2 web UI (`ui/`) plus frozen `>=20`-case suites (`eval_harness/`) tracking quality, `p50`/`p95` latency, transparent USD costs, `pending` live states, and retained failures.

## 2. Real Rejected / Overridden AI Work

1. **Rejected `subprocess.PIPE` in Multi-Process Integration Tests (`tests/test_end_to_end_integration.py`):**
   - **What happened:** The initial integration test harness captured child `uvicorn` stdout/stderr via `subprocess.PIPE` without draining streams. Under multi-request load (Task 3 Meeting C follow-up diffs), Windows filled the OS pipe buffer and deadlocked the server into a 60-second `ReadTimeout`.
   - **Override:** Replaced pipes with temporary log files (`tempfile.TemporaryFile`) and `--log-level warning`, dropping full cross-task TCP test runtime to ~28.5s.
2. **Overrode Shadowed Root `evaluation/` Package & Unsafe Jinja2 `dict.items` Lookup (`eval_harness/`, `ui/templates/scope.html`):**
   - **What happened:** Placing the unified runner in root `evaluation/` collided with `task1-knowledge-brain/evaluation/` (`ModuleNotFoundError: No module named 'evaluation.metrics'`). Separately, `ui/templates/scope.html` used `cr.items` and `feas.items`, which resolved to Python's `dict.items()` method and crashed `GET /scope` with `TypeError`.
   - **Override:** Moved the shared runner into `eval_harness/`, added `engine.dispose()` to prevent Windows SQLite `WinError 32` cleanup locks, switched template lookups to `.get('items', [])` and `SourcePassageRef` fields (`timestamp_start`, `quote`), and fixed Task 1's eval stub so timeout triggers inspected only `<user_question>` rather than seeded chunks.
