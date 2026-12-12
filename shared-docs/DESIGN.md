# System Design & Architecture (`DESIGN.md`)

## 1. Business Problem (Why This Exists)

Technical consulting teams lose hours every week to three connected problems: (1) looking up exact admin settings and UI screenshots across sprawling support docs, (2) drafting inbox replies that accidentally promise unauthorized refunds, discounts, or dates, and (3) turning messy client calls into estimates without silent scope creep on follow-up calls.

This system fixes the root cause—**unverified guesswork**—by making a single grounded **Knowledge Brain (Task 1)** the shared HTTP source of truth for both inbox replies (Task 2) and project feasibility/scoping (Task 3).

## 2. Chosen Features & Why

- **Task 1 (`task1-knowledge-brain/`):** Polite resumable sitemap crawler (defaulting to a 15-page verification slice), structure-aware HTML chunking preserving tables/prerequisites/screenshot context, Claude Vision UI inspection with explicit uncertainty flags, hybrid ChromaDB/SQLite vector + BM25 search, untrusted-data XML isolation against prompt injection, automatic abstention/escalation on missing evidence, and human resolution feeding versioned retrieval.
- **Task 2 (`task2-inbox-agent/`):** Strict HTTP-only Task 1 client (`AsyncKnowledgeBrainClient`), 56-email dataset (`35` dev / `21` held-out eval), commercial/legal/refund/delivery guardrails, human review UI/CLI with simulated outbound logging, versioned prompt learning gated by regression evals, and the **20-consecutive-unedited-draft autonomy rule** with permanent high-risk locks (`refund_cancellation`, `complaint`, `quote_request`, `project_request`).
- **Task 3 (`task3-meeting-to-scope/`):** Overlapping speaker/timestamp transcript chunking separating explicit asks from inferences, HTTP feasibility checks into Task 1 (`existing_configuration`, `existing_feature_with_limitation`, `potential_custom_development`, `needs_clarification`), Scope of Work with verifiable acceptance criteria, low/likely/high task estimates, client proposals, follow-up comparison strictly against **approved baselines** (`added`, `modified`, `removed`, `potentially_out_of_scope`, `unresolved_conflicts`), and a mandatory human release gate (`HTTP 403` when unapproved).
- **Root Integration & UI (`start.py`, `ui/`):** Single-command multi-service launcher, `X-Request-ID` correlation across services into audit logs, bounded retries with jitter, `Idempotency-Key` duplicate suppression, and a lightweight FastAPI + Jinja2 web UI (`http://127.0.0.1:8000`).

## 3. Deliberately Dropped / Deferred Features & Why

- **No JavaScript/React SPA:** Kept `ui/` in Python (FastAPI + Jinja2) to avoid mixing languages/tooling across tasks and keep demos single-command with zero Node build steps.
- **No Unbounded Full-Site Crawl on Startup:** Ingestion defaults to a bounded slice (`max_pages=15`, `1.5s` delay, `robots.txt` respected) to keep tests fast and avoid hammering upstream docs.
- **No Live SMTP Sending:** Outbound email sending (`inbox_agent/sender.py`) runs in a validated simulation mode logging SHA-256 hashes and redacted recipients so tests cannot email real customers by mistake.
- **No External Cloud Vector/DB Lock-In:** Uses local SQLite (`SQLAlchemy 2.0`) and local ChromaDB/SQLite vectors via `DATABASE_URL`; Postgres requires changing one env variable when ready for multi-worker production.

## 4. Actual Code Architecture

Task 2 and Task 3 never import Task 1 modules (`test_task2_does_not_import_task1_internals`, `test_task3_does_not_import_task1_internals`, and `test_ui_never_imports_task_internals` enforce this). Every cross-service call travels over HTTP with `X-Request-ID` propagation.

```mermaid
flowchart LR
    User["Reviewer / Founder Browser"] -->|HTTP :8000| UI["Web UI (ui/app.py + Jinja2)"]
    UI -->|"X-Request-ID + HTTP :8001"| T1["Task 1: Knowledge Brain (app.main)"]
    UI -->|"X-Request-ID + HTTP :8002"| T2["Task 2: Inbox Agent (inbox_agent.app)"]
    UI -->|"X-Request-ID + HTTP :8003"| T3["Task 3: Meeting-to-Scope (app.api)"]

    T2 -->|"POST /query, POST /escalations"| T1
    T3 -->|"POST /query, GET /health"| T1

    T1 --> DB1[("SQLite + ChromaDB")]
    T2 --> DB2[("SQLite (Reviews, Streaks, Audits)")]
    T3 --> DB3[("SQLite (Versions, Diffs, Audits)")]

    T1 --> Claude["Anthropic Claude API"]
    T2 --> Claude
    T3 --> Claude
```

## 5. Model Choices & Trade-Offs

- **Reasoning & Vision Model:** Anthropic Claude (`claude-sonnet-4-20250514` primary, compared against `claude-3-5-haiku-20241022` in `eval_harness/`). Haiku cuts estimated token spend by roughly 73–75% (`$0.0163` vs `$0.0656` on Task 1; `$1.13` vs `$4.25` on Task 3) at the same rate-table pricing (`$0.80/$4.00` vs `$3.00/$15.00` per 1M tokens), making Haiku viable for triage/chunking while reserving Sonnet for complex diff synthesis and final proposals.
- **Embeddings:** Defaults to `BAAI/bge-small-en-v1.5` (`384` dims) when cached/online, with a deterministic `local-hashing` fallback (`EMBEDDING_PROVIDER=local-hashing`) so offline sandboxes run reliably without HuggingFace network downloads.

## 6. What Breaks & Known Failure Modes

1. **Task 1 Dependency Outage:** When Task 1 is unreachable or times out, Task 2 refuses `approve_as_is` (`HTTP 409`) and flags `knowledge_brain_unavailable`; Task 3 forces every requirement into `needs_clarification` (`requires_expert_verification=True`) instead of guessing.
2. **Namespace Collision Between Task 1 and Task 3 (`app/`):** Both `task1-knowledge-brain/` and `task3-meeting-to-scope/` define top-level `app/` packages. Running pytest across both directories in a single Python process fails unless run separately (`Makefile` / `eval_harness` isolate them).
3. **Offline Deterministic Edge Cases:** Without a live `ANTHROPIC_API_KEY`, Task 2 (`HeuristicEmailClassifier`) still misses 2 of 25 held-out eval cases (`email-refund-08` containing British spelling `"cancelled"` and `email-complaint-06` matching `"service credit"` as `refund_cancellation`).
4. **Windows SQLite File Handles & Subprocess Pipes:** Unclosed SQLAlchemy engines hold temp `.db` locks unless `.dispose()` is called; unread OS `subprocess.PIPE` buffers deadlock under multi-request `uvicorn` load.
5. **Single-Writer SQLite Limit:** SQLite suffices for local demos and single-consultant pilots; concurrent multi-user ingestion + scoping writes should switch `DATABASE_URL` to PostgreSQL.

## 7. Next Steps

1. Run `python -m eval_harness.run_evals --mode live` with a funded `ANTHROPIC_API_KEY` to replace `v1_live_pending` placeholders with measured live Anthropic latency, token usage, and quality scores.
2. Add `"cancelled"` / SLA-escalation disambiguation to Task 2's heuristic classifier fallback (`email-refund-08` and `email-complaint-06`).
3. Rename or package-namespace `task1-knowledge-brain/app` and `task3-meeting-to-scope/app` if consolidating into a single Python environment, and swap `DATABASE_URL` to PostgreSQL before multi-user deployment.
