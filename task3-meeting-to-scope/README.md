# Task 3 — Meeting-to-Scope

Python-only async staged transcript ingestion, Task 1 HTTP feasibility verification, Scope of Work generation, three-point task estimation, client proposal synthesis, follow-up baseline diffing, and human approval gate.

## Structure

- `transcripts/` — Role-played transcripts (`meeting_a_website_improvements.txt`, `meeting_b_ecommerce_workflow.txt`, `meeting_c_website_followup.txt`) + parser/loader
- `app/` — Configuration, SQLite models, Pydantic schemas, `TranscriptChunker`, `ScopeApprovalService`, and FastAPI service (`app/api.py`)
- `agents/` — `ClaudeChunkExtractor`, `ProjectScopeMerger`, `AsyncTask1FeasibilityClient` + `FeasibilityChecker`, `ScopeBuilder`, `TaskEstimator`, `ProposalGenerator`, and `TranscriptToScopePipeline`
- `scope-diff/` — Baseline comparison engine (`scope-diff/engine.py`) classifying `added`, `modified`, `removed`, `potentially_out_of_scope`, and `unresolved_conflicts`
- `tests/` — Pytest suite for chunking, traceability, feasibility, estimation/proposal consistency, baseline diffing, approval gates, and version audit history

## Running Tests

```powershell
python -m pytest task3-meeting-to-scope/tests -v
```
