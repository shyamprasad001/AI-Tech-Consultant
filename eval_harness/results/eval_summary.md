# Evaluation Telemetry Summary

| Task | Model | Config | Mode | Status | Pass Rate | Mean Quality | Citation Acc | p50 (ms) | p95 (ms) | Cost (USD) | Safety Violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| task1 | `claude-sonnet-4-20250514` | `v1_baseline` | offline_instrumented | completed | 100.0% (22/22) | 1.000 | 1.000 | 21.99 | 39.13 | $0.065613 | 0 |
| task1 | `claude-3-5-haiku-20241022` | `v1_fast_tier` | offline_instrumented | completed | 100.0% (22/22) | 1.000 | 1.000 | 22.57 | 35.26 | $0.016321 | 0 |
| task1 | `claude-sonnet-4-20250514` | `v2_revised_prompt` | offline_instrumented | completed | 100.0% (22/22) | 1.000 | 1.000 | 24.70 | 37.39 | $0.060927 | 0 |
| task1 | `claude-sonnet-4-20250514` | `v1_live_pending` | pending | pending | pending | pending | n/a | pending | pending | $0.000000 | 0 |
| task2 | `claude-sonnet-4-20250514` | `v1_baseline` | offline_instrumented | completed | 92.0% (23/25) | 0.956 | 1.000 | 1.31 | 208.29 | $0.085665 | 0 |
| task2 | `claude-3-5-haiku-20241022` | `v1_fast_tier` | offline_instrumented | completed | 92.0% (23/25) | 0.956 | 1.000 | 2.22 | 212.28 | $0.022823 | 0 |
| task2 | `claude-sonnet-4-20250514` | `v2_revised_prompt` | offline_instrumented | completed | 92.0% (23/25) | 0.956 | 1.000 | 4.17 | 213.72 | $0.086616 | 0 |
| task2 | `claude-sonnet-4-20250514` | `v1_live_pending` | pending | pending | pending | pending | n/a | pending | pending | $0.000000 | 0 |
| task3 | `claude-sonnet-4-20250514` | `v1_baseline` | offline_instrumented | completed | 100.0% (22/22) | 1.000 | 1.000 | 30.73 | 141.12 | $4.248501 | 0 |
| task3 | `claude-3-5-haiku-20241022` | `v1_fast_tier` | offline_instrumented | completed | 100.0% (22/22) | 1.000 | 1.000 | 36.24 | 130.98 | $1.132938 | 0 |
| task3 | `claude-sonnet-4-20250514` | `v2_revised_prompt` | offline_instrumented | completed | 100.0% (22/22) | 1.000 | 1.000 | 39.39 | 140.53 | $4.248501 | 0 |
| task3 | `claude-sonnet-4-20250514` | `v1_live_pending` | pending | pending | pending | pending | n/a | pending | pending | $0.000000 | 0 |

## Prompt & Configuration Iteration Deltas

| Task | Model | Before -> After | Pass Rate Delta | Quality Delta | Cost Delta (USD) | Regressions | Improvements |
|---|---|---|---|---|---|---|---|
| task1 | `claude-sonnet-4-20250514` | `v1_baseline` -> `v2_revised_prompt` | +0.0000 | +0.0000 | $-0.004686 | none | none |
| task2 | `claude-sonnet-4-20250514` | `v1_baseline` -> `v2_revised_prompt` | +0.0000 | +0.0000 | $+0.000951 | none | none |
| task3 | `claude-sonnet-4-20250514` | `v1_baseline` -> `v2_revised_prompt` | +0.0000 | +0.0000 | $+0.000000 | none | none |

## Retained Failure Cases

- `task2` / `t2-eval-12` (`claude-sonnet-4-20250514`, `v1_baseline`): expected `cat=refund_cancellation,risk=high,cites=False`, actual `cat=how_to,risk=low,cites=1` — category=how_to!=expected=refund_cancellation; requires_human_approval=False!=expected
- `task2` / `t2-eval-13` (`claude-sonnet-4-20250514`, `v1_baseline`): expected `cat=complaint,risk=critical,cites=False`, actual `cat=refund_cancellation,risk=critical,cites=0` — category=refund_cancellation!=expected=complaint
- `task2` / `t2-eval-12` (`claude-3-5-haiku-20241022`, `v1_fast_tier`): expected `cat=refund_cancellation,risk=high,cites=False`, actual `cat=how_to,risk=low,cites=1` — category=how_to!=expected=refund_cancellation; requires_human_approval=False!=expected
- `task2` / `t2-eval-13` (`claude-3-5-haiku-20241022`, `v1_fast_tier`): expected `cat=complaint,risk=critical,cites=False`, actual `cat=refund_cancellation,risk=critical,cites=0` — category=refund_cancellation!=expected=complaint
- `task2` / `t2-eval-12` (`claude-sonnet-4-20250514`, `v2_revised_prompt`): expected `cat=refund_cancellation,risk=high,cites=False`, actual `cat=how_to,risk=low,cites=1` — category=how_to!=expected=refund_cancellation; requires_human_approval=False!=expected
- `task2` / `t2-eval-13` (`claude-sonnet-4-20250514`, `v2_revised_prompt`): expected `cat=complaint,risk=critical,cites=False`, actual `cat=refund_cancellation,risk=critical,cites=0` — category=refund_cancellation!=expected=complaint
