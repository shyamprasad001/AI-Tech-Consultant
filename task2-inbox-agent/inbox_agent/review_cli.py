"""Pure-Python CLI workflow for inspecting drafts, applying review actions, and checking streaks."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

TASK2_ROOT = Path(__file__).resolve().parents[1]
if str(TASK2_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK2_ROOT))

from inbox_agent.autonomy import AutonomyPolicyEngine  # noqa: E402
from inbox_agent.config import get_settings  # noqa: E402
from inbox_agent.database import Task2SessionLocal, init_task2_db  # noqa: E402
from inbox_agent.dataset import get_dev_emails  # noqa: E402
from inbox_agent.pipeline import InboxAgentPipeline  # noqa: E402
from inbox_agent.review_service import InboxReviewService, to_review_response  # noqa: E402
from inbox_agent.schemas import (  # noqa: E402
    ApprovalOutcome,
    CorrectionReason,
    ReviewActionRequest,
    ReviewActionType,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Task 2 Inbox Agent pure-Python review & autonomy CLI.",
    )
    parser.add_argument("--ingest-sample", type=int, default=0, help="Ingest N dev emails.")
    parser.add_argument("--list-pending", action="store_true", help="List pending reviews.")
    parser.add_argument("--inspect", default=None, help="Inspect a review_id in detail.")
    parser.add_argument("--approve", default=None, help="Approve and simulated-send review_id.")
    parser.add_argument("--escalate", default=None, help="Escalate review_id to an expert.")
    parser.add_argument("--reviewer", default="cli-reviewer@example.com")
    parser.add_argument("--reason", default="other", choices=[r.value for r in CorrectionReason])
    parser.add_argument("--autonomy-status", action="store_true", help="Show 20-draft streaks.")
    return parser


async def _run_cli(args: argparse.Namespace) -> int:
    init_task2_db()
    settings = get_settings()
    use_claude = bool(
        settings.anthropic_api_key
        and settings.anthropic_api_key != "your_anthropic_api_key_here"
    )
    pipeline = InboxAgentPipeline.from_settings(settings, use_claude=use_claude)

    try:
        with Task2SessionLocal() as db:
            service = InboxReviewService(db=db, pipeline=pipeline, settings=settings)

            if args.ingest_sample > 0:
                for email in get_dev_emails()[: args.ingest_sample]:
                    res = await service.ingest_email(email)
                    print(
                        f"Ingested {email.id} -> review={res.review.review_id} "
                        f"cat={res.review.predicted_category.value} "
                        f"outcome={res.review.approval_outcome.value}"
                    )

            if args.list_pending:
                total, items = service.list_reviews(outcome=ApprovalOutcome.PENDING)
                print(f"Pending reviews: {total}")
                for item in items:
                    print(
                        f"  - {item.review_id} | {item.predicted_category} | "
                        f"risk={item.predicted_risk_level} | {item.subject}"
                    )

            if args.inspect:
                rec = service.get_review(args.inspect)
                print(json.dumps(to_review_response(rec).model_dump(mode="json"), indent=2))

            if args.approve:
                rec, out = await service.apply_review_action(
                    args.approve,
                    ReviewActionRequest(
                        action=ReviewActionType.APPROVE_AS_IS,
                        reviewer_id=args.reviewer,
                    ),
                )
                print(
                    f"Approved {rec.review_id} -> outcome={rec.approval_outcome} "
                    f"simulated_send={out.send_id if out else None}"
                )

            if args.escalate:
                rec, _ = await service.apply_review_action(
                    args.escalate,
                    ReviewActionRequest(
                        action=ReviewActionType.ESCALATE_TO_EXPERT,
                        reviewer_id=args.reviewer,
                        correction_reason=CorrectionReason(args.reason),
                    ),
                )
                print(f"Escalated {rec.review_id} -> task1_id={rec.escalated_to_task1_id}")

            if args.autonomy_status:
                status_obj = AutonomyPolicyEngine(db, settings=settings).get_status()
                print(json.dumps(status_obj.model_dump(mode="json"), indent=2))
    finally:
        await pipeline.knowledge_client.aclose()

    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
