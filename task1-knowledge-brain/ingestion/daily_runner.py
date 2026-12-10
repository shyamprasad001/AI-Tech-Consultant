"""Scheduled / daily incremental ingestion runner emitting structured run summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

TASK1_ROOT = Path(__file__).resolve().parents[1]
if str(TASK1_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK1_ROOT))

from app.config import get_settings  # noqa: E402
from app.database import SessionLocal, init_db  # noqa: E402
from ingestion.crawler import CrawlerConfig  # noqa: E402
from ingestion.incremental import IncrementalIngestionPipeline  # noqa: E402
from ingestion.sitemap import DEFAULT_SITEMAP_URL  # noqa: E402
from multimodal.vision import ImageInspectionService  # noqa: E402
from retrieval.vector_store import create_retriever  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run daily/scheduled incremental ingestion with summary reporting.",
    )
    parser.add_argument("--sitemap-url", default=DEFAULT_SITEMAP_URL)
    parser.add_argument("--source-label", default="brilliant-directories")
    parser.add_argument("--max-pages", type=int, default=20)
    parser.add_argument("--full-refresh", action="store_true")
    parser.add_argument("--enable-vision", action="store_true")
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=0,
        help="When > 0, repeats every N seconds (e.g. 86400 for daily loop). Default 0 runs once.",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=1,
        help="Maximum scheduled cycles when --interval-seconds > 0 (default 1).",
    )
    return parser


def run_once(args: argparse.Namespace) -> dict:
    init_db()
    settings = get_settings()
    with SessionLocal() as db:
        retriever = create_retriever(db=db, settings=settings)
        image_service = (
            ImageInspectionService.from_settings(db=db, settings=settings)
            if args.enable_vision
            else None
        )
        pipeline = IncrementalIngestionPipeline(
            db=db,
            retriever=retriever,
            settings=settings,
            crawler_config=CrawlerConfig.from_settings(settings, max_pages=args.max_pages),
            image_service=image_service,
        )
        run_record, summary = pipeline.run(
            sitemap_url=args.sitemap_url,
            source_label=args.source_label,
            max_pages=args.max_pages,
            full_refresh=args.full_refresh,
            enable_vision=args.enable_vision,
        )
        return {
            "run_id": run_record.id,
            "status": run_record.status,
            "version_number": summary.version_number,
            "summary": summary.model_dump(mode="json"),
        }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cycles = max(1, args.max_cycles) if args.interval_seconds > 0 else 1

    for idx in range(cycles):
        report = run_once(args)
        print(json.dumps(report, indent=2))
        if args.interval_seconds > 0 and idx < cycles - 1:
            time.sleep(args.interval_seconds)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
