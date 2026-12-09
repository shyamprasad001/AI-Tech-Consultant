"""CLI runner to execute a polite crawl slice and inspect manifest state."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

TASK1_ROOT = Path(__file__).resolve().parents[1]
if str(TASK1_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK1_ROOT))

from app.config import get_settings  # noqa: E402
from app.database import SessionLocal, init_db  # noqa: E402
from ingestion.crawler import CrawlerConfig, ResumableCrawler  # noqa: E402
from ingestion.manifest import ManifestStore  # noqa: E402
from ingestion.sitemap import DEFAULT_SITEMAP_URL  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run or inspect Task 1 sitemap manifest & polite crawler slice.",
    )
    parser.add_argument(
        "--sitemap-url",
        default=DEFAULT_SITEMAP_URL,
        help="Target XML sitemap URL.",
    )
    parser.add_argument(
        "--source-label",
        default="brilliant-directories",
        help="Logical source label for manifest isolation.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=15,
        help="Maximum pages to crawl in this slice (default: 15).",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=None,
        help="Override delay between requests in seconds.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Override max concurrent HTTP requests.",
    )
    parser.add_argument(
        "--resume-run-id",
        default=None,
        help="Resume an existing run ID from its incomplete checkpoints.",
    )
    parser.add_argument(
        "--status-only",
        action="store_true",
        help="Print current manifest status counts without crawling.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit output as formatted JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    init_db()
    settings = get_settings()

    with SessionLocal() as db:
        if args.status_only:
            counts = ManifestStore(db).get_status_counts(source_label=args.source_label)
            if args.json:
                print(json.dumps(asdict(counts), indent=2))
            else:
                print(
                    f"Manifest [{counts.source_label}] total={counts.total} | "
                    f"new={counts.new} changed={counts.changed} "
                    f"unchanged={counts.unchanged} removed={counts.removed} | "
                    f"fetched={counts.fetched} pending={counts.pending} "
                    f"failed_permanent={counts.failed_permanent}"
                )
            return 0

        config = CrawlerConfig.from_settings(settings, max_pages=args.max_pages)
        if args.rate_limit is not None:
            config.rate_limit_seconds = max(0.0, args.rate_limit)
        if args.concurrency is not None:
            config.max_concurrent_requests = max(1, args.concurrency)

        crawler = ResumableCrawler(db=db, config=config)
        report = crawler.run(
            sitemap_url=args.sitemap_url,
            source_label=args.source_label,
            resume_run_id=args.resume_run_id,
        )

        if args.json:
            payload = asdict(report)
            payload["outcomes"] = [
                {
                    "url": o.url,
                    "crawl_status": o.crawl_status.value,
                    "attempt_count": o.attempt_count,
                    "http_status": o.http_status,
                    "error_detail": o.error_detail,
                    "payload_bytes": o.payload_bytes,
                }
                for o in report.outcomes
            ]
            print(json.dumps(payload, indent=2, default=str))
            return 0

        print(
            f"Run {report.run_id} ({'resumed' if report.resumed else 'new'}) -> {report.status}"
        )
        print(
            f"Slice selected={report.selected_count} (limit={report.slice_limit}) | "
            f"fetched={report.fetched_count} skipped_unchanged={report.skipped_unchanged_count} "
            f"skipped_robots={report.skipped_robots_count} "
            f"failed_retryable={report.failed_retryable_count} "
            f"failed_permanent={report.failed_permanent_count} "
            f"attempts={report.total_attempts}"
        )
        counts = report.manifest_counts
        print(
            f"Manifest [{counts.source_label}] total={counts.total} | "
            f"new={counts.new} changed={counts.changed} "
            f"unchanged={counts.unchanged} removed={counts.removed}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
