"""Persistent SQLite/SQLAlchemy manifest store and checkpoint tracking."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import CrawlCheckpointRecord, ManifestEntryRecord, utcnow
from ingestion.sitemap import SitemapEntry


class ManifestState(StrEnum):
    """Cross-run URL lifecycle state derived from sitemap diffs and ingestion status."""

    NEW = "new"
    CHANGED = "changed"
    UNCHANGED = "unchanged"
    REMOVED = "removed"


class CrawlItemStatus(StrEnum):
    """Per-item crawl execution and checkpoint status."""

    PENDING = "pending"
    FETCHED = "fetched"
    SKIPPED_UNCHANGED = "skipped_unchanged"
    SKIPPED_ROBOTS = "skipped_robots"
    FAILED_RETRYABLE = "failed_retryable"
    FAILED_PERMANENT = "failed_permanent"


@dataclass(slots=True)
class ManifestSyncResult:
    """Summary counts produced when reconciling a sitemap snapshot against the manifest."""

    source_label: str
    total_sitemap_entries: int
    new_count: int
    changed_count: int
    unchanged_count: int
    removed_count: int


@dataclass(slots=True)
class ManifestStatusCounts:
    """Aggregated manifest counts by lifecycle state and crawl status."""

    source_label: str
    total: int
    new: int
    changed: int
    unchanged: int
    removed: int
    pending: int
    fetched: int
    skipped_unchanged: int
    skipped_robots: int
    failed_retryable: int
    failed_permanent: int


class ManifestStore:
    """Manages persistent ingestion manifest state and resumable per-run checkpoints."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def sync_sitemap(
        self,
        entries: Sequence[SitemapEntry],
        *,
        source_label: str = "brilliant-directories",
        mark_missing_removed: bool = True,
        now: datetime | None = None,
    ) -> ManifestSyncResult:
        """Reconcile discovered sitemap entries against persisted manifest records."""
        timestamp = now or utcnow()
        existing_records = {
            record.url: record
            for record in self.db.scalars(
                select(ManifestEntryRecord).where(ManifestEntryRecord.source_label == source_label)
            )
        }

        seen_urls: set[str] = set()
        new_count = 0
        changed_count = 0
        unchanged_count = 0
        removed_count = 0

        for entry in entries:
            seen_urls.add(entry.url)
            record = existing_records.get(entry.url)

            if record is None:
                record = ManifestEntryRecord(
                    url=entry.url,
                    source_label=source_label,
                    state=ManifestState.NEW.value,
                    lastmod=entry.lastmod,
                    changefreq=entry.changefreq,
                    priority=entry.priority,
                    first_seen_at=timestamp,
                    last_seen_at=timestamp,
                    crawl_status=CrawlItemStatus.PENDING.value,
                )
                self.db.add(record)
                new_count += 1
                continue

            record.last_seen_at = timestamp
            record.changefreq = entry.changefreq
            record.priority = entry.priority

            if record.state == ManifestState.REMOVED.value:
                record.state = ManifestState.CHANGED.value
                record.lastmod = entry.lastmod
                record.crawl_status = CrawlItemStatus.PENDING.value
                changed_count += 1
            elif entry.lastmod != record.lastmod:
                record.state = ManifestState.CHANGED.value
                record.lastmod = entry.lastmod
                record.crawl_status = CrawlItemStatus.PENDING.value
                changed_count += 1
            elif record.last_ingested_at is not None:
                record.state = ManifestState.UNCHANGED.value
                if record.crawl_status == CrawlItemStatus.FETCHED.value:
                    record.crawl_status = CrawlItemStatus.SKIPPED_UNCHANGED.value
                unchanged_count += 1
            else:
                # Discovered in an earlier run (e.g., outside a previous slice or interrupted)
                # and never successfully ingested yet.
                if record.state not in {ManifestState.NEW.value, ManifestState.CHANGED.value}:
                    record.state = ManifestState.NEW.value
                if record.crawl_status == CrawlItemStatus.FAILED_PERMANENT.value:
                    unchanged_count += 1
                else:
                    if record.state == ManifestState.CHANGED.value:
                        changed_count += 1
                    else:
                        new_count += 1

        if mark_missing_removed:
            for url, record in existing_records.items():
                if url not in seen_urls:
                    record.state = ManifestState.REMOVED.value
                    removed_count += 1

        self.db.commit()
        return ManifestSyncResult(
            source_label=source_label,
            total_sitemap_entries=len(entries),
            new_count=new_count,
            changed_count=changed_count,
            unchanged_count=unchanged_count,
            removed_count=removed_count,
        )

    def select_urls_to_crawl(
        self,
        *,
        source_label: str = "brilliant-directories",
        limit: int = 15,
        include_retryable: bool = True,
    ) -> list[ManifestEntryRecord]:
        """Select up to `limit` actionable URLs (`new` or `changed`) ordered deterministically."""
        allowed_crawl_statuses = [CrawlItemStatus.PENDING.value]
        if include_retryable:
            allowed_crawl_statuses.append(CrawlItemStatus.FAILED_RETRYABLE.value)

        stmt = (
            select(ManifestEntryRecord)
            .where(
                ManifestEntryRecord.source_label == source_label,
                ManifestEntryRecord.state.in_(
                    [ManifestState.NEW.value, ManifestState.CHANGED.value]
                ),
                ManifestEntryRecord.crawl_status.in_(allowed_crawl_statuses),
            )
            .order_by(ManifestEntryRecord.url.asc())
            .limit(limit)
        )
        return list(self.db.scalars(stmt))

    def ensure_run_checkpoints(
        self,
        run_id: str,
        urls: Sequence[str],
    ) -> list[CrawlCheckpointRecord]:
        """Create checkpoint rows for any URLs not yet registered for `run_id`."""
        existing = {
            row.url: row
            for row in self.db.scalars(
                select(CrawlCheckpointRecord).where(CrawlCheckpointRecord.run_id == run_id)
            )
        }
        ordered: list[CrawlCheckpointRecord] = []
        for url in urls:
            checkpoint = existing.get(url)
            if checkpoint is None:
                checkpoint = CrawlCheckpointRecord(
                    run_id=run_id,
                    url=url,
                    status=CrawlItemStatus.PENDING.value,
                    attempt_count=0,
                )
                self.db.add(checkpoint)
                existing[url] = checkpoint
            ordered.append(checkpoint)
        self.db.commit()
        return ordered

    def get_run_checkpoints(
        self,
        run_id: str,
        *,
        only_incomplete: bool = False,
    ) -> list[CrawlCheckpointRecord]:
        """Return checkpoints for `run_id`, optionally filtering to pending/retryable items."""
        stmt = select(CrawlCheckpointRecord).where(CrawlCheckpointRecord.run_id == run_id)
        if only_incomplete:
            stmt = stmt.where(
                CrawlCheckpointRecord.status.in_(
                    [CrawlItemStatus.PENDING.value, CrawlItemStatus.FAILED_RETRYABLE.value]
                )
            )
        stmt = stmt.order_by(CrawlCheckpointRecord.id.asc())
        return list(self.db.scalars(stmt))

    def record_page_outcome(
        self,
        *,
        run_id: str,
        url: str,
        crawl_status: CrawlItemStatus,
        attempt_count: int,
        http_status: int | None = None,
        error_detail: str | None = None,
        etag: str | None = None,
        last_modified_header: str | None = None,
        content_sha256: str | None = None,
        payload_bytes: int = 0,
        raw_payload: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """Persist per-page outcome to both the run checkpoint and the URL manifest."""
        timestamp = now or utcnow()

        checkpoint = self.db.scalar(
            select(CrawlCheckpointRecord).where(
                CrawlCheckpointRecord.run_id == run_id,
                CrawlCheckpointRecord.url == url,
            )
        )
        if checkpoint is None:
            checkpoint = CrawlCheckpointRecord(run_id=run_id, url=url)
            self.db.add(checkpoint)

        checkpoint.status = crawl_status.value
        checkpoint.attempt_count = attempt_count
        checkpoint.http_status = http_status
        checkpoint.error_detail = error_detail
        checkpoint.content_sha256 = content_sha256
        checkpoint.payload_bytes = payload_bytes
        checkpoint.updated_at = timestamp

        manifest = self.db.get(ManifestEntryRecord, url)
        if manifest is not None:
            manifest.crawl_status = crawl_status.value
            manifest.attempt_count += attempt_count
            manifest.last_http_status = http_status
            manifest.last_error = error_detail
            manifest.last_run_id = run_id
            manifest.updated_at = timestamp

            if crawl_status in {CrawlItemStatus.FETCHED, CrawlItemStatus.SKIPPED_UNCHANGED}:
                manifest.last_ingested_at = timestamp
                manifest.state = ManifestState.UNCHANGED.value
                manifest.last_error = None
                if etag is not None:
                    manifest.etag = etag
                if last_modified_header is not None:
                    manifest.last_modified_header = last_modified_header
                if content_sha256 is not None:
                    manifest.content_sha256 = content_sha256
                if raw_payload is not None:
                    manifest.raw_payload = raw_payload
                    manifest.payload_bytes = payload_bytes

        self.db.commit()

    def get_status_counts(
        self,
        *,
        source_label: str = "brilliant-directories",
    ) -> ManifestStatusCounts:
        """Return aggregated counts of manifest lifecycle states and crawl statuses."""
        state_rows = self.db.execute(
            select(ManifestEntryRecord.state, func.count())
            .where(ManifestEntryRecord.source_label == source_label)
            .group_by(ManifestEntryRecord.state)
        ).all()
        state_map = {str(state): int(count) for state, count in state_rows}

        crawl_rows = self.db.execute(
            select(ManifestEntryRecord.crawl_status, func.count())
            .where(ManifestEntryRecord.source_label == source_label)
            .group_by(ManifestEntryRecord.crawl_status)
        ).all()
        crawl_map = {str(status): int(count) for status, count in crawl_rows}

        total = sum(state_map.values())
        return ManifestStatusCounts(
            source_label=source_label,
            total=total,
            new=state_map.get(ManifestState.NEW.value, 0),
            changed=state_map.get(ManifestState.CHANGED.value, 0),
            unchanged=state_map.get(ManifestState.UNCHANGED.value, 0),
            removed=state_map.get(ManifestState.REMOVED.value, 0),
            pending=crawl_map.get(CrawlItemStatus.PENDING.value, 0),
            fetched=crawl_map.get(CrawlItemStatus.FETCHED.value, 0),
            skipped_unchanged=crawl_map.get(CrawlItemStatus.SKIPPED_UNCHANGED.value, 0),
            skipped_robots=crawl_map.get(CrawlItemStatus.SKIPPED_ROBOTS.value, 0),
            failed_retryable=crawl_map.get(CrawlItemStatus.FAILED_RETRYABLE.value, 0),
            failed_permanent=crawl_map.get(CrawlItemStatus.FAILED_PERMANENT.value, 0),
        )
