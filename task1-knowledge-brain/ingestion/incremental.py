"""Incremental ingestion orchestration with deletion deactivation, snapshots, and rollback."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import httpx
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import (
    ArticleChunkRecord,
    IngestionRunRecord,
    IngestionVersionSnapshotRecord,
    ManifestEntryRecord,
    NormalizedArticleRecord,
    utcnow,
)
from app.schemas import (
    IngestionJobStatus,
    IngestionRollbackResponse,
    IngestionSummaryReport,
)
from ingestion.crawler import CrawlerConfig, ResumableCrawler, SleepFn
from ingestion.extractor import ArticleExtractor, NormalizedArticle, extract_article_id
from ingestion.manifest import CrawlItemStatus, ManifestState, ManifestStore
from ingestion.sitemap import DEFAULT_SITEMAP_URL
from multimodal.vision import ImageInspectionService
from retrieval.chunker import ArticleChunk, ArticleChunkStore, ContextPreservingChunker
from retrieval.vector_store import HybridRetriever


def _serialize_manifest(record: ManifestEntryRecord) -> dict[str, Any]:
    return {
        "url": record.url,
        "source_label": record.source_label,
        "state": record.state,
        "lastmod": record.lastmod,
        "changefreq": record.changefreq,
        "priority": record.priority,
        "first_seen_at": record.first_seen_at.isoformat() if record.first_seen_at else None,
        "last_seen_at": record.last_seen_at.isoformat() if record.last_seen_at else None,
        "last_ingested_at": (
            record.last_ingested_at.isoformat() if record.last_ingested_at else None
        ),
        "crawl_status": record.crawl_status,
        "attempt_count": record.attempt_count,
        "last_http_status": record.last_http_status,
        "last_error": record.last_error,
        "etag": record.etag,
        "last_modified_header": record.last_modified_header,
        "content_sha256": record.content_sha256,
        "payload_bytes": record.payload_bytes,
        "raw_payload": record.raw_payload,
        "last_run_id": record.last_run_id,
    }


def _restore_manifest(record: ManifestEntryRecord, data: dict[str, Any]) -> None:
    record.source_label = str(data.get("source_label", record.source_label))
    record.state = str(data.get("state", ManifestState.NEW.value))
    record.lastmod = data.get("lastmod")
    record.changefreq = data.get("changefreq")
    record.priority = data.get("priority")
    if data.get("first_seen_at"):
        record.first_seen_at = datetime.fromisoformat(data["first_seen_at"])
    if data.get("last_seen_at"):
        record.last_seen_at = datetime.fromisoformat(data["last_seen_at"])
    record.last_ingested_at = (
        datetime.fromisoformat(data["last_ingested_at"])
        if data.get("last_ingested_at")
        else None
    )
    record.crawl_status = str(data.get("crawl_status", CrawlItemStatus.PENDING.value))
    record.attempt_count = int(data.get("attempt_count", 0))
    record.last_http_status = data.get("last_http_status")
    record.last_error = data.get("last_error")
    record.etag = data.get("etag")
    record.last_modified_header = data.get("last_modified_header")
    record.content_sha256 = data.get("content_sha256")
    record.payload_bytes = int(data.get("payload_bytes", 0))
    record.raw_payload = data.get("raw_payload")
    record.last_run_id = data.get("last_run_id")


def _serialize_chunks(chunks: list[ArticleChunkRecord]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": c.chunk_id,
            "article_id": c.article_id,
            "source_url": c.source_url,
            "article_title": c.article_title,
            "section_heading": c.section_heading,
            "heading_hierarchy": list(c.heading_hierarchy or []),
            "chunk_index": c.chunk_index,
            "content": c.content,
            "char_count": c.char_count,
            "image_refs": list(c.image_refs or []),
            "content_sha256": c.content_sha256,
        }
        for c in chunks
    ]


class IncrementalIngestionPipeline:
    """Runs versioned incremental crawl -> extract -> vision -> chunk -> index with rollback."""

    def __init__(
        self,
        *,
        db: Session,
        retriever: HybridRetriever,
        settings: Settings | None = None,
        crawler_config: CrawlerConfig | None = None,
        extractor: ArticleExtractor | None = None,
        chunker: ContextPreservingChunker | None = None,
        image_service: ImageInspectionService | None = None,
        sleep_fn: SleepFn = asyncio.sleep,
        sync_transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.db = db
        self.retriever = retriever
        self.settings = settings or get_settings()
        self.crawler_config = crawler_config or CrawlerConfig.from_settings(self.settings)
        self.extractor = extractor or ArticleExtractor()
        self.chunker = chunker or ContextPreservingChunker()
        self.image_service = image_service
        self._sleep_fn = sleep_fn
        self._sync_transport = sync_transport
        self._async_transport = async_transport
        self.manifest_store = ManifestStore(db)
        self.chunk_store = ArticleChunkStore(db)

    def run(
        self,
        *,
        sitemap_url: str = DEFAULT_SITEMAP_URL,
        source_label: str = "brilliant-directories",
        max_pages: int | None = None,
        full_refresh: bool = False,
        enable_vision: bool = False,
        existing_run_id: str | None = None,
        article_only: bool = True,
    ) -> tuple[IngestionRunRecord, IngestionSummaryReport]:
        """Execute incremental sitemap sync, crawl, extraction, chunking, and vector indexing."""
        effective_max_pages = max_pages or self.crawler_config.max_pages
        active_crawler_cfg = CrawlerConfig(
            max_pages=effective_max_pages,
            max_concurrent_requests=self.crawler_config.max_concurrent_requests,
            rate_limit_seconds=self.crawler_config.rate_limit_seconds,
            request_timeout_seconds=self.crawler_config.request_timeout_seconds,
            max_retries=self.crawler_config.max_retries,
            backoff_base_seconds=self.crawler_config.backoff_base_seconds,
            backoff_max_seconds=self.crawler_config.backoff_max_seconds,
            jitter_ratio=self.crawler_config.jitter_ratio,
            user_agent=self.crawler_config.user_agent,
            respect_robots_txt=self.crawler_config.respect_robots_txt,
        )
        crawler = ResumableCrawler(
            db=self.db,
            config=active_crawler_cfg,
            sleep_fn=self._sleep_fn,
            sync_transport=self._sync_transport,
            async_transport=self._async_transport,
        )

        max_ver = self.db.scalar(select(func.max(IngestionRunRecord.version_number))) or 0
        version_number = int(max_ver) + 1

        if existing_run_id is not None:
            run_record = self.db.get(IngestionRunRecord, existing_run_id)
            if run_record is None:
                raise ValueError(f"Ingestion run '{existing_run_id}' not found.")
            run_record.status = IngestionJobStatus.RUNNING.value
            run_record.version_number = version_number
        else:
            run_record = IngestionRunRecord(
                status=IngestionJobStatus.RUNNING.value,
                source_label=source_label,
                seed_urls=[sitemap_url],
                full_refresh=full_refresh,
                max_pages=effective_max_pages,
                dry_run=False,
                version_number=version_number,
            )
            self.db.add(run_record)
        self.db.commit()
        self.db.refresh(run_record)

        try:
            # Capture pre-run manifest state before sync mutates `state`
            pre_manifest = {
                row.url: _serialize_manifest(row)
                for row in self.db.scalars(
                    select(ManifestEntryRecord).where(
                        ManifestEntryRecord.source_label == source_label
                    )
                )
            }

            discovery = crawler._discover_sitemap(
                sitemap_url=sitemap_url,
                article_only=article_only,
            )
            sync_summary = self.manifest_store.sync_sitemap(
                discovery.entries,
                source_label=source_label,
                mark_missing_removed=True,
            )
            run_record.pages_discovered = discovery.stats.unique_article_count

            if full_refresh:
                for row in self.db.scalars(
                    select(ManifestEntryRecord).where(
                        ManifestEntryRecord.source_label == source_label,
                        ManifestEntryRecord.state != ManifestState.REMOVED.value,
                    )
                ):
                    row.state = ManifestState.CHANGED.value
                    row.crawl_status = CrawlItemStatus.PENDING.value
                self.db.commit()

            # 1. Handle removed pages: deactivate normalized articles and purge from retrieval index
            removed_count = 0
            deactivated_count = 0
            removed_rows = list(
                self.db.scalars(
                    select(ManifestEntryRecord).where(
                        ManifestEntryRecord.source_label == source_label,
                        ManifestEntryRecord.state == ManifestState.REMOVED.value,
                    )
                )
            )
            for removed_entry in removed_rows:
                removed_count += 1
                article_id = extract_article_id(removed_entry.url)
                existing_article = self.db.get(NormalizedArticleRecord, article_id)
                already_deactivated = (
                    existing_article is not None and not existing_article.active
                )
                if not already_deactivated:
                    prev_chunks = self.chunk_store.get_article_chunks(article_id)
                    self.db.add(
                        IngestionVersionSnapshotRecord(
                            run_id=run_record.id,
                            version_number=version_number,
                            article_id=article_id,
                            source_url=removed_entry.url,
                            action="removed",
                            previous_manifest_json=pre_manifest.get(removed_entry.url),
                            previous_article_json=(
                                existing_article.normalized_json if existing_article else None
                            ),
                            previous_chunks_json=_serialize_chunks(prev_chunks),
                        )
                    )
                    if existing_article is not None:
                        existing_article.active = False
                    self.retriever.deactivate_article(article_id)
                    deactivated_count += 1
            self.db.commit()

            # 2. Select only new/changed/retryable URLs up to max_pages and crawl politely
            selected_entries = self.manifest_store.select_urls_to_crawl(
                source_label=source_label,
                limit=effective_max_pages,
                include_retryable=True,
            )
            urls_to_crawl = [entry.url for entry in selected_entries]
            self.manifest_store.ensure_run_checkpoints(run_record.id, urls_to_crawl)

            outcomes = asyncio.run(crawler._crawl_urls(run_id=run_record.id, urls=urls_to_crawl))

            added_count = 0
            updated_count = 0
            unchanged_count = sync_summary.unchanged_count
            failed_count = 0
            images_described = 0
            images_uncertain = 0

            for outcome in outcomes:
                if outcome.crawl_status in {
                    CrawlItemStatus.FAILED_PERMANENT,
                    CrawlItemStatus.FAILED_RETRYABLE,
                }:
                    failed_count += 1
                    continue

                if outcome.crawl_status == CrawlItemStatus.SKIPPED_UNCHANGED:
                    unchanged_count += 1
                    continue

                if outcome.crawl_status != CrawlItemStatus.FETCHED:
                    continue

                manifest_entry = self.db.get(ManifestEntryRecord, outcome.url)
                if manifest_entry is None or not manifest_entry.raw_payload:
                    continue

                article_id = extract_article_id(outcome.url)
                prev_manifest = pre_manifest.get(outcome.url)
                existing_article = self.db.get(NormalizedArticleRecord, article_id)
                prev_chunks = self.chunk_store.get_article_chunks(article_id)

                was_existing = (
                    existing_article is not None
                    or (prev_manifest is not None and prev_manifest.get("last_ingested_at") is not None)
                )
                action = "updated" if was_existing else "added"

                self.db.add(
                    IngestionVersionSnapshotRecord(
                        run_id=run_record.id,
                        version_number=version_number,
                        article_id=article_id,
                        source_url=outcome.url,
                        action=action,
                        previous_manifest_json=prev_manifest,
                        previous_article_json=(
                            existing_article.normalized_json if existing_article else None
                        ),
                        previous_chunks_json=_serialize_chunks(prev_chunks),
                    )
                )
                self.db.commit()

                try:
                    normalized = self.extractor.extract(
                        manifest_entry.raw_payload,
                        source_url=outcome.url,
                        lastmod=manifest_entry.lastmod,
                        ingested_at=manifest_entry.last_ingested_at,
                    )
                    chunks = self.chunker.chunk_article(normalized)

                    if enable_vision and self.image_service is not None and normalized.images:
                        img_results = self.image_service.inspect_article_images(normalized)
                        for res in img_results:
                            if res.status == "described":
                                images_described += 1
                            elif res.status == "uncertain":
                                images_uncertain += 1
                        chunks = self.image_service.enrich_chunks(normalized.article_id, chunks)

                    article_rec, _ = self.chunk_store.upsert_article_and_chunks(normalized, chunks)
                    article_rec.active = True
                    self.db.commit()

                    self.retriever.index_article_chunks(
                        normalized.article_id,
                        chunks,
                        active=True,
                    )
                    if action == "added":
                        added_count += 1
                    else:
                        updated_count += 1
                except Exception as exc:
                    self.db.rollback()
                    failed_count += 1
                    manifest_entry = self.db.get(ManifestEntryRecord, outcome.url)
                    if manifest_entry is not None:
                        manifest_entry.last_error = f"Processing error: {exc}"
                        self.db.commit()

            summary = IngestionSummaryReport(
                version_number=version_number,
                added=added_count,
                updated=updated_count,
                unchanged=unchanged_count,
                removed=removed_count,
                deactivated=deactivated_count,
                failed=failed_count,
                images_described=images_described,
                images_uncertain=images_uncertain,
            )
            run_record.pages_indexed = added_count + updated_count
            run_record.images_extracted = images_described + images_uncertain
            run_record.summary_json = summary.model_dump(mode="json")
            run_record.status = IngestionJobStatus.COMPLETED.value
            run_record.completed_at = utcnow()
            self.db.commit()
            self.db.refresh(run_record)
            return run_record, summary
        except Exception as exc:
            run_record.status = IngestionJobStatus.FAILED.value
            run_record.error_message = str(exc)
            run_record.completed_at = utcnow()
            self.db.commit()
            raise


def rollback_ingestion_run(
    *,
    db: Session,
    retriever: HybridRetriever,
    run_id: str,
) -> IngestionRollbackResponse:
    """Restore manifest, articles, chunks, and vectors to pre-run snapshot state."""
    run_record = db.get(IngestionRunRecord, run_id)
    if run_record is None:
        raise ValueError(f"Ingestion run '{run_id}' not found.")
    if run_record.status == IngestionJobStatus.ROLLED_BACK.value:
        raise RuntimeError(f"Ingestion run '{run_id}' has already been rolled back.")

    snapshots = list(
        db.scalars(
            select(IngestionVersionSnapshotRecord)
            .where(IngestionVersionSnapshotRecord.run_id == run_id)
            .order_by(IngestionVersionSnapshotRecord.id.desc())
        )
    )

    chunk_store = ArticleChunkStore(db)
    restored_articles = 0
    removed_added_articles = 0

    for snap in snapshots:
        manifest_entry = db.get(ManifestEntryRecord, snap.source_url)
        if snap.action == "added":
            db.execute(
                delete(ArticleChunkRecord).where(
                    ArticleChunkRecord.article_id == snap.article_id
                )
            )
            existing_article = db.get(NormalizedArticleRecord, snap.article_id)
            if existing_article is not None:
                db.delete(existing_article)
            retriever.delete_article(snap.article_id)

            if manifest_entry is not None:
                if snap.previous_manifest_json is not None:
                    _restore_manifest(manifest_entry, snap.previous_manifest_json)
                else:
                    db.delete(manifest_entry)
            removed_added_articles += 1
        else:
            if manifest_entry is not None and snap.previous_manifest_json is not None:
                _restore_manifest(manifest_entry, snap.previous_manifest_json)

            if snap.previous_article_json is not None:
                article_model = NormalizedArticle.model_validate(snap.previous_article_json)
                chunk_models = [
                    ArticleChunk(
                        chunk_id=c["chunk_id"],
                        article_id=c["article_id"],
                        article_title=c["article_title"],
                        source_url=c["source_url"],
                        section_heading=c["section_heading"],
                        heading_hierarchy=list(c.get("heading_hierarchy") or []),
                        chunk_index=int(c["chunk_index"]),
                        content=c["content"],
                        char_count=int(c["char_count"]),
                        lastmod=article_model.lastmod,
                        content_sha256=c["content_sha256"],
                        image_refs=list(c.get("image_refs") or []),
                    )
                    for c in (snap.previous_chunks_json or [])
                ]
                article_rec, _ = chunk_store.upsert_article_and_chunks(
                    article_model, chunk_models
                )
                article_rec.active = True
                retriever.index_article_chunks(
                    article_model.article_id,
                    chunk_models,
                    active=True,
                )
                restored_articles += 1

    now = utcnow()
    run_record.status = IngestionJobStatus.ROLLED_BACK.value
    run_record.completed_at = now
    db.commit()

    return IngestionRollbackResponse(
        run_id=run_record.id,
        version_number=run_record.version_number,
        status=IngestionJobStatus.ROLLED_BACK,
        restored_articles=restored_articles,
        removed_added_articles=removed_added_articles,
        message=(
            f"Rolled back run '{run_record.id}' (version {run_record.version_number}): "
            f"{restored_articles} restored, {removed_added_articles} added articles removed."
        ),
        rolled_back_at=now,
    )
