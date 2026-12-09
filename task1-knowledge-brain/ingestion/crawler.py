"""Polite, rate-limited, resumable async crawler for Task 1 ingestion."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import hashlib
import random
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import IngestionRunRecord, ManifestEntryRecord, utcnow
from app.schemas import IngestionJobStatus
from ingestion.manifest import (
    CrawlItemStatus,
    ManifestStatusCounts,
    ManifestStore,
    ManifestSyncResult,
)
from ingestion.sitemap import (
    DEFAULT_SITEMAP_URL,
    SitemapDiscoveryResult,
    fetch_sitemap_entries,
)

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
SleepFn = Callable[[float], Awaitable[None]]


@dataclass(slots=True)
class CrawlerConfig:
    """Configuration controlling politeness, slice limits, and retry behavior."""

    max_pages: int = 15
    max_concurrent_requests: int = 2
    rate_limit_seconds: float = 1.5
    request_timeout_seconds: float = 20.0
    max_retries: int = 3
    backoff_base_seconds: float = 1.0
    backoff_max_seconds: float = 30.0
    jitter_ratio: float = 0.25
    user_agent: str = "BusinessLabsTechConsultantBot/0.1"
    respect_robots_txt: bool = True

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        max_pages: int = 15,
    ) -> CrawlerConfig:
        """Build a CrawlerConfig from application Settings."""
        cfg = settings or get_settings()
        return cls(
            max_pages=max_pages,
            max_concurrent_requests=max(1, cfg.crawler_max_concurrent_requests),
            rate_limit_seconds=max(0.0, cfg.crawler_rate_limit_seconds),
            request_timeout_seconds=max(1.0, float(cfg.crawler_request_timeout_seconds)),
            max_retries=max(0, cfg.crawler_max_retries),
            user_agent=cfg.crawler_user_agent,
            respect_robots_txt=cfg.crawler_respect_robots_txt,
        )


@dataclass(slots=True)
class PageFetchOutcome:
    """Outcome of fetching a single URL with retries and failure isolation."""

    url: str
    crawl_status: CrawlItemStatus
    attempt_count: int
    http_status: int | None = None
    error_detail: str | None = None
    etag: str | None = None
    last_modified_header: str | None = None
    content_sha256: str | None = None
    payload_bytes: int = 0
    raw_payload: str | None = None


@dataclass(slots=True)
class CrawlRunReport:
    """Structured summary of a crawl execution or resumed run."""

    run_id: str
    source_label: str
    sitemap_url: str
    resumed: bool
    status: str
    slice_limit: int
    selected_count: int
    fetched_count: int
    skipped_unchanged_count: int
    skipped_robots_count: int
    failed_retryable_count: int
    failed_permanent_count: int
    total_attempts: int
    sync_summary: ManifestSyncResult | None
    manifest_counts: ManifestStatusCounts
    outcomes: list[PageFetchOutcome] = field(default_factory=list)


class _AsyncRateLimiter:
    """Coordinates minimum spacing between outbound HTTP requests across tasks."""

    def __init__(self, min_interval_seconds: float, sleep_fn: SleepFn = asyncio.sleep) -> None:
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self._sleep_fn = sleep_fn
        self._lock = asyncio.Lock()
        self._next_allowed_at = 0.0

    async def wait_turn(self, min_interval_override: float | None = None) -> None:
        interval = (
            self.min_interval_seconds
            if min_interval_override is None
            else max(self.min_interval_seconds, min_interval_override)
        )
        if interval <= 0:
            return
        async with self._lock:
            loop = asyncio.get_running_loop()
            now = loop.time()
            if now < self._next_allowed_at:
                await self._sleep_fn(self._next_allowed_at - now)
                now = loop.time()
            self._next_allowed_at = now + interval


class _RobotsPolicyCache:
    """Fetches and caches robots.txt rules per origin (scheme + netloc)."""

    def __init__(
        self,
        *,
        user_agent: str,
        respect_robots_txt: bool,
    ) -> None:
        self.user_agent = user_agent
        self.respect_robots_txt = respect_robots_txt
        self._parsers: dict[str, RobotFileParser | None] = {}
        self._lock = asyncio.Lock()

    async def is_allowed(
        self,
        client: httpx.AsyncClient,
        url: str,
    ) -> tuple[bool, float | None]:
        """Return (allowed, optional_crawl_delay_seconds) for `url`."""
        if not self.respect_robots_txt:
            return True, None

        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        async with self._lock:
            if origin not in self._parsers:
                self._parsers[origin] = await self._load_parser(client, origin)
            parser = self._parsers[origin]

        if parser is None:
            return True, None

        allowed = parser.can_fetch(self.user_agent, url)
        delay = parser.crawl_delay(self.user_agent)
        crawl_delay = min(float(delay), 10.0) if delay is not None else None
        return allowed, crawl_delay

    async def _load_parser(
        self,
        client: httpx.AsyncClient,
        origin: str,
    ) -> RobotFileParser | None:
        robots_url = f"{origin}/robots.txt"
        try:
            response = await client.get(robots_url)
        except httpx.HTTPError:
            return None

        if response.status_code >= 400:
            return None

        parser = RobotFileParser()
        parser.set_url(robots_url)
        parser.parse(response.text.splitlines())
        return parser


def _parse_retry_after(header_value: str | None, max_wait: float) -> float | None:
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
    except ValueError:
        return None
    return max(0.0, min(seconds, max_wait))


def _compute_backoff(
    attempt_index: int,
    config: CrawlerConfig,
    retry_after_header: str | None = None,
) -> float:
    retry_after = _parse_retry_after(retry_after_header, config.backoff_max_seconds)
    if retry_after is not None:
        return retry_after
    base_delay = min(
        config.backoff_base_seconds * (2**attempt_index),
        config.backoff_max_seconds,
    )
    jitter = random.uniform(0.0, config.jitter_ratio * base_delay)
    return base_delay + jitter


class ResumableCrawler:
    """Polite, checkpointed crawler supporting slice limits, retries, and resume."""

    def __init__(
        self,
        db: Session,
        config: CrawlerConfig | None = None,
        *,
        sleep_fn: SleepFn = asyncio.sleep,
        async_transport: httpx.AsyncBaseTransport | None = None,
        sync_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.db = db
        self.config = config or CrawlerConfig.from_settings()
        self.manifest_store = ManifestStore(db)
        self._sleep_fn = sleep_fn
        self._async_transport = async_transport
        self._sync_transport = sync_transport

    def run(
        self,
        *,
        sitemap_url: str = DEFAULT_SITEMAP_URL,
        source_label: str = "brilliant-directories",
        resume_run_id: str | None = None,
        article_only: bool = True,
        mark_missing_removed: bool = True,
    ) -> CrawlRunReport:
        """Execute a new crawl slice or resume an interrupted run synchronously."""
        return asyncio.run(
            self.arun(
                sitemap_url=sitemap_url,
                source_label=source_label,
                resume_run_id=resume_run_id,
                article_only=article_only,
                mark_missing_removed=mark_missing_removed,
            )
        )

    async def arun(
        self,
        *,
        sitemap_url: str = DEFAULT_SITEMAP_URL,
        source_label: str = "brilliant-directories",
        resume_run_id: str | None = None,
        article_only: bool = True,
        mark_missing_removed: bool = True,
    ) -> CrawlRunReport:
        """Execute a new crawl slice or resume an interrupted run asynchronously."""
        sync_summary: ManifestSyncResult | None = None
        resumed = resume_run_id is not None

        if resume_run_id is not None:
            run_record = self.db.get(IngestionRunRecord, resume_run_id)
            if run_record is None:
                raise ValueError(f"Ingestion run '{resume_run_id}' does not exist.")
            run_record.status = IngestionJobStatus.RUNNING.value
            run_record.error_message = None
            self.db.commit()

            incomplete_checkpoints = self.manifest_store.get_run_checkpoints(
                run_record.id,
                only_incomplete=True,
            )
            urls_to_process = [cp.url for cp in incomplete_checkpoints]
            effective_source_label = run_record.source_label
            effective_sitemap_url = (
                run_record.seed_urls[0] if run_record.seed_urls else sitemap_url
            )
        else:
            discovery = self._discover_sitemap(
                sitemap_url=sitemap_url,
                article_only=article_only,
            )
            sync_summary = self.manifest_store.sync_sitemap(
                discovery.entries,
                source_label=source_label,
                mark_missing_removed=mark_missing_removed,
            )
            selected_entries = self.manifest_store.select_urls_to_crawl(
                source_label=source_label,
                limit=self.config.max_pages,
                include_retryable=True,
            )
            urls_to_process = [entry.url for entry in selected_entries]

            run_record = IngestionRunRecord(
                status=IngestionJobStatus.RUNNING.value,
                source_label=source_label,
                seed_urls=[discovery.sitemap_url],
                full_refresh=False,
                max_pages=self.config.max_pages,
                dry_run=False,
                pages_discovered=discovery.stats.unique_article_count,
            )
            self.db.add(run_record)
            self.db.commit()
            self.db.refresh(run_record)

            self.manifest_store.ensure_run_checkpoints(run_record.id, urls_to_process)
            effective_source_label = source_label
            effective_sitemap_url = discovery.sitemap_url

        outcomes = await self._crawl_urls(run_id=run_record.id, urls=urls_to_process)

        fetched_count = sum(1 for o in outcomes if o.crawl_status == CrawlItemStatus.FETCHED)
        skipped_unchanged_count = sum(
            1 for o in outcomes if o.crawl_status == CrawlItemStatus.SKIPPED_UNCHANGED
        )
        skipped_robots_count = sum(
            1 for o in outcomes if o.crawl_status == CrawlItemStatus.SKIPPED_ROBOTS
        )
        failed_retryable_count = sum(
            1 for o in outcomes if o.crawl_status == CrawlItemStatus.FAILED_RETRYABLE
        )
        failed_permanent_count = sum(
            1 for o in outcomes if o.crawl_status == CrawlItemStatus.FAILED_PERMANENT
        )
        total_attempts = sum(o.attempt_count for o in outcomes)

        run_record.pages_indexed += fetched_count + skipped_unchanged_count
        run_record.status = IngestionJobStatus.COMPLETED.value
        run_record.completed_at = utcnow()
        self.db.commit()
        self.db.refresh(run_record)

        manifest_counts = self.manifest_store.get_status_counts(
            source_label=effective_source_label
        )
        return CrawlRunReport(
            run_id=run_record.id,
            source_label=effective_source_label,
            sitemap_url=effective_sitemap_url,
            resumed=resumed,
            status=run_record.status,
            slice_limit=self.config.max_pages,
            selected_count=len(urls_to_process),
            fetched_count=fetched_count,
            skipped_unchanged_count=skipped_unchanged_count,
            skipped_robots_count=skipped_robots_count,
            failed_retryable_count=failed_retryable_count,
            failed_permanent_count=failed_permanent_count,
            total_attempts=total_attempts,
            sync_summary=sync_summary,
            manifest_counts=manifest_counts,
            outcomes=outcomes,
        )

    def _discover_sitemap(
        self,
        *,
        sitemap_url: str,
        article_only: bool,
    ) -> SitemapDiscoveryResult:
        if self._sync_transport is not None:
            with httpx.Client(
                transport=self._sync_transport,
                headers={"User-Agent": self.config.user_agent},
                timeout=self.config.request_timeout_seconds,
                follow_redirects=True,
            ) as client:
                return fetch_sitemap_entries(
                    sitemap_url,
                    client=client,
                    user_agent=self.config.user_agent,
                    timeout_seconds=self.config.request_timeout_seconds,
                    article_only=article_only,
                )

        return fetch_sitemap_entries(
            sitemap_url,
            user_agent=self.config.user_agent,
            timeout_seconds=self.config.request_timeout_seconds,
            article_only=article_only,
        )

    async def _crawl_urls(
        self,
        *,
        run_id: str,
        urls: list[str],
    ) -> list[PageFetchOutcome]:
        if not urls:
            return []

        semaphore = asyncio.Semaphore(self.config.max_concurrent_requests)
        rate_limiter = _AsyncRateLimiter(
            self.config.rate_limit_seconds,
            sleep_fn=self._sleep_fn,
        )
        robots_cache = _RobotsPolicyCache(
            user_agent=self.config.user_agent,
            respect_robots_txt=self.config.respect_robots_txt,
        )
        db_lock = asyncio.Lock()

        async with httpx.AsyncClient(
            transport=self._async_transport,
            headers={
                "User-Agent": self.config.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
            timeout=self.config.request_timeout_seconds,
            follow_redirects=True,
        ) as client:
            tasks = [
                self._process_single_url(
                    run_id=run_id,
                    url=url,
                    client=client,
                    semaphore=semaphore,
                    rate_limiter=rate_limiter,
                    robots_cache=robots_cache,
                    db_lock=db_lock,
                )
                for url in urls
            ]
            return list(await asyncio.gather(*tasks))

    async def _process_single_url(
        self,
        *,
        run_id: str,
        url: str,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        rate_limiter: _AsyncRateLimiter,
        robots_cache: _RobotsPolicyCache,
        db_lock: asyncio.Lock,
    ) -> PageFetchOutcome:
        async with semaphore:
            allowed, robots_delay = await robots_cache.is_allowed(client, url)
            if not allowed:
                outcome = PageFetchOutcome(
                    url=url,
                    crawl_status=CrawlItemStatus.SKIPPED_ROBOTS,
                    attempt_count=0,
                    error_detail="Disallowed by robots.txt",
                )
                async with db_lock:
                    self.manifest_store.record_page_outcome(
                        run_id=run_id,
                        url=url,
                        crawl_status=outcome.crawl_status,
                        attempt_count=outcome.attempt_count,
                        error_detail=outcome.error_detail,
                    )
                return outcome

            async with db_lock:
                manifest_entry: ManifestEntryRecord | None = self.db.get(ManifestEntryRecord, url)
                etag = manifest_entry.etag if manifest_entry else None
                last_modified = manifest_entry.last_modified_header if manifest_entry else None
                prev_sha256 = manifest_entry.content_sha256 if manifest_entry else None

            outcome = await self._fetch_with_retries(
                client=client,
                url=url,
                rate_limiter=rate_limiter,
                robots_delay=robots_delay,
                etag=etag,
                last_modified=last_modified,
                prev_sha256=prev_sha256,
            )

            async with db_lock:
                self.manifest_store.record_page_outcome(
                    run_id=run_id,
                    url=url,
                    crawl_status=outcome.crawl_status,
                    attempt_count=outcome.attempt_count,
                    http_status=outcome.http_status,
                    error_detail=outcome.error_detail,
                    etag=outcome.etag,
                    last_modified_header=outcome.last_modified_header,
                    content_sha256=outcome.content_sha256,
                    payload_bytes=outcome.payload_bytes,
                    raw_payload=outcome.raw_payload,
                )
            return outcome

    async def _fetch_with_retries(
        self,
        *,
        client: httpx.AsyncClient,
        url: str,
        rate_limiter: _AsyncRateLimiter,
        robots_delay: float | None,
        etag: str | None,
        last_modified: str | None,
        prev_sha256: str | None,
    ) -> PageFetchOutcome:
        headers: dict[str, str] = {}
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified

        max_attempts = self.config.max_retries + 1
        last_http_status: int | None = None
        last_error: str | None = None

        for attempt in range(max_attempts):
            await rate_limiter.wait_turn(min_interval_override=robots_delay)
            try:
                response = await client.get(url, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.config.max_retries:
                    await self._sleep_fn(_compute_backoff(attempt, self.config))
                    continue
                return PageFetchOutcome(
                    url=url,
                    crawl_status=CrawlItemStatus.FAILED_RETRYABLE,
                    attempt_count=attempt + 1,
                    http_status=last_http_status,
                    error_detail=last_error,
                )

            last_http_status = response.status_code

            if response.status_code == 304:
                return PageFetchOutcome(
                    url=url,
                    crawl_status=CrawlItemStatus.SKIPPED_UNCHANGED,
                    attempt_count=attempt + 1,
                    http_status=304,
                    etag=response.headers.get("ETag") or etag,
                    last_modified_header=response.headers.get("Last-Modified") or last_modified,
                    content_sha256=prev_sha256,
                )

            if 200 <= response.status_code < 300:
                payload_text = response.text
                payload_bytes = len(response.content)
                content_sha256 = hashlib.sha256(response.content).hexdigest()
                if prev_sha256 and content_sha256 == prev_sha256:
                    return PageFetchOutcome(
                        url=url,
                        crawl_status=CrawlItemStatus.SKIPPED_UNCHANGED,
                        attempt_count=attempt + 1,
                        http_status=response.status_code,
                        etag=response.headers.get("ETag") or etag,
                        last_modified_header=(
                            response.headers.get("Last-Modified") or last_modified
                        ),
                        content_sha256=content_sha256,
                        payload_bytes=payload_bytes,
                    )
                return PageFetchOutcome(
                    url=url,
                    crawl_status=CrawlItemStatus.FETCHED,
                    attempt_count=attempt + 1,
                    http_status=response.status_code,
                    etag=response.headers.get("ETag"),
                    last_modified_header=response.headers.get("Last-Modified"),
                    content_sha256=content_sha256,
                    payload_bytes=payload_bytes,
                    raw_payload=payload_text,
                )

            if response.status_code in RETRYABLE_STATUS_CODES or response.status_code >= 500:
                last_error = f"HTTP {response.status_code}"
                if attempt < self.config.max_retries:
                    delay = _compute_backoff(
                        attempt,
                        self.config,
                        retry_after_header=response.headers.get("Retry-After"),
                    )
                    await self._sleep_fn(delay)
                    continue
                return PageFetchOutcome(
                    url=url,
                    crawl_status=CrawlItemStatus.FAILED_RETRYABLE,
                    attempt_count=attempt + 1,
                    http_status=response.status_code,
                    error_detail=last_error,
                )

            # Non-retryable 4xx (e.g., 400, 401, 403, 404, 410): isolate immediately.
            return PageFetchOutcome(
                url=url,
                crawl_status=CrawlItemStatus.FAILED_PERMANENT,
                attempt_count=attempt + 1,
                http_status=response.status_code,
                error_detail=f"Permanent HTTP {response.status_code}",
            )

        return PageFetchOutcome(
            url=url,
            crawl_status=CrawlItemStatus.FAILED_RETRYABLE,
            attempt_count=max_attempts,
            http_status=last_http_status,
            error_detail=last_error,
        )
