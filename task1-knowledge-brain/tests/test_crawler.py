"""Tests for polite crawler controls, retries, isolation, resume, and idempotency."""

from __future__ import annotations

import httpx
from sqlalchemy.orm import Session, sessionmaker

from app.models import IngestionRunRecord, ManifestEntryRecord
from ingestion.crawler import CrawlerConfig, ResumableCrawler
from ingestion.manifest import CrawlItemStatus, ManifestStore
from ingestion.sitemap import SitemapEntry


def _build_sitemap_xml(urls: list[str], lastmod: str = "2026-12-01T00:00:00+00:00") -> str:
    items = "\n".join(
        f"  <url><loc>{url}</loc><lastmod>{lastmod}</lastmod></url>" for url in urls
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{items}\n"
        "</urlset>"
    )


async def _noop_sleep(_seconds: float) -> None:
    return None


def test_crawler_respects_slice_limit_robots_retries_and_idempotency(
    db_session_factory: sessionmaker[Session],
) -> None:
    base = "https://support.example.com"
    sitemap_url = f"{base}/support/sitemap.xml"
    article_urls = [
        f"{base}/support/solutions/articles/{idx:02d}-topic" for idx in range(1, 21)
    ]
    # Make #02 disallowed by robots, #03 flaky (503 twice then 200), #04 permanent 404
    disallowed_url = article_urls[1]
    flaky_url = article_urls[2]
    missing_url = article_urls[3]

    sitemap_xml = _build_sitemap_xml(article_urls)
    robots_txt = (
        "User-agent: *\n"
        f"Disallow: /support/solutions/articles/02-topic\n"
    )

    attempt_counts: dict[str, int] = {}
    observed_user_agents: set[str] = set()

    def sync_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == sitemap_url:
            return httpx.Response(200, text=sitemap_xml)
        return httpx.Response(404)

    async def async_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        observed_user_agents.add(request.headers.get("User-Agent", ""))
        if url == f"{base}/robots.txt":
            return httpx.Response(200, text=robots_txt)

        attempt_counts[url] = attempt_counts.get(url, 0) + 1
        if url == flaky_url and attempt_counts[url] <= 2:
            return httpx.Response(503)
        if url == missing_url:
            return httpx.Response(404)
        return httpx.Response(200, text=f"<html><body>Article {url}</body></html>")

    config = CrawlerConfig(
        max_pages=15,
        max_concurrent_requests=2,
        rate_limit_seconds=0.0,
        max_retries=3,
        backoff_base_seconds=0.01,
        backoff_max_seconds=0.05,
        user_agent="TestConsultantBot/1.0",
        respect_robots_txt=True,
    )

    with db_session_factory() as session:
        crawler = ResumableCrawler(
            db=session,
            config=config,
            sleep_fn=_noop_sleep,
            sync_transport=httpx.MockTransport(sync_handler),
            async_transport=httpx.MockTransport(async_handler),
        )
        report1 = crawler.run(sitemap_url=sitemap_url, source_label="bd-test")

        assert report1.selected_count == 15
        assert report1.skipped_robots_count == 1
        assert report1.failed_permanent_count == 1
        assert report1.fetched_count == 13
        assert report1.failed_retryable_count == 0
        assert attempt_counts.get(disallowed_url, 0) == 0
        assert attempt_counts[flaky_url] == 3  # 2 retries + 1 success
        assert attempt_counts[missing_url] == 1  # permanent 404 not retried
        assert "TestConsultantBot/1.0" in observed_user_agents
        assert report1.manifest_counts.total == 20
        assert report1.manifest_counts.unchanged == 13
        assert report1.manifest_counts.new == 7  # 5 unselected + 1 robots + 1 permanent 404

    # Second run against a 15-URL sitemap containing only the first 15 URLs:
    # The 13 fetched pages are unchanged (idempotent skip), #02/#04 remain isolated/non-fetched.
    attempt_counts.clear()
    first_15_xml = _build_sitemap_xml(article_urls[:15])

    def sync_handler_15(request: httpx.Request) -> httpx.Response:
        if str(request.url) == sitemap_url:
            return httpx.Response(200, text=first_15_xml)
        return httpx.Response(404)

    with db_session_factory() as session:
        crawler2 = ResumableCrawler(
            db=session,
            config=config,
            sleep_fn=_noop_sleep,
            sync_transport=httpx.MockTransport(sync_handler_15),
            async_transport=httpx.MockTransport(async_handler),
        )
        report2 = crawler2.run(sitemap_url=sitemap_url, source_label="bd-test")

        # 13 unchanged skipped during selection, 1 permanent 404 skipped, 1 robots-disallowed left
        assert report2.fetched_count == 0
        assert report2.manifest_counts.unchanged == 13
        assert report2.manifest_counts.removed == 5
        # None of the 13 unchanged URLs were re-fetched
        for fetched_url in [u for u in article_urls[:15] if u not in {disallowed_url, missing_url}]:
            assert attempt_counts.get(fetched_url, 0) == 0


def test_crawler_resumes_interrupted_run_from_checkpoints(
    db_session_factory: sessionmaker[Session],
) -> None:
    base = "https://support.example.com"
    urls = [f"{base}/support/solutions/articles/{idx:02d}-resume" for idx in range(1, 6)]

    # Simulate an interrupted run where URLs 1-2 completed and URLs 3-5 are still pending
    with db_session_factory() as session:
        store = ManifestStore(session)
        store.sync_sitemap(
            [SitemapEntry(url=u, lastmod="2026-12-01T00:00:00Z") for u in urls],
            source_label="resume-test",
        )
        run_record = IngestionRunRecord(
            status="running",
            source_label="resume-test",
            seed_urls=[f"{base}/support/sitemap.xml"],
            max_pages=5,
            dry_run=False,
            pages_discovered=5,
            pages_indexed=2,
        )
        session.add(run_record)
        session.commit()
        session.refresh(run_record)
        run_id = run_record.id

        store.ensure_run_checkpoints(run_id, urls)
        for completed_url in urls[:2]:
            store.record_page_outcome(
                run_id=run_id,
                url=completed_url,
                crawl_status=CrawlItemStatus.FETCHED,
                attempt_count=1,
                http_status=200,
                content_sha256="done",
                payload_bytes=12,
                raw_payload="<html>ok</html>",
            )

    fetched_on_resume: list[str] = []

    async def resume_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == f"{base}/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        fetched_on_resume.append(url)
        return httpx.Response(200, text=f"<html>{url}</html>")

    config = CrawlerConfig(
        max_pages=5,
        max_concurrent_requests=2,
        rate_limit_seconds=0.0,
        max_retries=1,
        respect_robots_txt=True,
    )

    with db_session_factory() as session:
        crawler = ResumableCrawler(
            db=session,
            config=config,
            sleep_fn=_noop_sleep,
            async_transport=httpx.MockTransport(resume_handler),
        )
        report = crawler.run(resume_run_id=run_id)

        assert report.resumed is True
        assert report.status == "completed"
        assert report.selected_count == 3
        assert report.fetched_count == 3
        assert set(fetched_on_resume) == set(urls[2:])
        assert report.manifest_counts.unchanged == 5

        entry_3 = session.get(ManifestEntryRecord, urls[2])
        assert entry_3 is not None
        assert entry_3.raw_payload == f"<html>{urls[2]}</html>"
