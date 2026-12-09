"""Tests for persistent ingestion manifest state transitions across restarts."""

from __future__ import annotations

from sqlalchemy.orm import Session, sessionmaker

from ingestion.manifest import CrawlItemStatus, ManifestState, ManifestStore
from ingestion.sitemap import SitemapEntry


def test_manifest_tracks_new_changed_unchanged_and_removed_across_sessions(
    db_session_factory: sessionmaker[Session],
) -> None:
    url_a = "https://docs.example.com/support/solutions/articles/1-a"
    url_b = "https://docs.example.com/support/solutions/articles/2-b"
    url_c = "https://docs.example.com/support/solutions/articles/3-c"

    # Run 1: initial discovery and ingestion of 2 URLs
    with db_session_factory() as session:
        store = ManifestStore(session)
        sync1 = store.sync_sitemap(
            [
                SitemapEntry(url=url_a, lastmod="2026-12-01T00:00:00Z"),
                SitemapEntry(url=url_b, lastmod="2026-12-01T00:00:00Z"),
            ],
            source_label="test-source",
        )
        assert sync1.new_count == 2
        assert sync1.changed_count == 0
        assert sync1.unchanged_count == 0
        assert sync1.removed_count == 0

        store.ensure_run_checkpoints("run-1", [url_a, url_b])
        store.record_page_outcome(
            run_id="run-1",
            url=url_a,
            crawl_status=CrawlItemStatus.FETCHED,
            attempt_count=1,
            http_status=200,
            content_sha256="hash-a",
            payload_bytes=10,
            raw_payload="<html>A</html>",
        )
        store.record_page_outcome(
            run_id="run-1",
            url=url_b,
            crawl_status=CrawlItemStatus.FETCHED,
            attempt_count=1,
            http_status=200,
            content_sha256="hash-b",
            payload_bytes=10,
            raw_payload="<html>B</html>",
        )

    # Run 2 (fresh session / simulated restart):
    # - url_a: same lastmod -> unchanged
    # - url_b: removed from sitemap -> removed
    # - url_c: brand new -> new
    with db_session_factory() as session:
        store = ManifestStore(session)
        sync2 = store.sync_sitemap(
            [
                SitemapEntry(url=url_a, lastmod="2026-12-01T00:00:00Z"),
                SitemapEntry(url=url_c, lastmod="2026-12-02T00:00:00Z"),
            ],
            source_label="test-source",
        )
        assert sync2.unchanged_count == 1
        assert sync2.removed_count == 1
        assert sync2.new_count == 1
        assert sync2.changed_count == 0

        counts = store.get_status_counts(source_label="test-source")
        assert counts.unchanged == 1
        assert counts.removed == 1
        assert counts.new == 1

    # Run 3: url_a lastmod updates -> changed; url_b reappears -> changed
    with db_session_factory() as session:
        store = ManifestStore(session)
        sync3 = store.sync_sitemap(
            [
                SitemapEntry(url=url_a, lastmod="2026-12-10T00:00:00Z"),
                SitemapEntry(url=url_b, lastmod="2026-12-01T00:00:00Z"),
                SitemapEntry(url=url_c, lastmod="2026-12-02T00:00:00Z"),
            ],
            source_label="test-source",
        )
        assert sync3.changed_count == 2
        assert sync3.new_count == 1
        assert sync3.removed_count == 0

        selected = store.select_urls_to_crawl(source_label="test-source", limit=10)
        assert {item.url for item in selected} == {url_a, url_b, url_c}
        assert all(
            item.state in {ManifestState.NEW.value, ManifestState.CHANGED.value}
            for item in selected
        )
