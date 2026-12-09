"""Unit tests for sitemap parsing, nested sitemapindex traversal, and URL normalization."""

from __future__ import annotations

import httpx

from ingestion.sitemap import fetch_sitemap_entries, normalize_url, parse_sitemap_xml


def test_normalize_url_canonicalizes_and_validates() -> None:
    assert (
        normalize_url("HTTPS://Support.BrilliantDirectories.COM:443/support/solutions/articles/1-a/#top")
        == "https://support.brilliantdirectories.com/support/solutions/articles/1-a"
    )
    assert (
        normalize_url("https://example.com/support/solutions/articles/2-b/")
        == "https://example.com/support/solutions/articles/2-b"
    )
    assert normalize_url("mailto:support@example.com") is None
    assert normalize_url("javascript:void(0)") is None
    assert normalize_url("   ") is None


def test_parse_sitemap_urlset_filters_non_articles_and_deduplicates() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url>
        <loc>https://support.brilliantdirectories.com/support/home</loc>
        <lastmod>2026-12-06T08:01:04+00:00</lastmod>
      </url>
      <url>
        <loc>https://support.brilliantdirectories.com/support/solutions/12000001358</loc>
        <lastmod>2026-12-06T08:01:04+00:00</lastmod>
      </url>
      <url>
        <loc>https://support.brilliantdirectories.com/support/solutions/articles/100-setup</loc>
        <lastmod>2026-11-01T10:00:00+00:00</lastmod>
      </url>
      <url>
        <loc>HTTPS://support.brilliantdirectories.com/support/solutions/articles/100-setup/#sec</loc>
        <lastmod>2026-12-01T10:00:00+00:00</lastmod>
      </url>
      <url>
        <loc>ftp://invalid.example.com/articles/ignored</loc>
      </url>
    </urlset>
    """
    parsed = parse_sitemap_xml(xml, article_only=True)
    assert parsed.raw_url_count == 5
    assert parsed.non_article_filtered == 2
    assert parsed.invalid_urls_skipped == 1
    assert parsed.duplicates_removed == 1
    assert len(parsed.entries) == 1
    assert (
        parsed.entries[0].url
        == "https://support.brilliantdirectories.com/support/solutions/articles/100-setup"
    )
    assert parsed.entries[0].lastmod == "2026-12-01T10:00:00+00:00"


def test_fetch_sitemap_entries_handles_nested_sitemapindex() -> None:
    index_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <sitemap><loc>https://docs.example.com/sitemap-a.xml</loc></sitemap>
      <sitemap><loc>https://docs.example.com/sitemap-b.xml</loc></sitemap>
    </sitemapindex>
    """
    child_a = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url>
        <loc>https://docs.example.com/support/solutions/articles/1-alpha</loc>
        <lastmod>2026-12-01T00:00:00+00:00</lastmod>
      </url>
    </urlset>
    """
    child_b = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url>
        <loc>https://docs.example.com/support/solutions/articles/2-beta</loc>
        <lastmod>2026-12-02T00:00:00+00:00</lastmod>
      </url>
      <url>
        <loc>https://docs.example.com/support/solutions/articles/1-alpha</loc>
        <lastmod>2026-12-05T00:00:00+00:00</lastmod>
      </url>
    </urlset>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        mapping = {
            "https://docs.example.com/sitemap.xml": index_xml,
            "https://docs.example.com/sitemap-a.xml": child_a,
            "https://docs.example.com/sitemap-b.xml": child_b,
        }
        body = mapping.get(str(request.url))
        if body is None:
            return httpx.Response(404)
        return httpx.Response(200, text=body)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        discovery = fetch_sitemap_entries("https://docs.example.com/sitemap.xml", client=client)

    assert discovery.stats.sitemaps_fetched == 3
    assert discovery.stats.duplicates_removed == 1
    assert discovery.stats.unique_article_count == 2
    assert [e.url for e in discovery.entries] == [
        "https://docs.example.com/support/solutions/articles/1-alpha",
        "https://docs.example.com/support/solutions/articles/2-beta",
    ]
    assert discovery.entries[0].lastmod == "2026-12-05T00:00:00+00:00"
