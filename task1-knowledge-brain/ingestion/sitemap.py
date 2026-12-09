"""Sitemap fetching, XML parsing (including sitemap indexes), URL normalization, and deduplication."""

from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit, urlunsplit
import xml.etree.ElementTree as ET

import httpx

DEFAULT_SITEMAP_URL = "https://support.brilliantdirectories.com/support/sitemap.xml"
DEFAULT_ARTICLE_PATH_MARKER = "/articles/"


@dataclass(frozen=True, slots=True)
class SitemapEntry:
    """Normalized URL and metadata extracted from a sitemap."""

    url: str
    lastmod: str | None = None
    changefreq: str | None = None
    priority: str | None = None


@dataclass(slots=True)
class SitemapParseStats:
    """Diagnostic counters from parsing one or more sitemap documents."""

    sitemaps_fetched: int = 0
    raw_url_count: int = 0
    invalid_urls_skipped: int = 0
    non_article_filtered: int = 0
    duplicates_removed: int = 0
    unique_article_count: int = 0


@dataclass(slots=True)
class SitemapParseResult:
    """Parsed entries or child sitemap links from a single XML sitemap."""

    entries: list[SitemapEntry] = field(default_factory=list)
    child_sitemaps: list[str] = field(default_factory=list)
    raw_url_count: int = 0
    invalid_urls_skipped: int = 0
    non_article_filtered: int = 0
    duplicates_removed: int = 0


@dataclass(slots=True)
class SitemapDiscoveryResult:
    """Aggregated entries and statistics from fetching a sitemap tree."""

    sitemap_url: str
    entries: list[SitemapEntry]
    stats: SitemapParseStats


def _local_name(tag: str) -> str:
    """Return XML local tag name without namespace prefix."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _child_text(element: ET.Element, child_name: str) -> str | None:
    """Return stripped text of the first direct child matching local tag name."""
    for child in element:
        if _local_name(child.tag) == child_name and child.text:
            value = child.text.strip()
            if value:
                return value
    return None


def normalize_url(raw_url: str, base_url: str | None = None) -> str | None:
    """Validate and canonicalize an HTTP(S) URL; return None if invalid."""
    candidate = raw_url.strip()
    if not candidate:
        return None

    if base_url:
        candidate = urljoin(base_url, candidate)

    try:
        parts = urlsplit(candidate)
    except ValueError:
        return None

    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        return None

    hostname = (parts.hostname or "").lower()
    if not hostname:
        return None

    port = parts.port
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None

    netloc = f"{hostname}:{port}" if port is not None else hostname
    if ":" in hostname and not hostname.startswith("["):
        netloc = f"[{hostname}]:{port}" if port is not None else f"[{hostname}]"

    path = parts.path or "/"
    if len(path) > 1:
        path = path.rstrip("/") or "/"

    return urlunsplit((scheme, netloc, path, parts.query, ""))


def is_article_url(url: str, article_path_marker: str = DEFAULT_ARTICLE_PATH_MARKER) -> bool:
    """Return True when the normalized URL path points to a knowledge-base article."""
    path = urlsplit(url).path.lower()
    return article_path_marker.lower() in path


def _prefer_entry(existing: SitemapEntry, incoming: SitemapEntry) -> SitemapEntry:
    """Merge duplicate sitemap entries, preserving non-empty and newer lastmod metadata."""
    lastmod = existing.lastmod
    if incoming.lastmod and (not lastmod or incoming.lastmod > lastmod):
        lastmod = incoming.lastmod

    return SitemapEntry(
        url=existing.url,
        lastmod=lastmod,
        changefreq=incoming.changefreq or existing.changefreq,
        priority=incoming.priority or existing.priority,
    )


def parse_sitemap_xml(
    xml_content: str,
    *,
    base_url: str | None = None,
    article_only: bool = True,
    article_path_marker: str = DEFAULT_ARTICLE_PATH_MARKER,
) -> SitemapParseResult:
    """Parse a `<urlset>` or `<sitemapindex>` XML document into normalized entries."""
    root = ET.fromstring(xml_content.strip())
    root_name = _local_name(root.tag)
    result = SitemapParseResult()

    if root_name == "sitemapindex":
        seen_children: set[str] = set()
        for child in root:
            if _local_name(child.tag) != "sitemap":
                continue
            loc = _child_text(child, "loc")
            if not loc:
                result.invalid_urls_skipped += 1
                continue
            normalized = normalize_url(loc, base_url=base_url)
            if not normalized:
                result.invalid_urls_skipped += 1
                continue
            if normalized in seen_children:
                result.duplicates_removed += 1
                continue
            seen_children.add(normalized)
            result.child_sitemaps.append(normalized)
        return result

    if root_name != "urlset":
        raise ValueError(f"Unsupported sitemap root element: <{root_name}>")

    deduped: dict[str, SitemapEntry] = {}
    for child in root:
        if _local_name(child.tag) != "url":
            continue
        result.raw_url_count += 1
        loc = _child_text(child, "loc")
        if not loc:
            result.invalid_urls_skipped += 1
            continue
        normalized = normalize_url(loc, base_url=base_url)
        if not normalized:
            result.invalid_urls_skipped += 1
            continue
        if article_only and not is_article_url(normalized, article_path_marker=article_path_marker):
            result.non_article_filtered += 1
            continue

        entry = SitemapEntry(
            url=normalized,
            lastmod=_child_text(child, "lastmod"),
            changefreq=_child_text(child, "changefreq"),
            priority=_child_text(child, "priority"),
        )
        if normalized in deduped:
            result.duplicates_removed += 1
            deduped[normalized] = _prefer_entry(deduped[normalized], entry)
        else:
            deduped[normalized] = entry

    result.entries = list(deduped.values())
    return result


def fetch_sitemap_entries(
    sitemap_url: str = DEFAULT_SITEMAP_URL,
    *,
    client: httpx.Client | None = None,
    user_agent: str = "BusinessLabsTechConsultantBot/0.1",
    timeout_seconds: float = 20.0,
    article_only: bool = True,
    article_path_marker: str = DEFAULT_ARTICLE_PATH_MARKER,
    max_depth: int = 3,
) -> SitemapDiscoveryResult:
    """Fetch and recursively parse a sitemap URL (supporting nested sitemap indexes)."""
    normalized_root = normalize_url(sitemap_url)
    if not normalized_root:
        raise ValueError(f"Invalid sitemap URL: {sitemap_url!r}")

    stats = SitemapParseStats()
    deduped: dict[str, SitemapEntry] = {}
    visited: set[str] = set()

    owns_client = client is None
    active_client = client or httpx.Client(
        headers={"User-Agent": user_agent, "Accept": "application/xml, text/xml;q=0.9, */*;q=0.8"},
        timeout=timeout_seconds,
        follow_redirects=True,
    )

    try:
        queue: list[tuple[str, int]] = [(normalized_root, 0)]
        while queue:
            current_url, depth = queue.pop(0)
            if current_url in visited or depth > max_depth:
                continue
            visited.add(current_url)

            response = active_client.get(current_url)
            response.raise_for_status()
            stats.sitemaps_fetched += 1

            parsed = parse_sitemap_xml(
                response.text,
                base_url=current_url,
                article_only=article_only,
                article_path_marker=article_path_marker,
            )
            stats.raw_url_count += parsed.raw_url_count
            stats.invalid_urls_skipped += parsed.invalid_urls_skipped
            stats.non_article_filtered += parsed.non_article_filtered
            stats.duplicates_removed += parsed.duplicates_removed

            for child_url in parsed.child_sitemaps:
                if child_url not in visited:
                    queue.append((child_url, depth + 1))

            for entry in parsed.entries:
                if entry.url in deduped:
                    stats.duplicates_removed += 1
                    deduped[entry.url] = _prefer_entry(deduped[entry.url], entry)
                else:
                    deduped[entry.url] = entry
    finally:
        if owns_client:
            active_client.close()

    entries = sorted(deduped.values(), key=lambda item: item.url)
    stats.unique_article_count = len(entries)
    return SitemapDiscoveryResult(
        sitemap_url=normalized_root,
        entries=entries,
        stats=stats,
    )
