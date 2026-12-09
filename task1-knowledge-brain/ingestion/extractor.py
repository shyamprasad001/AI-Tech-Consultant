"""HTML article cleaning, structural extraction, and image-context preservation."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import re
from typing import Literal
from urllib.parse import urljoin

from bs4 import BeautifulSoup, NavigableString, Tag
from pydantic import BaseModel, Field

NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "nav",
    "aside",
    "footer",
    "header",
    "form",
    "button",
    "select",
    "textarea",
    "input",
)

NOISE_SELECTORS = (
    ".sidebar",
    "#sidebar",
    ".nav",
    ".navbar",
    ".navigation",
    ".breadcrumb",
    ".breadcrumbs",
    ".footer",
    "#footer",
    ".site-footer",
    ".header",
    "#header",
    ".site-header",
    ".ad",
    ".ads",
    ".advertisement",
    ".advert",
    ".cookie-banner",
    ".cookie-notice",
    ".related-articles",
    ".article-list",
    ".feedback-widget",
    ".article-feedback",
    ".social-share",
    "[role='navigation']",
    "[role='banner']",
    "[role='contentinfo']",
    "[role='complementary']",
)

MAIN_CONTAINER_SELECTORS = (
    "article#article-body",
    "article.article-body",
    "article",
    "main",
    "[role='main']",
    "section.main",
    ".article-content",
    ".post-content",
    "#main-content",
)

ARTICLE_ID_PATTERN = re.compile(r"/articles/(\d+)")
WHITESPACE_PATTERN = re.compile(r"\s+")
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
CONTAINER_TAGS = {"div", "section", "article", "main", "figure", "center", "span"}


class HeadingNode(BaseModel):
    """Structured heading with hierarchical breadcrumb path."""

    level: int = Field(..., ge=1, le=6)
    text: str
    path: list[str] = Field(default_factory=list)


class ArticleList(BaseModel):
    """Ordered or unordered list extracted with normalized item text."""

    ordered: bool
    items: list[str] = Field(default_factory=list)
    text: str


class ArticleTable(BaseModel):
    """Structured table keeping headers attached to rows plus Markdown rendering."""

    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    markdown: str


class ExtractedImage(BaseModel):
    """Image/screenshot metadata linked to its inline position and surrounding text."""

    image_id: str
    image_index: int = Field(..., ge=0)
    inline_position: int = Field(..., ge=0)
    image_url: str
    alt_text: str | None = None
    caption: str | None = None
    section_heading: str | None = None
    heading_hierarchy: list[str] = Field(default_factory=list)
    preceding_text: str | None = None
    following_text: str | None = None
    surrounding_context: str = ""


class ContentBlock(BaseModel):
    """Ordered structural block within a normalized article."""

    block_index: int = Field(..., ge=0)
    block_type: Literal["heading", "paragraph", "list", "table", "code", "blockquote", "image"]
    text: str
    heading_level: int | None = None
    heading_hierarchy: list[str] = Field(default_factory=list)
    list_data: ArticleList | None = None
    table_data: ArticleTable | None = None
    image_data: ExtractedImage | None = None


class NormalizedArticle(BaseModel):
    """Clean, structured representation of a knowledge-base article independent of raw HTML."""

    article_id: str
    source_url: str
    article_title: str
    lastmod: str | None = None
    content_sha256: str
    ingested_at: datetime
    headings: list[HeadingNode] = Field(default_factory=list)
    tables: list[ArticleTable] = Field(default_factory=list)
    lists: list[ArticleList] = Field(default_factory=list)
    images: list[ExtractedImage] = Field(default_factory=list)
    blocks: list[ContentBlock] = Field(default_factory=list)
    body_text: str = ""


def _clean_text(value: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", value).strip()


def extract_article_id(source_url: str) -> str:
    """Extract numeric article ID from URL when present, else derive a deterministic ID."""
    match = ARTICLE_ID_PATTERN.search(source_url)
    if match:
        return match.group(1)
    digest = hashlib.sha256(source_url.encode("utf-8")).hexdigest()[:12]
    return f"art-{digest}"


def _select_main_container(soup: BeautifulSoup) -> Tag:
    for selector in MAIN_CONTAINER_SELECTORS:
        found = soup.select_one(selector)
        if found is not None:
            return found
    return soup.body if soup.body is not None else soup


def _strip_noise(soup: BeautifulSoup, protected_container: Tag) -> None:
    """Remove navigation, sidebars, footers, ads, scripts, and unrelated page chrome."""
    protected_ids = {id(protected_container)} | {id(parent) for parent in protected_container.parents}

    for tag_name in NOISE_TAGS:
        for el in list(soup.find_all(tag_name)):
            if id(el) not in protected_ids:
                el.decompose()

    for selector in NOISE_SELECTORS:
        for el in list(soup.select(selector)):
            if id(el) not in protected_ids:
                el.decompose()


def _extract_title(soup: BeautifulSoup, main_container: Tag) -> str:
    for selector in ("h1.post-title", "h1.heading", "h1"):
        heading = main_container.select_one(selector) or soup.select_one(selector)
        if heading:
            text = _clean_text(heading.get_text(" ", strip=True))
            if text:
                return text

    og_title = soup.select_one("meta[property='og:title']")
    if og_title and og_title.get("content"):
        text = _clean_text(str(og_title["content"]))
        if text:
            return text

    if soup.title:
        raw_title = _clean_text(soup.title.get_text(" ", strip=True))
        if raw_title:
            return raw_title.split(" | ")[0].strip()

    return "Untitled Article"


def _resolve_image_url(img_tag: Tag, source_url: str) -> str | None:
    for attr in ("src", "data-src", "data-original"):
        raw = img_tag.get(attr)
        if not raw:
            continue
        candidate = str(raw).strip()
        if not candidate or candidate.startswith("data:"):
            continue
        if img_tag.get("width") == "1" or img_tag.get("height") == "1":
            continue
        return urljoin(source_url, candidate)
    return None


def _extract_figcaption(img_tag: Tag) -> str | None:
    figure = img_tag.find_parent("figure")
    if figure is None:
        return None
    figcaption = figure.find("figcaption")
    if figcaption is None:
        return None
    text = _clean_text(figcaption.get_text(" ", strip=True))
    return text or None


def _parse_list(list_tag: Tag, *, indent: int = 0) -> tuple[bool, list[str], list[str]]:
    ordered = list_tag.name == "ol"
    flat_items: list[str] = []
    formatted_lines: list[str] = []
    counter = 1

    for li in list_tag.find_all("li", recursive=False):
        nested_lists = [child for child in li.find_all(["ul", "ol"], recursive=False)]
        text_parts: list[str] = []
        for child in li.children:
            if isinstance(child, NavigableString):
                text_parts.append(str(child))
            elif isinstance(child, Tag) and child.name not in {"ul", "ol"}:
                text_parts.append(child.get_text(" ", strip=True))
        item_text = _clean_text(" ".join(text_parts))

        prefix = f"{counter}. " if ordered else "- "
        pad = "  " * indent
        if item_text:
            flat_items.append(item_text)
            formatted_lines.append(f"{pad}{prefix}{item_text}")
            counter += 1

        for nested in nested_lists:
            _, sub_items, sub_lines = _parse_list(nested, indent=indent + 1)
            flat_items.extend(sub_items)
            formatted_lines.extend(sub_lines)

    return ordered, flat_items, formatted_lines


def _parse_table(table_tag: Tag) -> ArticleTable | None:
    headers: list[str] = []
    rows: list[list[str]] = []

    thead = table_tag.find("thead")
    header_tr_ids: set[int] = set()
    if thead is not None:
        first_tr = thead.find("tr")
        if first_tr is not None:
            headers = [_clean_text(cell.get_text(" ", strip=True)) for cell in first_tr.find_all(["th", "td"], recursive=False)]
            header_tr_ids.add(id(first_tr))

    all_trs = table_tag.find_all("tr")
    for idx, tr in enumerate(all_trs):
        if id(tr) in header_tr_ids:
            continue
        cells = tr.find_all(["th", "td"], recursive=False)
        if not cells:
            continue
        cell_texts = [_clean_text(cell.get_text(" ", strip=True)) for cell in cells]
        if not any(cell_texts):
            continue

        if idx == 0 and not headers and all(cell.name == "th" for cell in cells):
            headers = cell_texts
            continue
        rows.append(cell_texts)

    if not headers and not rows:
        return None

    col_count = max([len(headers), *(len(r) for r in rows)], default=0)
    if col_count == 0:
        return None

    norm_headers = headers + [""] * (col_count - len(headers)) if headers else []
    norm_rows = [r + [""] * (col_count - len(r)) for r in rows]

    md_lines: list[str] = []
    if norm_headers:
        md_lines.append("| " + " | ".join(norm_headers) + " |")
        md_lines.append("| " + " | ".join("---" for _ in norm_headers) + " |")
    elif norm_rows:
        # Render Markdown separator cleanly even for headerless tables
        md_lines.append("| " + " | ".join(norm_rows[0]) + " |")
        md_lines.append("| " + " | ".join("---" for _ in norm_rows[0]) + " |")
        for row in norm_rows[1:]:
            md_lines.append("| " + " | ".join(row) + " |")
        return ArticleTable(headers=[], rows=norm_rows, markdown="\n".join(md_lines))

    for row in norm_rows:
        md_lines.append("| " + " | ".join(row) + " |")

    return ArticleTable(
        headers=norm_headers,
        rows=norm_rows,
        markdown="\n".join(md_lines),
    )


INLINE_TEXT_TAGS = {
    "a",
    "abbr",
    "b",
    "br",
    "cite",
    "code",
    "em",
    "i",
    "kbd",
    "label",
    "mark",
    "q",
    "s",
    "small",
    "span",
    "strong",
    "sub",
    "sup",
    "time",
    "u",
    "var",
}


def _has_block_or_image_descendants(tag: Tag) -> bool:
    return (
        tag.find(
            [
                "h1",
                "h2",
                "h3",
                "h4",
                "h5",
                "h6",
                "p",
                "ul",
                "ol",
                "table",
                "pre",
                "blockquote",
                "div",
                "section",
                "article",
                "img",
            ]
        )
        is not None
    )


class ArticleExtractor:
    """Extracts clean, structured articles and image context from raw HTML."""

    def extract(
        self,
        raw_html: str,
        *,
        source_url: str,
        lastmod: str | None = None,
        ingested_at: datetime | None = None,
    ) -> NormalizedArticle:
        """Parse raw HTML and produce a normalized, inspectable article object."""
        soup = BeautifulSoup(raw_html, "html.parser")
        main_container = _select_main_container(soup)
        _strip_noise(soup, main_container)

        # Re-select in case main container was body/root and cleaned in place
        article_title = _extract_title(soup, main_container)
        article_id = extract_article_id(source_url)
        timestamp = ingested_at or datetime.now(timezone.utc)

        blocks: list[ContentBlock] = []
        headings: list[HeadingNode] = []
        tables: list[ArticleTable] = []
        lists: list[ArticleList] = []
        images: list[ExtractedImage] = []
        heading_stack: list[tuple[int, str]] = []

        def current_hierarchy() -> list[str]:
            return [text for _, text in heading_stack]

        def emit_heading(level: int, text: str) -> None:
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, text))
            path = current_hierarchy()
            headings.append(HeadingNode(level=level, text=text, path=path))
            blocks.append(
                ContentBlock(
                    block_index=len(blocks),
                    block_type="heading",
                    text=text,
                    heading_level=level,
                    heading_hierarchy=path,
                )
            )

        def emit_image(img_tag: Tag) -> None:
            resolved_url = _resolve_image_url(img_tag, source_url)
            if not resolved_url:
                return
            alt = _clean_text(str(img_tag.get("alt") or "")) or None
            title_attr = _clean_text(str(img_tag.get("title") or "")) or None
            caption = _extract_figcaption(img_tag) or title_attr
            block_idx = len(blocks)
            img_idx = len(images)
            hierarchy = current_hierarchy()
            image_obj = ExtractedImage(
                image_id=f"img-{article_id}-{img_idx}",
                image_index=img_idx,
                inline_position=block_idx,
                image_url=resolved_url,
                alt_text=alt,
                caption=caption,
                section_heading=hierarchy[-1] if hierarchy else article_title,
                heading_hierarchy=hierarchy,
            )
            images.append(image_obj)
            label_parts = [f"[Image {img_idx + 1}: {resolved_url}]"]
            if alt:
                label_parts.append(f"alt={alt!r}")
            if caption:
                label_parts.append(f"caption={caption!r}")
            blocks.append(
                ContentBlock(
                    block_index=block_idx,
                    block_type="image",
                    text=" ".join(label_parts),
                    heading_hierarchy=hierarchy,
                    image_data=image_obj,
                )
            )

        def walk(node: Tag) -> None:
            inline_buffer: list[str] = []

            def flush_inline() -> None:
                if not inline_buffer:
                    return
                text = _clean_text(" ".join(inline_buffer))
                inline_buffer.clear()
                if text:
                    blocks.append(
                        ContentBlock(
                            block_index=len(blocks),
                            block_type="paragraph",
                            text=text,
                            heading_hierarchy=current_hierarchy(),
                        )
                    )

            for child in node.children:
                if isinstance(child, NavigableString):
                    txt = str(child)
                    if txt.strip():
                        inline_buffer.append(txt)
                    continue
                if not isinstance(child, Tag):
                    continue

                name = child.name.lower()

                if name in INLINE_TEXT_TAGS and child.find("img") is None and not _has_block_or_image_descendants(child):
                    txt = child.get_text(" ", strip=True)
                    if txt:
                        inline_buffer.append(txt)
                    continue

                flush_inline()

                if name in HEADING_TAGS:
                    text = _clean_text(child.get_text(" ", strip=True))
                    if text:
                        emit_heading(int(name[1]), text)
                    continue

                if name == "img":
                    emit_image(child)
                    continue

                if name in {"ul", "ol"}:
                    ordered, items, lines = _parse_list(child)
                    if items:
                        list_text = "\n".join(lines)
                        list_obj = ArticleList(ordered=ordered, items=items, text=list_text)
                        lists.append(list_obj)
                        blocks.append(
                            ContentBlock(
                                block_index=len(blocks),
                                block_type="list",
                                text=list_text,
                                heading_hierarchy=current_hierarchy(),
                                list_data=list_obj,
                            )
                        )
                    for nested_img in child.find_all("img"):
                        emit_image(nested_img)
                    continue

                if name == "table":
                    table_obj = _parse_table(child)
                    if table_obj is not None:
                        tables.append(table_obj)
                        blocks.append(
                            ContentBlock(
                                block_index=len(blocks),
                                block_type="table",
                                text=table_obj.markdown,
                                heading_hierarchy=current_hierarchy(),
                                table_data=table_obj,
                            )
                        )
                    continue

                if name == "pre":
                    code_text = child.get_text("\n", strip=True)
                    if code_text:
                        blocks.append(
                            ContentBlock(
                                block_index=len(blocks),
                                block_type="code",
                                text=f"```\n{code_text}\n```",
                                heading_hierarchy=current_hierarchy(),
                            )
                        )
                    continue

                if name == "blockquote":
                    quote_text = _clean_text(child.get_text(" ", strip=True))
                    if quote_text:
                        blocks.append(
                            ContentBlock(
                                block_index=len(blocks),
                                block_type="blockquote",
                                text=quote_text,
                                heading_hierarchy=current_hierarchy(),
                            )
                        )
                    for nested_img in child.find_all("img"):
                        emit_image(nested_img)
                    continue

                if name == "p":
                    if child.find("img") is not None:
                        # Walk inline children so text before/after inline images stays ordered
                        walk(child)
                    else:
                        text = _clean_text(child.get_text(" ", strip=True))
                        if text:
                            blocks.append(
                                ContentBlock(
                                    block_index=len(blocks),
                                    block_type="paragraph",
                                    text=text,
                                    heading_hierarchy=current_hierarchy(),
                                )
                            )
                    continue

                if name in CONTAINER_TAGS or _has_block_or_image_descendants(child):
                    walk(child)
                    continue

                text = _clean_text(child.get_text(" ", strip=True))
                if text:
                    blocks.append(
                        ContentBlock(
                            block_index=len(blocks),
                            block_type="paragraph",
                            text=text,
                            heading_hierarchy=current_hierarchy(),
                        )
                    )

            flush_inline()

        walk(main_container)
        self._link_image_context(blocks, images, article_title)

        body_parts = [
            block.text
            for block in blocks
            if block.block_type != "image" and block.text
        ]
        body_text = "\n\n".join(body_parts)
        content_sha256 = hashlib.sha256(
            (body_text or raw_html).encode("utf-8")
        ).hexdigest()

        return NormalizedArticle(
            article_id=article_id,
            source_url=source_url,
            article_title=article_title,
            lastmod=lastmod,
            content_sha256=content_sha256,
            ingested_at=timestamp,
            headings=headings,
            tables=tables,
            lists=lists,
            images=images,
            blocks=blocks,
            body_text=body_text,
        )

    @staticmethod
    def _link_image_context(
        blocks: list[ContentBlock],
        images: list[ExtractedImage],
        article_title: str,
    ) -> None:
        """Attach nearest preceding/following text and active heading to each extracted image."""
        for img in images:
            pos = img.inline_position

            preceding_parts: list[str] = []
            for idx in range(pos - 1, -1, -1):
                blk = blocks[idx]
                if blk.block_type == "image":
                    continue
                if blk.block_type == "heading":
                    if not img.section_heading:
                        img.section_heading = blk.text
                    break
                preceding_parts.append(blk.text)
                if sum(len(p) for p in preceding_parts) >= 240 or len(preceding_parts) >= 2:
                    break
            preceding_parts.reverse()
            img.preceding_text = " ".join(preceding_parts).strip() or None

            following_parts: list[str] = []
            for idx in range(pos + 1, len(blocks)):
                blk = blocks[idx]
                if blk.block_type == "image":
                    continue
                if blk.block_type == "heading":
                    break
                following_parts.append(blk.text)
                if sum(len(p) for p in following_parts) >= 240 or len(following_parts) >= 2:
                    break
            img.following_text = " ".join(following_parts).strip() or None

            ctx_segments: list[str] = []
            heading_label = " > ".join(img.heading_hierarchy) if img.heading_hierarchy else article_title
            if heading_label:
                ctx_segments.append(f"Section: {heading_label}")
            if img.preceding_text:
                ctx_segments.append(f"Before: {img.preceding_text}")
            if img.following_text:
                ctx_segments.append(f"After: {img.following_text}")
            if img.alt_text:
                ctx_segments.append(f"Alt: {img.alt_text}")
            if img.caption:
                ctx_segments.append(f"Caption: {img.caption}")
            img.surrounding_context = " | ".join(ctx_segments)
