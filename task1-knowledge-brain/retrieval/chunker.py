"""Context-preserving section-aware chunking and idempotent SQLite persistence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from pydantic import BaseModel, Field, model_validator
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models import ArticleChunkRecord, ManifestEntryRecord, NormalizedArticleRecord, utcnow
from ingestion.extractor import (
    ArticleExtractor,
    ArticleTable,
    ContentBlock,
    ExtractedImage,
    NormalizedArticle,
)


class ChunkingConfig(BaseModel):
    """Configurable parameters for section- and structure-aware chunking."""

    target_chunk_chars: int = Field(default=1200, ge=100, le=20000)
    max_chunk_chars: int = Field(default=1800, ge=150, le=30000)
    overlap_chars: int = Field(default=150, ge=0, le=5000)
    lead_in_max_chars: int = Field(default=450, ge=50, le=2000)
    include_section_header: bool = True

    @model_validator(mode="after")
    def _validate_bounds(self) -> ChunkingConfig:
        if self.max_chunk_chars < self.target_chunk_chars:
            raise ValueError("max_chunk_chars must be >= target_chunk_chars")
        if self.overlap_chars >= self.target_chunk_chars:
            raise ValueError("overlap_chars must be < target_chunk_chars")
        return self


class ChunkImageRef(BaseModel):
    """Image reference metadata attached to a chunk."""

    image_id: str
    image_url: str
    local_path: str | None = None
    alt_text: str | None = None
    caption: str | None = None
    inline_position: int
    section_heading: str | None = None
    preceding_text: str | None = None
    following_text: str | None = None
    surrounding_context: str = ""
    vision_description: str | None = None
    ui_labels: list[str] = Field(default_factory=list)
    uncertain: bool = False
    uncertainty_notes: str | None = None

    @classmethod
    def from_extracted(cls, image: ExtractedImage) -> ChunkImageRef:
        return cls(
            image_id=image.image_id,
            image_url=image.image_url,
            alt_text=image.alt_text,
            caption=image.caption,
            inline_position=image.inline_position,
            section_heading=image.section_heading,
            preceding_text=image.preceding_text,
            following_text=image.following_text,
            surrounding_context=image.surrounding_context,
        )


class ArticleChunk(BaseModel):
    """Single context-preserving chunk with complete source and image metadata."""

    chunk_id: str
    article_id: str
    article_title: str
    source_url: str
    section_heading: str
    heading_hierarchy: list[str] = Field(default_factory=list)
    chunk_index: int = Field(..., ge=0)
    content: str
    char_count: int = Field(..., ge=0)
    lastmod: str | None = None
    content_sha256: str
    image_refs: list[ChunkImageRef] = Field(default_factory=list)


@dataclass(slots=True)
class _SectionBucket:
    section_heading: str
    heading_hierarchy: list[str]
    blocks: list[ContentBlock]


@dataclass(slots=True)
class _AtomicUnit:
    text: str
    images: list[ExtractedImage]


def _extract_overlap_tail(text: str, overlap_chars: int) -> str:
    """Extract up to `overlap_chars` from the end of `text` along clean boundaries."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text.strip()

    tail = text[-overlap_chars:]
    # Prefer starting after a newline or sentence break when available inside the tail
    for sep in ("\n\n", "\n", ". "):
        idx = tail.find(sep)
        if 0 <= idx < len(tail) - 20:
            return tail[idx + len(sep) :].strip()

    space_idx = tail.find(" ")
    if 0 <= space_idx < len(tail) - 10:
        return tail[space_idx + 1 :].strip()
    return tail.strip()


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split oversized plain text along paragraph, line, or sentence boundaries."""
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        split_at = -1
        for sep in ("\n\n", "\n", ". ", " "):
            pos = window.rfind(sep)
            if pos >= max_chars // 3:
                split_at = pos + (len(sep) if sep == ". " else 0)
                break
        if split_at <= 0:
            split_at = max_chars

        chunk_part = remaining[:split_at].strip()
        if chunk_part:
            pieces.append(chunk_part)
        rest = remaining[split_at:].strip()
        if not rest:
            break
        overlap = _extract_overlap_tail(chunk_part, overlap_chars)
        remaining = f"{overlap}\n\n{rest}".strip() if overlap and len(overlap) + len(rest) + 2 <= max_chars * 2 else rest
        if len(remaining) >= len(text):  # safety against non-progress
            break

    if remaining:
        pieces.append(remaining)
    return pieces


def _split_table_preserving_headers(table: ArticleTable, max_chars: int) -> list[str]:
    """Split an oversized Markdown table by rows while keeping headers on every chunk."""
    if len(table.markdown) <= max_chars or not table.rows:
        return [table.markdown]

    if table.headers:
        header_lines = [
            "| " + " | ".join(table.headers) + " |",
            "| " + " | ".join("---" for _ in table.headers) + " |",
        ]
    else:
        header_lines = []

    header_block = "\n".join(header_lines)
    chunks: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_block)

    for row in table.rows:
        row_line = "| " + " | ".join(row) + " |"
        added_len = len(row_line) + (1 if current_rows or header_lines else 0)
        if current_rows and current_len + added_len > max_chars:
            lines = [*header_lines, *current_rows] if header_lines else list(current_rows)
            chunks.append("\n".join(lines))
            current_rows = [row_line]
            current_len = len(header_block) + len(row_line) + 1
        else:
            current_rows.append(row_line)
            current_len += added_len

    if current_rows:
        lines = [*header_lines, *current_rows] if header_lines else list(current_rows)
        chunks.append("\n".join(lines))

    return chunks


def _split_list_preserving_lead_in(
    lead_in: str | None,
    items_text: str,
    max_chars: int,
) -> list[str]:
    """Split an oversized list by item lines, retaining any prerequisite lead-in context."""
    combined = f"{lead_in}\n{items_text}".strip() if lead_in else items_text
    if len(combined) <= max_chars:
        return [combined]

    lines = [line for line in items_text.splitlines() if line.strip()]
    prefix = f"{lead_in.strip()}\n" if lead_in else ""
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = len(prefix)

    for line in lines:
        if buf and buf_len + len(line) + 1 > max_chars:
            chunks.append(f"{prefix}" + "\n".join(buf))
            buf = [line]
            buf_len = len(prefix) + len(line)
        else:
            buf.append(line)
            buf_len += len(line) + 1

    if buf:
        chunks.append(f"{prefix}" + "\n".join(buf))
    return chunks


class ContextPreservingChunker:
    """Chunks normalized articles along heading, procedural, and table boundaries."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()

    def chunk_article(self, article: NormalizedArticle) -> list[ArticleChunk]:
        """Split `article` into context-preserving chunks with full metadata and image links."""
        sections = self._group_into_sections(article)
        raw_chunks: list[tuple[str, list[str], str, list[ExtractedImage]]] = []

        for section in sections:
            units = self._build_atomic_units(section.blocks)
            if not units:
                continue
            section_chunks = self._pack_section_units(
                units=units,
                section_heading=section.section_heading,
                heading_hierarchy=section.heading_hierarchy,
            )
            raw_chunks.extend(section_chunks)

        if not raw_chunks and article.body_text.strip():
            raw_chunks.append(
                (
                    article.article_title,
                    [article.article_title],
                    article.body_text.strip(),
                    list(article.images),
                )
            )

        results: list[ArticleChunk] = []
        for idx, (sec_heading, hierarchy, body, images) in enumerate(raw_chunks):
            deduped_images: list[ChunkImageRef] = []
            seen_img_ids: set[str] = set()
            for img in images:
                if img.image_id not in seen_img_ids:
                    seen_img_ids.add(img.image_id)
                    deduped_images.append(ChunkImageRef.from_extracted(img))

            header_prefix = ""
            if self.config.include_section_header:
                breadcrumb = " > ".join(hierarchy) if hierarchy else sec_heading
                header_prefix = f"[{article.article_title} | {breadcrumb}]\n"

            full_content = f"{header_prefix}{body}".strip()
            results.append(
                ArticleChunk(
                    chunk_id=f"{article.article_id}::chunk::{idx}",
                    article_id=article.article_id,
                    article_title=article.article_title,
                    source_url=article.source_url,
                    section_heading=sec_heading,
                    heading_hierarchy=hierarchy,
                    chunk_index=idx,
                    content=full_content,
                    char_count=len(full_content),
                    lastmod=article.lastmod,
                    content_sha256=article.content_sha256,
                    image_refs=deduped_images,
                )
            )

        return results

    @staticmethod
    def _group_into_sections(article: NormalizedArticle) -> list[_SectionBucket]:
        buckets: list[_SectionBucket] = []
        current = _SectionBucket(
            section_heading=article.article_title,
            heading_hierarchy=[article.article_title],
            blocks=[],
        )

        for block in article.blocks:
            if block.block_type == "heading":
                if current.blocks:
                    buckets.append(current)
                hierarchy = list(block.heading_hierarchy) or [block.text]
                current = _SectionBucket(
                    section_heading=block.text,
                    heading_hierarchy=hierarchy,
                    blocks=[],
                )
                continue
            current.blocks.append(block)

        if current.blocks:
            buckets.append(current)
        return buckets

    def _build_atomic_units(self, blocks: list[ContentBlock]) -> list[_AtomicUnit]:
        """Group lead-in/prerequisite paragraphs with following lists and preserve tables/images."""
        units: list[_AtomicUnit] = []
        pending_images: list[ExtractedImage] = []
        idx = 0

        while idx < len(blocks):
            block = blocks[idx]

            if block.block_type == "image":
                if block.image_data is not None:
                    if units:
                        units[-1].images.append(block.image_data)
                    else:
                        pending_images.append(block.image_data)
                idx += 1
                continue

            # Keep prerequisite/lead-in paragraph bound with the immediately following list
            if (
                block.block_type in {"paragraph", "blockquote"}
                and len(block.text) <= self.config.lead_in_max_chars
            ):
                # Look ahead past inline images between lead-in and list
                lookahead = idx + 1
                mid_images: list[ExtractedImage] = []
                while lookahead < len(blocks) and blocks[lookahead].block_type == "image":
                    if blocks[lookahead].image_data is not None:
                        mid_images.append(blocks[lookahead].image_data)
                    lookahead += 1

                if lookahead < len(blocks) and blocks[lookahead].block_type == "list":
                    list_block = blocks[lookahead]
                    unit_images = [*pending_images, *mid_images]
                    pending_images.clear()
                    # Also absorb images that immediately follow the list if needed on next iterations
                    for split_text in _split_list_preserving_lead_in(
                        block.text,
                        list_block.text,
                        self.config.max_chunk_chars,
                    ):
                        units.append(_AtomicUnit(text=split_text, images=list(unit_images)))
                        unit_images = []
                    idx = lookahead + 1
                    continue

            if block.block_type == "table" and block.table_data is not None:
                unit_images = list(pending_images)
                pending_images.clear()
                for part in _split_table_preserving_headers(
                    block.table_data,
                    self.config.max_chunk_chars,
                ):
                    units.append(_AtomicUnit(text=part, images=list(unit_images)))
                    unit_images = []
                idx += 1
                continue

            if block.block_type == "list":
                unit_images = list(pending_images)
                pending_images.clear()
                for part in _split_list_preserving_lead_in(
                    None,
                    block.text,
                    self.config.max_chunk_chars,
                ):
                    units.append(_AtomicUnit(text=part, images=list(unit_images)))
                    unit_images = []
                idx += 1
                continue

            unit_images = list(pending_images)
            pending_images.clear()
            for part in _split_long_text(
                block.text,
                self.config.max_chunk_chars,
                self.config.overlap_chars,
            ):
                units.append(_AtomicUnit(text=part, images=list(unit_images)))
                unit_images = []
            idx += 1

        if pending_images and units:
            units[-1].images.extend(pending_images)
        elif pending_images:
            fallback_text = "\n".join(
                img.surrounding_context or img.alt_text or img.image_url for img in pending_images
            )
            units.append(_AtomicUnit(text=fallback_text, images=list(pending_images)))

        return units

    def _pack_section_units(
        self,
        *,
        units: list[_AtomicUnit],
        section_heading: str,
        heading_hierarchy: list[str],
    ) -> list[tuple[str, list[str], str, list[ExtractedImage]]]:
        """Pack atomic units inside a section into target-sized chunks with controlled overlap."""
        packed: list[tuple[str, list[str], str, list[ExtractedImage]]] = []
        current_texts: list[str] = []
        current_images: list[ExtractedImage] = []
        current_len = 0

        for unit in units:
            unit_len = len(unit.text)
            projected = current_len + unit_len + (2 if current_texts else 0)

            if current_texts and projected > self.config.target_chunk_chars:
                chunk_body = "\n\n".join(current_texts).strip()
                packed.append((section_heading, heading_hierarchy, chunk_body, current_images))

                overlap = _extract_overlap_tail(chunk_body, self.config.overlap_chars)
                if overlap and len(overlap) + unit_len + 2 <= self.config.max_chunk_chars:
                    current_texts = [overlap, unit.text]
                    current_len = len(overlap) + unit_len + 2
                else:
                    current_texts = [unit.text]
                    current_len = unit_len
                current_images = list(unit.images)
            else:
                current_texts.append(unit.text)
                current_images.extend(unit.images)
                current_len = projected

        if current_texts:
            chunk_body = "\n\n".join(current_texts).strip()
            packed.append((section_heading, heading_hierarchy, chunk_body, current_images))

        return packed


class ArticleChunkStore:
    """Persists normalized articles and replaces chunks cleanly on re-chunking."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def upsert_article_and_chunks(
        self,
        article: NormalizedArticle,
        chunks: Sequence[ArticleChunk],
    ) -> tuple[NormalizedArticleRecord, list[ArticleChunkRecord]]:
        """Persist `article` and atomically replace all chunks for `article.article_id`."""
        now = utcnow()
        article_record = self.db.get(NormalizedArticleRecord, article.article_id)
        serialized = article.model_dump(mode="json")

        if article_record is None:
            article_record = NormalizedArticleRecord(
                article_id=article.article_id,
                source_url=article.source_url,
                article_title=article.article_title,
                lastmod=article.lastmod,
                content_sha256=article.content_sha256,
                ingested_at=article.ingested_at,
                normalized_json=serialized,
                updated_at=now,
            )
            self.db.add(article_record)
        else:
            article_record.source_url = article.source_url
            article_record.article_title = article.article_title
            article_record.lastmod = article.lastmod
            article_record.content_sha256 = article.content_sha256
            article_record.ingested_at = article.ingested_at
            article_record.normalized_json = serialized
            article_record.updated_at = now

        # Delete any existing chunks for this article first so re-chunking never duplicates rows
        self.db.execute(
            delete(ArticleChunkRecord).where(
                ArticleChunkRecord.article_id == article.article_id
            )
        )

        chunk_records: list[ArticleChunkRecord] = []
        for chunk in chunks:
            record = ArticleChunkRecord(
                chunk_id=chunk.chunk_id,
                article_id=chunk.article_id,
                source_url=chunk.source_url,
                article_title=chunk.article_title,
                section_heading=chunk.section_heading,
                heading_hierarchy=list(chunk.heading_hierarchy),
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                char_count=chunk.char_count,
                image_refs=[ref.model_dump(mode="json") for ref in chunk.image_refs],
                content_sha256=chunk.content_sha256,
                updated_at=now,
            )
            self.db.add(record)
            chunk_records.append(record)

        self.db.commit()
        return article_record, chunk_records

    def get_article_chunks(self, article_id: str) -> list[ArticleChunkRecord]:
        """Return ordered persisted chunks for `article_id`."""
        return list(
            self.db.scalars(
                select(ArticleChunkRecord)
                .where(ArticleChunkRecord.article_id == article_id)
                .order_by(ArticleChunkRecord.chunk_index.asc())
            )
        )


def process_manifest_articles(
    db: Session,
    *,
    source_label: str = "brilliant-directories",
    extractor: ArticleExtractor | None = None,
    chunker: ContextPreservingChunker | None = None,
    limit: int | None = None,
) -> tuple[int, int]:
    """Normalize and chunk fetched manifest entries (`raw_payload` present) into SQLite."""
    active_extractor = extractor or ArticleExtractor()
    active_chunker = chunker or ContextPreservingChunker()
    store = ArticleChunkStore(db)

    stmt = (
        select(ManifestEntryRecord)
        .where(
            ManifestEntryRecord.source_label == source_label,
            ManifestEntryRecord.raw_payload.is_not(None),
        )
        .order_by(ManifestEntryRecord.url.asc())
    )
    if limit is not None:
        stmt = stmt.limit(limit)

    records = list(db.scalars(stmt))
    articles_processed = 0
    total_chunks = 0

    for manifest_entry in records:
        if not manifest_entry.raw_payload:
            continue
        normalized = active_extractor.extract(
            manifest_entry.raw_payload,
            source_url=manifest_entry.url,
            lastmod=manifest_entry.lastmod,
            ingested_at=manifest_entry.last_ingested_at,
        )
        chunks = active_chunker.chunk_article(normalized)
        store.upsert_article_and_chunks(normalized, chunks)
        articles_processed += 1
        total_chunks += len(chunks)

    return articles_processed, total_chunks
