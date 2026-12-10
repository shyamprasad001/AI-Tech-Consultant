"""Multimodal screenshot fetching and Claude vision UI description with uncertainty handling."""

from __future__ import annotations

import base64
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import ImageAssetRecord, utcnow
from ingestion.extractor import ExtractedImage, NormalizedArticle
from retrieval.chunker import ArticleChunk, ChunkImageRef

ANTHROPIC_API_VERSION = "2023-06-01"
ALLOWED_IMAGE_MEDIA_TYPES = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}

VISION_SYSTEM_PROMPT = """You are a technical documentation vision analyst inspecting product UI screenshots.

CRITICAL ACCURACY AND UNCERTAINTY RULES:
1. Extract concise, factual descriptions of visible UI labels, menu items, settings fields, controls, buttons, and workflow steps.
2. NEVER invent, extrapolate, or guess unreadable text, missing labels, or off-screen UI controls.
3. If the image is blurry, low-resolution, cropped, obscured, or ambiguous in any relevant area, set "uncertain": true and explain clearly what cannot be read in "uncertainty_notes".
4. Use the provided surrounding article context only to understand what section the screenshot belongs to—do not claim something is visible in the screenshot unless you can actually see it.

Respond ONLY with a single valid JSON object matching this exact schema:
{
  "description": "concise factual summary of what is shown",
  "ui_labels": ["exact visible label 1", "..."],
  "steps_or_controls": ["control or step observed", "..."],
  "uncertain": true or false,
  "uncertainty_notes": null or "explanation of blurry/cropped/ambiguous regions",
  "confidence": 0.0 to 1.0
}"""


class VisionStructuredOutput(BaseModel):
    """Validated JSON output returned by the vision model."""

    description: str = Field(..., min_length=1)
    ui_labels: list[str] = Field(default_factory=list)
    steps_or_controls: list[str] = Field(default_factory=list)
    uncertain: bool = False
    uncertainty_notes: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ImageInspectionResult(BaseModel):
    """Persisted outcome of fetching and inspecting a single article screenshot."""

    image_id: str
    article_id: str
    source_url: str
    image_url: str
    local_path: str | None = None
    status: Literal["described", "uncertain", "skipped_robots", "fetch_failed", "vision_failed"]
    content_type: str | None = None
    byte_size: int = 0
    image_sha256: str | None = None
    description: str = ""
    ui_labels: list[str] = Field(default_factory=list)
    steps_or_controls: list[str] = Field(default_factory=list)
    uncertain: bool = False
    uncertainty_notes: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    model_used: str | None = None
    error_detail: str | None = None


@runtime_checkable
class VisionAnalyzer(Protocol):
    """Protocol for vision-capable screenshot analysis."""

    model_name: str

    def describe_image(
        self,
        *,
        image_bytes: bytes,
        media_type: str,
        article_title: str,
        image: ExtractedImage,
    ) -> VisionStructuredOutput:
        ...


class ImageFetchError(Exception):
    """Raised when fetching or validating an image fails."""


class ImageRobotsDisallowedError(Exception):
    """Raised when robots.txt forbids fetching the image URL."""


class VisionAnalysisError(Exception):
    """Raised when the vision model call fails or returns invalid structured output."""


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


class ImageFetcher:
    """Fetches accessible article images while honoring robots.txt, media types, and size limits."""

    def __init__(
        self,
        *,
        user_agent: str = "BusinessLabsTechConsultantBot/0.1",
        respect_robots_txt: bool = True,
        timeout_seconds: float = 15.0,
        max_bytes: int = 5_242_880,
        cache_dir: str | Path | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.respect_robots_txt = respect_robots_txt
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._transport = transport
        self._robots_cache: dict[str, RobotFileParser | None] = {}

    def fetch(
        self,
        *,
        image_url: str,
        article_id: str,
        image_id: str,
    ) -> tuple[bytes, str, str | None, str]:
        """Download and validate image bytes, returning (data, media_type, local_path, sha256)."""
        with httpx.Client(
            headers={"User-Agent": self.user_agent, "Accept": "image/*,*/*;q=0.8"},
            timeout=self.timeout_seconds,
            follow_redirects=True,
            transport=self._transport,
        ) as client:
            if self.respect_robots_txt and not self._is_allowed(client, image_url):
                raise ImageRobotsDisallowedError(f"Image URL disallowed by robots.txt: {image_url}")

            try:
                response = client.get(image_url)
            except httpx.HTTPError as exc:
                raise ImageFetchError(f"Failed to fetch image {image_url}: {exc}") from exc

            if response.status_code >= 400:
                raise ImageFetchError(f"Image fetch returned HTTP {response.status_code}")

            raw_ct = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if raw_ct == "image/jpg":
                raw_ct = "image/jpeg"
            if raw_ct not in ALLOWED_IMAGE_MEDIA_TYPES:
                raise ImageFetchError(f"Unsupported image Content-Type: {raw_ct or 'unknown'}")

            data = response.content
            if not data:
                raise ImageFetchError("Image response body is empty")
            if len(data) > self.max_bytes:
                raise ImageFetchError(
                    f"Image size {len(data)} bytes exceeds limit of {self.max_bytes} bytes"
                )

            sha256 = hashlib.sha256(data).hexdigest()
            local_path: str | None = None
            if self.cache_dir is not None:
                ext = ALLOWED_IMAGE_MEDIA_TYPES[raw_ct]
                target_dir = self.cache_dir / article_id
                target_dir.mkdir(parents=True, exist_ok=True)
                target_file = target_dir / f"{image_id}{ext}"
                target_file.write_bytes(data)
                local_path = str(target_file)

            return data, raw_ct, local_path, sha256

    def _is_allowed(self, client: httpx.Client, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots_cache:
            robots_url = f"{origin}/robots.txt"
            parser: RobotFileParser | None = None
            try:
                resp = client.get(robots_url)
                if resp.status_code < 400:
                    parser = RobotFileParser()
                    parser.set_url(robots_url)
                    parser.parse(resp.text.splitlines())
            except httpx.HTTPError:
                parser = None
            self._robots_cache[origin] = parser

        cached = self._robots_cache[origin]
        if cached is None:
            return True
        return cached.can_fetch(self.user_agent, url)


class ClaudeVisionClient:
    """Anthropic Claude Messages API client for screenshot/diagram understanding."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model_name: str = "claude-sonnet-4-20250514",
        base_url: str = "https://api.anthropic.com",
        max_tokens: int = 1024,
        timeout_seconds: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> ClaudeVisionClient:
        cfg = settings or get_settings()
        return cls(
            api_key=cfg.anthropic_api_key,
            model_name=cfg.anthropic_vision_model,
            base_url=cfg.anthropic_base_url,
            max_tokens=min(1024, cfg.anthropic_max_tokens),
            timeout_seconds=float(cfg.anthropic_timeout_seconds),
            transport=transport,
        )

    def describe_image(
        self,
        *,
        image_bytes: bytes,
        media_type: str,
        article_title: str,
        image: ExtractedImage,
    ) -> VisionStructuredOutput:
        if not self.api_key or self.api_key == "your_anthropic_api_key_here":
            raise VisionAnalysisError(
                "Anthropic API key is not configured for vision inspection."
            )

        b64_data = base64.b64encode(image_bytes).decode("ascii")
        context_prompt = (
            f"Article: {article_title}\n"
            f"Section: {image.section_heading or article_title}\n"
            f"Alt text: {image.alt_text or 'None'}\n"
            f"Caption: {image.caption or 'None'}\n"
            f"Surrounding context: {image.surrounding_context or 'None'}\n\n"
            "Inspect this screenshot and return the JSON description."
        )
        payload: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "system": VISION_SYSTEM_PROMPT,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": b64_data,
                            },
                        },
                        {"type": "text", "text": context_prompt},
                    ],
                }
            ],
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
            "content-type": "application/json",
        }

        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                transport=self._transport,
            ) as client:
                response = client.post("/v1/messages", headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise VisionAnalysisError(f"Vision API request failed: {exc}") from exc

        if response.status_code >= 400:
            raise VisionAnalysisError(
                f"Vision API returned HTTP {response.status_code}: {response.text[:300]}"
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise VisionAnalysisError("Vision API returned non-JSON response") from exc

        text_parts = [
            block.get("text", "")
            for block in body.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        raw_text = _strip_json_fences("\n".join(text_parts))
        if not raw_text:
            raise VisionAnalysisError("Vision API returned empty text content")

        try:
            parsed = json.loads(raw_text)
            return VisionStructuredOutput.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise VisionAnalysisError(f"Vision API returned invalid JSON: {exc}") from exc


class ImageInspectionService:
    """Orchestrates screenshot fetching, Claude vision analysis, DB persistence, and chunk enrichment."""

    def __init__(
        self,
        *,
        db: Session,
        fetcher: ImageFetcher,
        analyzer: VisionAnalyzer,
    ) -> None:
        self.db = db
        self.fetcher = fetcher
        self.analyzer = analyzer

    @classmethod
    def from_settings(
        cls,
        db: Session,
        settings: Settings | None = None,
        *,
        fetch_transport: httpx.BaseTransport | None = None,
        vision_transport: httpx.BaseTransport | None = None,
    ) -> ImageInspectionService:
        cfg = settings or get_settings()
        fetcher = ImageFetcher(
            user_agent=cfg.crawler_user_agent,
            respect_robots_txt=cfg.crawler_respect_robots_txt,
            timeout_seconds=float(cfg.image_fetch_timeout_seconds),
            max_bytes=cfg.image_max_bytes,
            cache_dir=cfg.image_cache_dir,
            transport=fetch_transport,
        )
        analyzer = ClaudeVisionClient.from_settings(cfg, transport=vision_transport)
        return cls(db=db, fetcher=fetcher, analyzer=analyzer)

    def inspect_article_images(
        self,
        article: NormalizedArticle,
        *,
        force: bool = False,
    ) -> list[ImageInspectionResult]:
        """Fetch and describe screenshots for `article`, isolating per-image errors."""
        results: list[ImageInspectionResult] = []
        for img in article.images:
            existing = self.db.get(ImageAssetRecord, img.image_id)
            if (
                not force
                and existing is not None
                and existing.image_url == img.image_url
                and existing.status in {"described", "uncertain"}
            ):
                results.append(self._record_to_result(existing))
                continue

            result = self._process_single_image(article, img)
            self._upsert_record(article, img, result)
            results.append(result)

        self.db.commit()
        return results

    def enrich_chunks(
        self,
        article_id: str,
        chunks: Sequence[ArticleChunk],
    ) -> list[ArticleChunk]:
        """Attach persisted vision descriptions/labels/uncertainty onto article chunks."""
        assets = {
            row.image_id: row
            for row in self.db.scalars(
                select(ImageAssetRecord).where(ImageAssetRecord.article_id == article_id)
            )
        }
        if not assets:
            return list(chunks)

        enriched: list[ArticleChunk] = []
        for chunk in chunks:
            new_refs: list[ChunkImageRef] = []
            for ref in chunk.image_refs:
                asset = assets.get(ref.image_id)
                if asset is not None and asset.status in {"described", "uncertain"}:
                    new_refs.append(
                        ref.model_copy(
                            update={
                                "local_path": asset.local_path,
                                "vision_description": asset.description,
                                "ui_labels": list(asset.ui_labels or []),
                                "uncertain": asset.uncertain,
                                "uncertainty_notes": asset.uncertainty_notes,
                            }
                        )
                    )
                else:
                    new_refs.append(ref)
            enriched.append(chunk.model_copy(update={"image_refs": new_refs}))
        return enriched

    def _process_single_image(
        self,
        article: NormalizedArticle,
        img: ExtractedImage,
    ) -> ImageInspectionResult:
        try:
            data, media_type, local_path, sha256 = self.fetcher.fetch(
                image_url=img.image_url,
                article_id=article.article_id,
                image_id=img.image_id,
            )
        except ImageRobotsDisallowedError as exc:
            return ImageInspectionResult(
                image_id=img.image_id,
                article_id=article.article_id,
                source_url=article.source_url,
                image_url=img.image_url,
                status="skipped_robots",
                error_detail=str(exc),
            )
        except ImageFetchError as exc:
            return ImageInspectionResult(
                image_id=img.image_id,
                article_id=article.article_id,
                source_url=article.source_url,
                image_url=img.image_url,
                status="fetch_failed",
                error_detail=str(exc),
            )

        try:
            vision = self.analyzer.describe_image(
                image_bytes=data,
                media_type=media_type,
                article_title=article.article_title,
                image=img,
            )
        except VisionAnalysisError as exc:
            return ImageInspectionResult(
                image_id=img.image_id,
                article_id=article.article_id,
                source_url=article.source_url,
                image_url=img.image_url,
                local_path=local_path,
                status="vision_failed",
                content_type=media_type,
                byte_size=len(data),
                image_sha256=sha256,
                model_used=self.analyzer.model_name,
                error_detail=str(exc),
            )

        status_value: Literal["described", "uncertain"] = (
            "uncertain" if vision.uncertain else "described"
        )
        return ImageInspectionResult(
            image_id=img.image_id,
            article_id=article.article_id,
            source_url=article.source_url,
            image_url=img.image_url,
            local_path=local_path,
            status=status_value,
            content_type=media_type,
            byte_size=len(data),
            image_sha256=sha256,
            description=vision.description,
            ui_labels=vision.ui_labels,
            steps_or_controls=vision.steps_or_controls,
            uncertain=vision.uncertain,
            uncertainty_notes=vision.uncertainty_notes,
            confidence=vision.confidence,
            model_used=self.analyzer.model_name,
        )

    def _upsert_record(
        self,
        article: NormalizedArticle,
        img: ExtractedImage,
        result: ImageInspectionResult,
    ) -> None:
        now = utcnow()
        record = self.db.get(ImageAssetRecord, img.image_id)
        if record is None:
            record = ImageAssetRecord(
                image_id=img.image_id,
                article_id=article.article_id,
                source_url=article.source_url,
                image_url=img.image_url,
            )
            self.db.add(record)

        record.article_id = article.article_id
        record.source_url = article.source_url
        record.image_url = img.image_url
        record.local_path = result.local_path
        record.status = result.status
        record.content_type = result.content_type
        record.byte_size = result.byte_size
        record.image_sha256 = result.image_sha256
        record.description = result.description
        record.ui_labels = list(result.ui_labels)
        record.steps_or_controls = list(result.steps_or_controls)
        record.uncertain = result.uncertain
        record.uncertainty_notes = result.uncertainty_notes
        record.surrounding_context = img.surrounding_context
        record.model_used = result.model_used
        record.error_detail = result.error_detail
        record.updated_at = now

    @staticmethod
    def _record_to_result(record: ImageAssetRecord) -> ImageInspectionResult:
        status_val = record.status
        if status_val not in {"described", "uncertain", "skipped_robots", "fetch_failed", "vision_failed"}:
            status_val = "fetch_failed"
        return ImageInspectionResult(
            image_id=record.image_id,
            article_id=record.article_id,
            source_url=record.source_url,
            image_url=record.image_url,
            local_path=record.local_path,
            status=status_val,  # type: ignore[arg-type]
            content_type=record.content_type,
            byte_size=record.byte_size,
            image_sha256=record.image_sha256,
            description=record.description,
            ui_labels=list(record.ui_labels or []),
            steps_or_controls=list(record.steps_or_controls or []),
            uncertain=record.uncertain,
            uncertainty_notes=record.uncertainty_notes,
            confidence=0.0 if record.uncertain else 0.85,
            model_used=record.model_used,
            error_detail=record.error_detail,
        )
