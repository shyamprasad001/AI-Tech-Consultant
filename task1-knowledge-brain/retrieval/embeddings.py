"""Configurable embedding providers and text preparation helpers."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import math
import re
from typing import Protocol, runtime_checkable

from app.config import Settings, get_settings
from app.models import ArticleChunkRecord
from retrieval.chunker import ArticleChunk

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "if", "in", "into", "is", "it", "its", "of",
        "on", "or", "our", "should", "that", "the", "their", "them", "this",
        "to", "was", "we", "what", "when", "where", "which", "who", "will",
        "with", "would", "you", "your",
    }
)


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Interface implemented by local or remote dense embedding providers."""

    model_name: str
    dimension: int

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate normalized dense embedding vectors for a batch of texts."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized dense embedding vector for a search query."""
        ...


class LocalHashingEmbeddingProvider:
    """Deterministic, zero-network n-gram hashing embedder for local/offline retrieval."""

    def __init__(self, dimension: int = 384, model_name: str = "local-hashing-v1") -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.model_name = model_name

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        raw_tokens = TOKEN_PATTERN.findall(text.lower())
        tokens = [t for t in raw_tokens if t not in STOPWORDS] or raw_tokens
        if not tokens:
            return vec

        # Word unigrams, word bigrams, and character 4-grams capture both exact and fuzzy terms
        features: list[tuple[str, float]] = [(f"w:{tok}", 1.0) for tok in tokens]
        for idx in range(len(tokens) - 1):
            features.append((f"bg:{tokens[idx]}_{tokens[idx + 1]}", 1.25))
        for tok in tokens:
            if len(tok) >= 4:
                for pos in range(len(tok) - 3):
                    features.append((f"c4:{tok[pos : pos + 4]}", 0.35))

        for feat, weight in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


class SentenceTransformerEmbeddingProvider:
    """Lazy-loading sentence-transformers embedding provider."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimension: int = 384,
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return [[float(x) for x in row] for row in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


def create_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Instantiate the configured embedding provider from application settings."""
    cfg = settings or get_settings()
    provider_key = cfg.embedding_provider.strip().lower()

    if provider_key in {"local-hashing", "hashing", "local"}:
        return LocalHashingEmbeddingProvider(dimension=cfg.embedding_dimension)
    if provider_key in {"sentence-transformers", "sentence_transformers", "st"}:
        return SentenceTransformerEmbeddingProvider(
            model_name=cfg.embedding_model,
            dimension=cfg.embedding_dimension,
        )
    raise ValueError(f"Unsupported embedding provider: {cfg.embedding_provider!r}")


def build_indexable_text(chunk: ArticleChunk | ArticleChunkRecord) -> str:
    """Combine chunk body with associated image context for multimodal-aware indexing."""
    base_content = chunk.content.strip()
    raw_refs = chunk.image_refs or []
    image_lines: list[str] = []

    for ref in raw_refs:
        if isinstance(ref, dict):
            alt = ref.get("alt_text")
            caption = ref.get("caption")
            ctx = ref.get("surrounding_context")
            vision_desc = ref.get("vision_description")
            ui_labels = ref.get("ui_labels") or []
            uncertain = ref.get("uncertain", False)
            uncertainty_notes = ref.get("uncertainty_notes")
        else:
            alt = getattr(ref, "alt_text", None)
            caption = getattr(ref, "caption", None)
            ctx = getattr(ref, "surrounding_context", None)
            vision_desc = getattr(ref, "vision_description", None)
            ui_labels = getattr(ref, "ui_labels", None) or []
            uncertain = getattr(ref, "uncertain", False)
            uncertainty_notes = getattr(ref, "uncertainty_notes", None)

        parts = [p for p in (alt, caption, ctx) if p]
        if vision_desc:
            parts.append(f"Screenshot description: {vision_desc}")
        if ui_labels:
            parts.append("UI labels: " + ", ".join(str(lbl) for lbl in ui_labels))
        if uncertain and uncertainty_notes:
            parts.append(f"Visual uncertainty: {uncertainty_notes}")
        if parts:
            image_lines.append("Image context: " + " | ".join(parts))

    if not image_lines:
        return base_content
    return base_content + "\n\n" + "\n".join(image_lines)
