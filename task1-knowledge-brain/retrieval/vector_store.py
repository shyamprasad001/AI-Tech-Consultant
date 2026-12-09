"""Vector storage backends (ChromaDB and SQLite) and hybrid semantic/keyword retrieval."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any, Literal, Protocol, runtime_checkable

import chromadb
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import ArticleChunkRecord, ChunkVectorRecord, utcnow
from retrieval.chunker import ArticleChunk
from retrieval.embeddings import (
    EmbeddingProvider,
    build_indexable_text,
    create_embedding_provider,
)

BM25_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
BM25_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "if", "in", "into", "is", "it", "its", "of",
        "on", "or", "our", "should", "that", "the", "their", "them", "this",
        "to", "was", "we", "what", "when", "where", "which", "who", "will",
        "with", "would", "you", "your",
    }
)


class RetrievalConfig(BaseModel):
    """Configurable search strategy and ranking thresholds."""

    search_mode: Literal["semantic", "keyword", "hybrid"] = "hybrid"
    semantic_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    keyword_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    min_relevance_score: float = Field(default=0.15, ge=0.0, le=1.0)
    candidate_multiplier: int = Field(default=3, ge=1, le=10)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RetrievalConfig:
        cfg = settings or get_settings()
        return cls(
            search_mode=cfg.retrieval_search_mode,
            semantic_weight=cfg.retrieval_semantic_weight,
            keyword_weight=cfg.retrieval_keyword_weight,
            min_relevance_score=cfg.retrieval_min_relevance_score,
            candidate_multiplier=cfg.retrieval_candidate_multiplier,
        )


class StoredVectorDocument(BaseModel):
    """Stored chunk record retrieved from a vector backend."""

    chunk_id: str
    article_id: str
    article_title: str
    source_url: str
    section_heading: str
    chunk_index: int
    content: str
    indexed_text: str
    image_refs: list[dict[str, Any]] = Field(default_factory=list)
    lastmod: str | None = None
    content_sha256: str = ""
    active: bool = True
    knowledge_scope: str = "global"
    applicable_account_id: str | None = None
    expires_at: str | None = None
    review_due_at: str | None = None
    source_type: str = "documentation"
    knowledge_version: int = 1


class RetrievedChunk(StoredVectorDocument):
    """Ranked chunk returned by semantic, keyword, or hybrid retrieval."""

    semantic_score: float = 0.0
    keyword_score: float = 0.0
    score: float = 0.0
    retrieval_mode: str = "hybrid"


@runtime_checkable
class VectorBackend(Protocol):
    """Storage abstraction supporting upsert, article-level deletion, and semantic search."""

    def upsert_documents(
        self,
        docs: Sequence[StoredVectorDocument],
        vectors: Sequence[list[float]],
        *,
        embedding_model: str,
    ) -> None:
        ...

    def delete_by_article_id(self, article_id: str) -> int:
        ...

    def deactivate_by_article_id(self, article_id: str) -> int:
        ...

    def count_active(self) -> int:
        ...

    def list_active_documents(
        self,
        metadata_filters: dict[str, str] | None = None,
    ) -> list[StoredVectorDocument]:
        ...

    def query_semantic(
        self,
        query_vector: list[float],
        *,
        top_k: int,
        metadata_filters: dict[str, str] | None = None,
    ) -> list[tuple[StoredVectorDocument, float]]:
        ...


def _is_expired(expires_at: str | None, now: datetime | None = None) -> bool:
    if not expires_at:
        return False
    try:
        expiry = datetime.fromisoformat(expires_at)
    except ValueError:
        return False
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    ref_now = now or datetime.now(timezone.utc)
    return expiry <= ref_now


def _matches_filters(doc: StoredVectorDocument, metadata_filters: dict[str, str] | None) -> bool:
    if not doc.active or _is_expired(doc.expires_at):
        return False

    requested_account = (metadata_filters or {}).get("account_id")
    if doc.knowledge_scope == "account_specific":
        if not doc.applicable_account_id or requested_account != doc.applicable_account_id:
            return False

    if not metadata_filters:
        return True
    meta_map = {
        "article_id": doc.article_id,
        "article_title": doc.article_title,
        "source_url": doc.source_url,
        "section_heading": doc.section_heading,
        "lastmod": doc.lastmod or "",
        "knowledge_scope": doc.knowledge_scope,
        "source_type": doc.source_type,
    }
    for key, expected in metadata_filters.items():
        if key == "account_id":
            continue
        if str(meta_map.get(key, "")) != str(expected):
            return False
    return True


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


class SQLiteVectorBackend:
    """SQLite-backed vector & document store using SQLAlchemy `ChunkVectorRecord`."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def upsert_documents(
        self,
        docs: Sequence[StoredVectorDocument],
        vectors: Sequence[list[float]],
        *,
        embedding_model: str,
    ) -> None:
        now = utcnow()
        for doc, vec in zip(docs, vectors, strict=True):
            meta_payload = {
                "article_id": doc.article_id,
                "article_title": doc.article_title,
                "source_url": doc.source_url,
                "section_heading": doc.section_heading,
                "chunk_index": doc.chunk_index,
                "content": doc.content,
                "image_refs": doc.image_refs,
                "lastmod": doc.lastmod,
                "knowledge_scope": doc.knowledge_scope,
                "applicable_account_id": doc.applicable_account_id,
                "expires_at": doc.expires_at,
                "review_due_at": doc.review_due_at,
                "source_type": doc.source_type,
                "knowledge_version": doc.knowledge_version,
            }
            existing = self.db.get(ChunkVectorRecord, doc.chunk_id)
            if existing is None:
                self.db.add(
                    ChunkVectorRecord(
                        chunk_id=doc.chunk_id,
                        article_id=doc.article_id,
                        embedding_model=embedding_model,
                        embedding_dim=len(vec),
                        vector_json=list(vec),
                        indexed_text=doc.indexed_text,
                        metadata_json=meta_payload,
                        active=doc.active,
                        content_sha256=doc.content_sha256,
                        updated_at=now,
                    )
                )
            else:
                existing.article_id = doc.article_id
                existing.embedding_model = embedding_model
                existing.embedding_dim = len(vec)
                existing.vector_json = list(vec)
                existing.indexed_text = doc.indexed_text
                existing.metadata_json = meta_payload
                existing.active = doc.active
                existing.content_sha256 = doc.content_sha256
                existing.updated_at = now
        self.db.commit()

    def delete_by_article_id(self, article_id: str) -> int:
        result = self.db.execute(
            delete(ChunkVectorRecord).where(ChunkVectorRecord.article_id == article_id)
        )
        self.db.commit()
        return int(result.rowcount or 0)

    def deactivate_by_article_id(self, article_id: str) -> int:
        rows = list(
            self.db.scalars(
                select(ChunkVectorRecord).where(ChunkVectorRecord.article_id == article_id)
            )
        )
        for row in rows:
            row.active = False
        self.db.commit()
        return len(rows)

    def count_active(self) -> int:
        return len(
            list(
                self.db.scalars(
                    select(ChunkVectorRecord.chunk_id).where(ChunkVectorRecord.active.is_(True))
                )
            )
        )

    def list_active_documents(
        self,
        metadata_filters: dict[str, str] | None = None,
    ) -> list[StoredVectorDocument]:
        rows = list(
            self.db.scalars(
                select(ChunkVectorRecord).where(ChunkVectorRecord.active.is_(True))
            )
        )
        docs = [self._record_to_doc(row) for row in rows]
        return [d for d in docs if _matches_filters(d, metadata_filters)]

    def query_semantic(
        self,
        query_vector: list[float],
        *,
        top_k: int,
        metadata_filters: dict[str, str] | None = None,
    ) -> list[tuple[StoredVectorDocument, float]]:
        rows = list(
            self.db.scalars(
                select(ChunkVectorRecord).where(ChunkVectorRecord.active.is_(True))
            )
        )
        scored: list[tuple[StoredVectorDocument, float]] = []
        for row in rows:
            doc = self._record_to_doc(row)
            if not _matches_filters(doc, metadata_filters):
                continue
            sim = _cosine_similarity(query_vector, row.vector_json)
            scored.append((doc, sim))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    @staticmethod
    def _record_to_doc(row: ChunkVectorRecord) -> StoredVectorDocument:
        meta = row.metadata_json or {}
        return StoredVectorDocument(
            chunk_id=row.chunk_id,
            article_id=row.article_id,
            article_title=str(meta.get("article_title", "")),
            source_url=str(meta.get("source_url", "")),
            section_heading=str(meta.get("section_heading", "")),
            chunk_index=int(meta.get("chunk_index", 0)),
            content=str(meta.get("content", row.indexed_text)),
            indexed_text=row.indexed_text,
            image_refs=list(meta.get("image_refs") or []),
            lastmod=meta.get("lastmod"),
            content_sha256=row.content_sha256,
            active=row.active,
            knowledge_scope=str(meta.get("knowledge_scope", "global")),
            applicable_account_id=meta.get("applicable_account_id"),
            expires_at=meta.get("expires_at"),
            review_due_at=meta.get("review_due_at"),
            source_type=str(meta.get("source_type", "documentation")),
            knowledge_version=int(meta.get("knowledge_version", 1)),
        )


class ChromaVectorBackend:
    """ChromaDB-backed persistent or ephemeral vector store."""

    def __init__(
        self,
        *,
        persist_path: str | Path | None = None,
        collection_name: str = "knowledge_brain_chunks",
        client: Any | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        elif persist_path is not None:
            resolved = Path(persist_path)
            resolved.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(resolved))
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_documents(
        self,
        docs: Sequence[StoredVectorDocument],
        vectors: Sequence[list[float]],
        *,
        embedding_model: str,
    ) -> None:
        if not docs:
            return
        ids = [d.chunk_id for d in docs]
        embeddings = [list(v) for v in vectors]
        documents = [d.indexed_text for d in docs]
        metadatas = [
            {
                "article_id": d.article_id,
                "article_title": d.article_title,
                "source_url": d.source_url,
                "section_heading": d.section_heading,
                "chunk_index": d.chunk_index,
                "content": d.content,
                "image_refs_json": json.dumps(d.image_refs),
                "lastmod": d.lastmod or "",
                "content_sha256": d.content_sha256,
                "embedding_model": embedding_model,
                "active": d.active,
                "knowledge_scope": d.knowledge_scope,
                "applicable_account_id": d.applicable_account_id or "",
                "expires_at": d.expires_at or "",
                "review_due_at": d.review_due_at or "",
                "source_type": d.source_type,
                "knowledge_version": d.knowledge_version,
            }
            for d in docs
        ]
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def delete_by_article_id(self, article_id: str) -> int:
        existing = self._collection.get(where={"article_id": article_id}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def deactivate_by_article_id(self, article_id: str) -> int:
        # Remove from active vector index so deactivated entries can never be retrieved
        return self.delete_by_article_id(article_id)

    def count_active(self) -> int:
        if self._collection.count() == 0:
            return 0
        res = self._collection.get(where={"active": True}, include=[])
        return len(res.get("ids") or [])

    def list_active_documents(
        self,
        metadata_filters: dict[str, str] | None = None,
    ) -> list[StoredVectorDocument]:
        if self._collection.count() == 0:
            return []
        where = self._build_where(metadata_filters)
        res = self._collection.get(where=where, include=["documents", "metadatas"])
        ids = res.get("ids") or []
        documents = res.get("documents") or []
        metadatas = res.get("metadatas") or []
        docs = [
            self._chroma_to_doc(cid, doc_text, meta)
            for cid, doc_text, meta in zip(ids, documents, metadatas)
        ]
        return [d for d in docs if _matches_filters(d, metadata_filters)]

    def query_semantic(
        self,
        query_vector: list[float],
        *,
        top_k: int,
        metadata_filters: dict[str, str] | None = None,
    ) -> list[tuple[StoredVectorDocument, float]]:
        active_total = self.count_active()
        if active_total == 0:
            return []
        where = self._build_where(metadata_filters)
        # Fetch extra candidates when scope/expiration filtering may prune expired or scoped rows
        n_results = min(max(1, top_k * 3), active_total)
        res = self._collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        documents = (res.get("documents") or [[]])[0]
        metadatas = (res.get("metadatas") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]

        results: list[tuple[StoredVectorDocument, float]] = []
        for cid, doc_text, meta, dist in zip(ids, documents, metadatas, distances):
            doc = self._chroma_to_doc(cid, doc_text, meta)
            if not _matches_filters(doc, metadata_filters):
                continue
            raw_dist = float(dist)
            sim = 0.0 if math.isnan(raw_dist) else max(0.0, min(1.0, 1.0 - raw_dist))
            results.append((doc, sim))
        return results[:top_k]

    @staticmethod
    def _build_where(metadata_filters: dict[str, str] | None) -> dict[str, Any]:
        clauses: list[dict[str, Any]] = [{"active": True}]
        if metadata_filters:
            for key, val in metadata_filters.items():
                if key == "account_id":
                    continue
                clauses.append({key: val})
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    @staticmethod
    def _chroma_to_doc(
        chunk_id: str,
        doc_text: str,
        meta: dict[str, Any],
    ) -> StoredVectorDocument:
        raw_img_json = meta.get("image_refs_json") or "[]"
        try:
            image_refs = json.loads(str(raw_img_json))
        except json.JSONDecodeError:
            image_refs = []
        lastmod = str(meta.get("lastmod") or "") or None
        return StoredVectorDocument(
            chunk_id=chunk_id,
            article_id=str(meta.get("article_id", "")),
            article_title=str(meta.get("article_title", "")),
            source_url=str(meta.get("source_url", "")),
            section_heading=str(meta.get("section_heading", "")),
            chunk_index=int(meta.get("chunk_index", 0)),
            content=str(meta.get("content", doc_text)),
            indexed_text=doc_text,
            image_refs=image_refs,
            lastmod=lastmod,
            content_sha256=str(meta.get("content_sha256", "")),
            active=bool(meta.get("active", True)),
            knowledge_scope=str(meta.get("knowledge_scope", "global")),
            applicable_account_id=str(meta.get("applicable_account_id") or "") or None,
            expires_at=str(meta.get("expires_at") or "") or None,
            review_due_at=str(meta.get("review_due_at") or "") or None,
            source_type=str(meta.get("source_type", "documentation")),
            knowledge_version=int(meta.get("knowledge_version", 1)),
        )


def _tokenize_bm25(text: str) -> list[str]:
    tokens = BM25_TOKEN_PATTERN.findall(text.lower())
    filtered = [t for t in tokens if t not in BM25_STOPWORDS]
    return filtered or tokens


def _bm25_scores(query: str, docs: Sequence[StoredVectorDocument]) -> dict[str, float]:
    """Compute normalized Okapi BM25 lexical relevance scores in [0, 1]."""
    query_tokens = _tokenize_bm25(query)
    if not query_tokens or not docs:
        return {}

    tokenized_docs = [_tokenize_bm25(d.indexed_text) for d in docs]
    doc_count = len(docs)
    avg_dl = sum(len(t) for t in tokenized_docs) / max(1, doc_count)
    if avg_dl == 0:
        return {}

    doc_freqs: Counter[str] = Counter()
    tf_maps: list[Counter[str]] = []
    for tokens in tokenized_docs:
        tf = Counter(tokens)
        tf_maps.append(tf)
        for term in tf:
            doc_freqs[term] += 1

    k1 = 1.5
    b = 0.75
    scores: dict[str, float] = {}
    unique_query_terms = set(query_tokens)

    for doc, tokens, tf in zip(docs, tokenized_docs, tf_maps):
        dl = len(tokens)
        raw_score = 0.0
        for term in unique_query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = doc_freqs.get(term, 0)
            idf = math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
            raw_score += idf * (freq * (k1 + 1.0)) / denom

        if raw_score > 0.0:
            scores[doc.chunk_id] = raw_score / (raw_score + 1.5)

    return scores


class HybridRetriever:
    """Indexes chunks with embeddings and executes semantic, keyword, or hybrid search."""

    def __init__(
        self,
        *,
        backend: VectorBackend,
        embedder: EmbeddingProvider,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.backend = backend
        self.embedder = embedder
        self.config = config or RetrievalConfig()

    def count(self) -> int:
        return self.backend.count_active()

    def index_article_chunks(
        self,
        article_id: str,
        chunks: Sequence[ArticleChunk],
        *,
        active: bool = True,
        knowledge_scope: str = "global",
        applicable_account_id: str | None = None,
        expires_at: str | None = None,
        review_due_at: str | None = None,
        source_type: str = "documentation",
        knowledge_version: int = 1,
    ) -> int:
        """Replace stored vectors for `article_id`, deleting stale chunks first."""
        self.backend.delete_by_article_id(article_id)
        if not active or not chunks:
            return 0

        docs = [
            StoredVectorDocument(
                chunk_id=chunk.chunk_id,
                article_id=chunk.article_id,
                article_title=chunk.article_title,
                source_url=chunk.source_url,
                section_heading=chunk.section_heading,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                indexed_text=build_indexable_text(chunk),
                image_refs=[ref.model_dump(mode="json") for ref in chunk.image_refs],
                lastmod=chunk.lastmod,
                content_sha256=chunk.content_sha256,
                active=True,
                knowledge_scope=knowledge_scope,
                applicable_account_id=applicable_account_id,
                expires_at=expires_at,
                review_due_at=review_due_at,
                source_type=source_type,
                knowledge_version=knowledge_version,
            )
            for chunk in chunks
        ]
        vectors = self.embedder.embed_texts([d.indexed_text for d in docs])
        self.backend.upsert_documents(
            docs,
            vectors,
            embedding_model=self.embedder.model_name,
        )
        return len(docs)

    def delete_article(self, article_id: str) -> int:
        """Delete all stored chunks/vectors for `article_id`."""
        return self.backend.delete_by_article_id(article_id)

    def deactivate_article(self, article_id: str) -> int:
        """Deactivate `article_id` so its chunks are excluded from retrieval."""
        return self.backend.deactivate_by_article_id(article_id)

    def index_from_sqlite_chunks(
        self,
        db: Session,
        *,
        article_id: str | None = None,
        limit: int | None = None,
    ) -> tuple[int, int]:
        """Embed and index persisted `ArticleChunkRecord` rows grouped by article."""
        stmt = select(ArticleChunkRecord).order_by(
            ArticleChunkRecord.article_id.asc(),
            ArticleChunkRecord.chunk_index.asc(),
        )
        if article_id is not None:
            stmt = stmt.where(ArticleChunkRecord.article_id == article_id)

        rows = list(db.scalars(stmt))
        grouped: dict[str, list[ArticleChunkRecord]] = {}
        for row in rows:
            grouped.setdefault(row.article_id, []).append(row)

        articles_indexed = 0
        chunks_indexed = 0
        for aid, group_rows in grouped.items():
            if limit is not None and articles_indexed >= limit:
                break
            chunk_models = [
                ArticleChunk(
                    chunk_id=r.chunk_id,
                    article_id=r.article_id,
                    article_title=r.article_title,
                    source_url=r.source_url,
                    section_heading=r.section_heading,
                    heading_hierarchy=list(r.heading_hierarchy or []),
                    chunk_index=r.chunk_index,
                    content=r.content,
                    char_count=r.char_count,
                    lastmod=None,
                    content_sha256=r.content_sha256,
                    image_refs=list(r.image_refs or []),
                )
                for r in group_rows
            ]
            chunks_indexed += self.index_article_chunks(aid, chunk_models, active=True)
            articles_indexed += 1

        return articles_indexed, chunks_indexed

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        metadata_filters: dict[str, str] | None = None,
        config: RetrievalConfig | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve ranked chunks using semantic, keyword, or hybrid scoring."""
        active_cfg = config or self.config
        if self.count() == 0:
            return []

        candidate_k = max(top_k, top_k * active_cfg.candidate_multiplier)
        doc_map: dict[str, StoredVectorDocument] = {}
        sem_scores: dict[str, float] = {}
        kw_scores: dict[str, float] = {}

        if active_cfg.search_mode in {"semantic", "hybrid"}:
            query_vec = self.embedder.embed_query(query)
            sem_hits = self.backend.query_semantic(
                query_vec,
                top_k=candidate_k,
                metadata_filters=metadata_filters,
            )
            for doc, score in sem_hits:
                doc_map[doc.chunk_id] = doc
                sem_scores[doc.chunk_id] = score

        if active_cfg.search_mode in {"keyword", "hybrid"}:
            active_docs = self.backend.list_active_documents(metadata_filters=metadata_filters)
            for doc in active_docs:
                doc_map.setdefault(doc.chunk_id, doc)
            kw_scores = _bm25_scores(query, active_docs)

        ranked: list[RetrievedChunk] = []
        weight_sum = active_cfg.semantic_weight + active_cfg.keyword_weight
        sem_w = active_cfg.semantic_weight / weight_sum if weight_sum > 0 else 0.5
        kw_w = active_cfg.keyword_weight / weight_sum if weight_sum > 0 else 0.5

        for chunk_id, doc in doc_map.items():
            s_score = sem_scores.get(chunk_id, 0.0)
            k_score = kw_scores.get(chunk_id, 0.0)

            if active_cfg.search_mode == "semantic":
                combined = s_score
            elif active_cfg.search_mode == "keyword":
                combined = k_score
            else:
                combined = sem_w * s_score + kw_w * k_score

            if combined < active_cfg.min_relevance_score:
                continue

            ranked.append(
                RetrievedChunk(
                    chunk_id=doc.chunk_id,
                    article_id=doc.article_id,
                    article_title=doc.article_title,
                    source_url=doc.source_url,
                    section_heading=doc.section_heading,
                    chunk_index=doc.chunk_index,
                    content=doc.content,
                    indexed_text=doc.indexed_text,
                    image_refs=doc.image_refs,
                    lastmod=doc.lastmod,
                    content_sha256=doc.content_sha256,
                    active=doc.active,
                    knowledge_scope=doc.knowledge_scope,
                    applicable_account_id=doc.applicable_account_id,
                    expires_at=doc.expires_at,
                    review_due_at=doc.review_due_at,
                    source_type=doc.source_type,
                    knowledge_version=doc.knowledge_version,
                    semantic_score=round(s_score, 4),
                    keyword_score=round(k_score, 4),
                    score=round(min(1.0, combined), 4),
                    retrieval_mode=active_cfg.search_mode,
                )
            )

        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]


def create_vector_backend(
    db: Session,
    settings: Settings | None = None,
) -> VectorBackend:
    """Create the configured vector store backend (`chroma` or `sqlite`)."""
    cfg = settings or get_settings()
    if cfg.vector_store_backend == "sqlite":
        return SQLiteVectorBackend(db=db)
    return ChromaVectorBackend(persist_path=cfg.vector_store_path)


def create_retriever(
    db: Session,
    settings: Settings | None = None,
    *,
    embedder: EmbeddingProvider | None = None,
    backend: VectorBackend | None = None,
) -> HybridRetriever:
    """Assemble a configured HybridRetriever instance."""
    cfg = settings or get_settings()
    active_backend = backend or create_vector_backend(db, cfg)
    active_embedder = embedder or create_embedding_provider(cfg)
    return HybridRetriever(
        backend=active_backend,
        embedder=active_embedder,
        config=RetrievalConfig.from_settings(cfg),
    )
