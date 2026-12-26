"""Arama yöntemlerini ve RAG hattını kuran, bir arada tutan sınıf."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

from hybrid_search.dataset import Document
from hybrid_search.rag.attribution import SourceAttributor
from hybrid_search.rag.context import ContextBuilder
from hybrid_search.rag.generator import LocalLanguageModel, TextGenerator
from hybrid_search.rag.pipeline import RagPipeline
from hybrid_search.retrieval.base import Retriever
from hybrid_search.retrieval.bm25 import BM25Retriever
from hybrid_search.retrieval.dense import DenseRetriever
from hybrid_search.retrieval.embedding_store import EmbeddingStore
from hybrid_search.retrieval.encoder import SentenceTransformerEncoder, TextEncoder
from hybrid_search.retrieval.hybrid import HybridRetriever
from hybrid_search.retrieval.reranker import (
    CrossEncoderScorer,
    PairScorer,
    RerankingRetriever,
)

METHODS = ("bm25", "dense", "hybrid", "rerank")


class SearchEngine:
    """Yöntemleri ilk istendiklerinde kurar, sonra aynı nesneyi kullanır.

    Yalnızca BM25 isteyen biri modellerin yüklenmesini beklemez.
    """

    def __init__(
        self,
        documents: Sequence[Document],
        encoder: TextEncoder | None = None,
        scorer: PairScorer | None = None,
        store: EmbeddingStore | None = None,
        generator: TextGenerator | None = None,
    ) -> None:
        self._documents = {doc.doc_id: doc for doc in documents}
        self._encoder = encoder or SentenceTransformerEncoder()
        self._scorer = scorer or CrossEncoderScorer()
        self._store = store or EmbeddingStore()
        self._generator = generator or LocalLanguageModel()

    def document(self, doc_id: str) -> Document:
        return self._documents[doc_id]

    def retriever(self, method: str) -> Retriever:
        """Adı verilen yöntemi döner (bkz. METHODS)."""
        if method not in METHODS:
            raise ValueError(f"Bilinmeyen yöntem: {method!r}. Seçenekler: {METHODS}")
        return getattr(self, method)

    @cached_property
    def bm25(self) -> BM25Retriever:
        return BM25Retriever.from_documents(self._documents.values())

    @cached_property
    def dense(self) -> DenseRetriever:
        documents = list(self._documents.values())
        embeddings = self._store.load_or_compute(documents, self._encoder)
        return DenseRetriever(self._encoder, list(self._documents), embeddings)

    @cached_property
    def hybrid(self) -> HybridRetriever:
        return HybridRetriever([self.bm25, self.dense])

    @cached_property
    def rerank(self) -> RerankingRetriever:
        texts = {doc_id: doc.content for doc_id, doc in self._documents.items()}
        return RerankingRetriever(self.hybrid, self._scorer, texts)

    @cached_property
    def rag(self) -> RagPipeline:
        context = ContextBuilder(self.hybrid, self.dense, self._encoder, self.document)
        return RagPipeline(context, self._generator, SourceAttributor(self._encoder))
