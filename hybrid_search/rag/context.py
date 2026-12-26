"""Dil modeline verilecek bağlamın hazırlanması.

Özetlerin tamamı yerine, her dokümandan soruyla en ilgili birkaç cümle verilir.
Küçük bir dil modeli kısa ve odaklı metinde hem daha hızlı hem daha isabetlidir.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from hybrid_search.config import RAG_DOCUMENTS, RAG_MIN_SIMILARITY, RAG_SENTENCES
from hybrid_search.dataset import Document
from hybrid_search.retrieval.base import Retriever
from hybrid_search.retrieval.encoder import TextEncoder, cosine_similarity
from hybrid_search.text.sentences import split_sentences


@dataclass(frozen=True, slots=True)
class Source:
    """Cevapta kullanılabilecek numaralı kaynak."""

    number: int
    document: Document
    passages: tuple[str, ...]


class ContextBuilder:
    """Soruya uygun dokümanları bulur, içlerinden ilgili cümleleri seçer."""

    def __init__(
        self,
        retriever: Retriever,
        dense: Retriever,
        encoder: TextEncoder,
        get_document: Callable[[str], Document],
        document_count: int = RAG_DOCUMENTS,
        sentence_count: int = RAG_SENTENCES,
        min_similarity: float = RAG_MIN_SIMILARITY,
    ) -> None:
        self._retriever = retriever
        self._dense = dense
        self._encoder = encoder
        self._get_document = get_document
        self._document_count = document_count
        self._sentence_count = sentence_count
        self._min_similarity = min_similarity

    def build(self, question: str) -> list[Source]:
        """Soru koleksiyonun konusu dışındaysa boş liste döner."""
        if not self.is_on_topic(question):
            return []

        question_vector = self._encoder.encode_query(question)
        sources = []
        results = self._retriever.search(question, self._document_count)
        for number, result in enumerate(results, start=1):
            document = self._get_document(result.doc_id)
            passages = self._select_passages(document, question_vector)
            sources.append(Source(number, document, passages))
        return sources

    def is_on_topic(self, question: str) -> bool:
        """Soru koleksiyondaki en az bir dokümana yeterince yakın mı?"""
        # RRF skoru yalnızca sıraya bağlıdır, uygunluğun derecesini söylemez.
        # Bu yüzden eşik kosinüs benzerliğine uygulanır.
        best = self._dense.search(question, top_k=1)
        return bool(best) and best[0].score >= self._min_similarity

    def _select_passages(
        self, document: Document, question_vector: np.ndarray
    ) -> tuple[str, ...]:
        sentences = split_sentences(document.text)
        if len(sentences) <= self._sentence_count:
            return tuple(sentences)

        # Cümle tek başına neyden bahsettiğini söylemeyebilir ("It increased by
        # 20%"); başlık eklenince vektör konuyu da taşır.
        vectors = self._encoder.encode_documents(
            [f"{document.title} {sentence}" for sentence in sentences]
        )
        similarities = cosine_similarity(question_vector[np.newaxis, :], vectors)[0]
        best = np.argsort(-similarities, kind="stable")[: self._sentence_count]
        # Seçilen cümleler metindeki sırasıyla verilir.
        return tuple(sentences[i] for i in sorted(best))
