"""Okapi BM25 sıralaması, sıfırdan.

Bir dokümanın skoru, sorgudaki her terimin katkısının toplamıdır:

                               tf * (k1 + 1)
    idf(t) * ------------------------------------------------
              tf + k1 * (1 - b + b * dl / avgdl)

    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

    tf     terimin dokümanda geçme sayısı
    df     terimin geçtiği doküman sayısı
    N      koleksiyondaki doküman sayısı
    dl     dokümanın uzunluğu, avgdl ortalama uzunluk
    k1     tf doygunluğu: kelimenin 10. tekrarı 2. tekrarı kadar puan getirmez.
           k1 = 0 ise tekrar sayısının hiç etkisi kalmaz.
    b      uzunluk cezası: b = 0 ise uzunluk dikkate alınmaz, b = 1 ise tam alınır.

idf, Robertson/Sparck Jones ağırlığından gelir. Klasik biçimi olan
ln((N - df + 0.5) / (df + 0.5)), dokümanların yarısından fazlasında geçen
terimlerde negatife düşer; logaritmanın içine eklenen 1 bunu önler.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable

from hybrid_search.config import BM25_B, BM25_K1
from hybrid_search.dataset import Document
from hybrid_search.retrieval.base import Retriever, SearchResult
from hybrid_search.retrieval.inverted_index import InvertedIndex
from hybrid_search.text.preprocessor import TextPreprocessor


class BM25Retriever(Retriever):
    """Ters indeks üzerinde BM25 ile arama yapar."""

    name = "BM25"

    def __init__(
        self,
        index: InvertedIndex,
        preprocessor: TextPreprocessor,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> None:
        if k1 < 0:
            raise ValueError(f"k1 negatif olamaz: {k1}")
        if not 0 <= b <= 1:
            raise ValueError(f"b, 0 ile 1 arasında olmalı: {b}")

        self._index = index
        self._preprocessor = preprocessor
        self.k1 = k1
        self.b = b
        # Paydadaki uzunluk terimi sorgudan bağımsızdır; bir kez hesaplanır.
        average = index.average_doc_length or 1.0
        self._length_norms = [
            k1 * (1 - b + b * length / average) for length in index.doc_lengths
        ]

    @classmethod
    def from_documents(
        cls,
        documents: Iterable[Document],
        preprocessor: TextPreprocessor | None = None,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> BM25Retriever:
        """Dokümanları ön işler, indeksler ve aramaya hazır nesne döner."""
        preprocessor = preprocessor or TextPreprocessor()
        index = InvertedIndex.build(
            (doc.doc_id, preprocessor.process(doc.content)) for doc in documents
        )
        return cls(index, preprocessor, k1=k1, b=b)

    def with_parameters(self, k1: float, b: float) -> BM25Retriever:
        """Aynı indeksi farklı k1 ve b ile kullanır (yeniden indekslemeden)."""
        return BM25Retriever(self._index, self._preprocessor, k1=k1, b=b)

    @property
    def index(self) -> InvertedIndex:
        return self._index

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Terim terim ilerler: her terimin listesi skorlara eklenir."""
        if top_k <= 0:
            raise ValueError(f"top_k pozitif olmalı: {top_k}")

        scores: dict[int, float] = {}
        for term in self._preprocessor.process(query):
            idf = self.idf(term)
            for doc_index, frequency in self._index.postings(term):
                scores[doc_index] = scores.get(doc_index, 0.0) + (
                    idf * self._tf_weight(frequency, doc_index)
                )

        # Eşit skorda indekse önce eklenen doküman öne geçer; sonuçlar her
        # çalıştırmada aynı çıkar.
        best = heapq.nsmallest(top_k, scores.items(), key=lambda item: (-item[1], item[0]))
        return [SearchResult(self._index.doc_id(i), score) for i, score in best]

    def explain(self, query: str, doc_id: str) -> dict[str, float]:
        """Skorun hangi terimden ne kadar geldiğini döner."""
        doc_index = self._index.doc_index(doc_id)
        contributions: dict[str, float] = {}
        for term in self._preprocessor.process(query):
            for posting in self._index.postings(term):
                if posting.doc_index == doc_index:
                    weight = self._tf_weight(posting.term_frequency, doc_index)
                    contributions[term] = (
                        contributions.get(term, 0.0) + self.idf(term) * weight
                    )
                    break
        return contributions

    def idf(self, term: str) -> float:
        """Terimin ayırt ediciliği: nadir terim yüksek, yaygın terim düşük."""
        df = self._index.document_frequency(term)
        return math.log(1 + (self._index.document_count - df + 0.5) / (df + 0.5))

    def _tf_weight(self, frequency: int, doc_index: int) -> float:
        """Doygunluk ve uzunluk cezası uygulanmış terim frekansı."""
        return frequency * (self.k1 + 1) / (frequency + self._length_norms[doc_index])
