"""Yoğun vektör (dense) araması: kelimeye değil anlama göre eşleştirme.

Sorgu ve dokümanlar aynı uzayda birer vektördür. Benzerlik, aradaki açının
kosinüsüdür:

    cos(q, d) = (q . d) / (|q| |d|)

Vektörler baştan birim uzunluğa getirilirse payda 1 olur ve kosinüs düz bir
iç çarpıma iner. FAISS'teki IndexFlatIP tam olarak bu iç çarpımı hesaplar.

"Flat" indeks sorguyu bütün dokümanlarla karşılaştırır, yani sonuç kesindir.
IVF veya HNSW gibi yaklaşık indeksler milyonlarca dokümanda gerekir; 5 bin
dokümanda kesin arama zaten bir milisaniyenin altındadır.
"""

from __future__ import annotations

from collections.abc import Sequence

import faiss
import numpy as np

from hybrid_search.retrieval.base import Retriever, SearchResult
from hybrid_search.retrieval.encoder import TextEncoder


class DenseRetriever(Retriever):
    """FAISS üzerinde kosinüs benzerliğiyle arama yapar."""

    name = "Dense"

    def __init__(
        self, encoder: TextEncoder, doc_ids: Sequence[str], embeddings: np.ndarray
    ) -> None:
        if len(doc_ids) == 0 or len(doc_ids) != len(embeddings):
            raise ValueError(
                f"Doküman ({len(doc_ids)}) ve vektör ({len(embeddings)}) sayısı "
                "eşit ve sıfırdan büyük olmalı."
            )
        self._encoder = encoder
        self._doc_ids = list(doc_ids)
        self._index = faiss.IndexFlatIP(embeddings.shape[1])
        self._index.add(_to_unit_length(embeddings))

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Sorguyu vektöre çevirir ve en yakın dokümanları döner."""
        if top_k <= 0:
            raise ValueError(f"top_k pozitif olmalı: {top_k}")
        if not query.strip():
            return []

        query_vector = _to_unit_length(self._encoder.encode_query(query)[np.newaxis, :])
        scores, positions = self._index.search(
            query_vector, min(top_k, len(self._doc_ids))
        )
        return [
            SearchResult(self._doc_ids[position], float(score))
            for score, position in zip(scores[0], positions[0], strict=True)
        ]


def _to_unit_length(vectors: np.ndarray) -> np.ndarray:
    """Her satırı kendi uzunluğuna böler (L2 normalizasyonu)."""
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors / np.maximum(lengths, 1e-12))
