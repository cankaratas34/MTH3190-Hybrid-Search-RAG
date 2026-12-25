"""Reciprocal Rank Fusion (RRF), sıfırdan.

BM25 skorları 20-30'lara çıkarken kosinüs 0 ile 1 arasındadır; ikisi doğrudan
toplanamaz. RRF skorlara hiç bakmaz, yalnızca sıralara bakar:

    RRF(d) = toplam( 1 / (k + sıra_i(d)) )

k = 60, ilk sıraların avantajını yumuşatır: 1. sıra 1/61, 2. sıra 1/62 puan
alır. k = 0 olsaydı 1. sıra 2.'nin iki katı puan alır ve tek bir listenin
birincisi sonucu belirlerdi. Büyük k ile iki listede de üst sıralarda olan
doküman, yalnızca birinde birinci olanın önüne geçebilir.

Kaynak: G. V. Cormack, C. L. A. Clarke, S. Büttcher, "Reciprocal Rank Fusion
Outperforms Condorcet and Individual Rank Learning Methods", SIGIR 2009.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from hybrid_search.config import RRF_K
from hybrid_search.retrieval.base import SearchResult


class ReciprocalRankFusion:
    """Birden fazla sıralı listeyi tek listede birleştirir."""

    def __init__(self, k: int = RRF_K) -> None:
        if k < 0:
            raise ValueError(f"k negatif olamaz: {k}")
        self.k = k

    def fuse(self, result_lists: Iterable[Sequence[SearchResult]]) -> list[SearchResult]:
        """Listelerde geçen bütün dokümanları RRF skoruna göre sıralar."""
        scores: dict[str, float] = {}
        for results in result_lists:
            for rank, result in enumerate(results, start=1):
                scores[result.doc_id] = scores.get(result.doc_id, 0.0) + 1 / (self.k + rank)

        # sorted kararlıdır: eşit skorda ilk listede önce geçen doküman önde kalır.
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [SearchResult(doc_id, score) for doc_id, score in ranked]
