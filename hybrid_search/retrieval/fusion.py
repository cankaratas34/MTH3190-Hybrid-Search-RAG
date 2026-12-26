"""İki sıralı listeyi birleştirme yöntemleri, sıfırdan.

BM25 skorları 20-30'lara çıkarken kosinüs 0 ile 1 arasındadır; ikisi doğrudan
toplanamaz. Buradaki iki yöntem bu sorunu farklı çözer.

Reciprocal Rank Fusion (RRF) skorlara hiç bakmaz, yalnızca sıralara bakar:

    RRF(d) = toplam( 1 / (k + sıra_i(d)) )

k = 60, ilk sıraların avantajını yumuşatır: 1. sıra 1/61, 2. sıra 1/62 puan
alır. k = 0 olsaydı 1. sıra 2.'nin iki katı puan alır ve tek bir listenin
birincisi sonucu belirlerdi. Büyük k ile iki listede de üst sıralarda olan
doküman, yalnızca birinde birinci olanın önüne geçebilir.

Ağırlıklı skor birleştirme ise skorları önce 0-1 aralığına çeker (min-max),
sonra ağırlıklı toplar:

    skor(d) = toplam( w_i * (s_i(d) - min_i) / (max_i - min_i) )

Skor farklarını korur ama ağırlıkların etiketli veriyle ayarlanması gerekir.

RRF kaynağı: G. V. Cormack, C. L. A. Clarke, S. Büttcher, "Reciprocal Rank
Fusion Outperforms Condorcet and Individual Rank Learning Methods", SIGIR 2009.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from hybrid_search.config import RRF_K
from hybrid_search.retrieval.base import SearchResult


class FusionMethod(ABC):
    """Birden fazla sıralı listeyi tek listede birleştiren yöntem."""

    def fuse(self, result_lists: Sequence[Sequence[SearchResult]]) -> list[SearchResult]:
        """Listelerde geçen bütün dokümanları birleşik skora göre sıralar."""
        scores: dict[str, float] = {}
        for position, results in enumerate(result_lists):
            for doc_id, points in self._points(position, results):
                scores[doc_id] = scores.get(doc_id, 0.0) + points

        # sorted kararlıdır: eşit skorda ilk listede önce geçen doküman önde kalır.
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [SearchResult(doc_id, score) for doc_id, score in ranked]

    @abstractmethod
    def _points(
        self, position: int, results: Sequence[SearchResult]
    ) -> list[tuple[str, float]]:
        """`position` numaralı listedeki her dokümana verilecek puan."""


class ReciprocalRankFusion(FusionMethod):
    """Yalnızca sıralara bakan birleştirme."""

    def __init__(self, k: int = RRF_K) -> None:
        if k < 0:
            raise ValueError(f"k negatif olamaz: {k}")
        self.k = k

    def _points(
        self, position: int, results: Sequence[SearchResult]
    ) -> list[tuple[str, float]]:
        return [
            (result.doc_id, 1 / (self.k + rank))
            for rank, result in enumerate(results, start=1)
        ]


class WeightedScoreFusion(FusionMethod):
    """Skorları 0-1 aralığına çekip ağırlıklı toplayan birleştirme."""

    def __init__(self, weights: Sequence[float]) -> None:
        if not weights or min(weights) < 0 or sum(weights) == 0:
            raise ValueError(f"Ağırlıklar negatif olamaz ve toplamları sıfır olamaz: {weights}")
        self.weights = tuple(weights)

    def _points(
        self, position: int, results: Sequence[SearchResult]
    ) -> list[tuple[str, float]]:
        if not results:
            return []
        weight = self.weights[position]
        low = min(result.score for result in results)
        spread = max(result.score for result in results) - low
        return [
            (result.doc_id, weight * ((result.score - low) / spread if spread else 1.0))
            for result in results
        ]
