"""BM25 ve dense aramayı paralel çalıştırıp birleştiren hibrit erişim."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from hybrid_search.config import RETRIEVAL_DEPTH
from hybrid_search.retrieval.base import Retriever, SearchResult
from hybrid_search.retrieval.fusion import FusionMethod, ReciprocalRankFusion


class HybridRetriever(Retriever):
    """Aynı sorguyu birden fazla yönteme sorar, listeleri birleştirir (varsayılan: RRF)."""

    name = "Hibrit"

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        fusion: FusionMethod | None = None,
        depth: int = RETRIEVAL_DEPTH,
    ) -> None:
        if len(retrievers) < 2:
            raise ValueError("Hibrit arama için en az iki yöntem gerekir.")
        self._retrievers = list(retrievers)
        self._fusion = fusion or ReciprocalRankFusion()
        self._depth = depth
        self._executor = ThreadPoolExecutor(max_workers=len(self._retrievers))

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError(f"top_k pozitif olmalı: {top_k}")
        sources = self.search_sources(query, depth=max(self._depth, top_k))
        return self._fusion.fuse(list(sources.values()))[:top_k]

    def search_sources(
        self, query: str, depth: int | None = None
    ) -> dict[str, list[SearchResult]]:
        """Birleştirmeden önceki listeler: yöntem adı -> sonuçlar."""
        depth = depth or self._depth
        futures = {
            retriever.name: self._executor.submit(retriever.search, query, depth)
            for retriever in self._retrievers
        }
        return {name: future.result() for name, future in futures.items()}
