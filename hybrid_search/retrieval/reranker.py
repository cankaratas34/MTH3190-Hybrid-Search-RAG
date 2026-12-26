"""Cross-encoder ile yeniden sıralama (ikinci aşama).

Bi-encoder sorguyu ve dokümanı ayrı ayrı vektöre çevirir: hızlıdır ama ikisini
yan yana görmez. Cross-encoder ikisini tek metin gibi birlikte okur, kelimeler
arasındaki ilişkiyi görür. Karşılığında her (sorgu, doküman) çifti için model
baştan çalışır; bu yüzden yalnızca ilk aşamanın en iyi adaylarına uygulanır.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from functools import cached_property

from hybrid_search.config import RERANK_CANDIDATES, RERANK_MODEL, RERANK_REVISION
from hybrid_search.model_loading import load_sentence_model
from hybrid_search.retrieval.base import Retriever, SearchResult


class PairScorer(ABC):
    """Bir sorgu ile dokümanların uygunluğunu birlikte okuyarak puanlar."""

    @abstractmethod
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Her metin için bir uygunluk puanı döner (yüksek daha iyi)."""


class CrossEncoderScorer(PairScorer):
    """Sentence-Transformers kütüphanesindeki bir cross-encoder'ı kullanır."""

    def __init__(
        self,
        model_name: str = RERANK_MODEL,
        revision: str = RERANK_REVISION,
        batch_size: int = 16,
    ) -> None:
        self._model_name = model_name
        self._revision = revision
        self._batch_size = batch_size

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        scores = self._model.predict(
            [(query, text) for text in texts],
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        return [float(score) for score in scores]

    @cached_property
    def _model(self):
        return load_sentence_model("CrossEncoder", self._model_name, self._revision)


class RerankingRetriever(Retriever):
    """Başka bir yöntemin ilk sonuçlarını cross-encoder ile yeniden sıralar."""

    name = "Hibrit + CE"

    def __init__(
        self,
        base: Retriever,
        scorer: PairScorer,
        texts: Mapping[str, str],
        candidates: int = RERANK_CANDIDATES,
    ) -> None:
        if candidates <= 0:
            raise ValueError(f"Aday sayısı pozitif olmalı: {candidates}")
        self._base = base
        self._scorer = scorer
        self._texts = texts
        self._candidates = candidates

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Adayları yeniden sıralar; geri kalanlar ilk aşamadaki sırasını korur."""
        results = self._base.search(query, max(top_k, self._candidates))
        if not results:
            return []

        head, tail = results[: self._candidates], results[self._candidates :]
        scores = self._scorer.score(query, [self._texts[r.doc_id] for r in head])
        reranked = sorted(
            (SearchResult(r.doc_id, s) for r, s in zip(head, scores, strict=True)),
            key=lambda result: result.score,
            reverse=True,
        )
        return (reranked + tail)[:top_k]
