"""Bir arama yöntemini bütün test sorgularında çalıştırıp puanlar."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean

from hybrid_search.config import RETRIEVAL_DEPTH
from hybrid_search.dataset import Dataset
from hybrid_search.evaluation.metrics import average_precision, ndcg_at_k, recall_at_k
from hybrid_search.retrieval.base import Retriever

Metric = Callable[[Sequence[str], Mapping[str, int]], float]

METRICS: dict[str, Metric] = {
    "NDCG@10": lambda ranking, relevance: ndcg_at_k(ranking, relevance, 10),
    "MAP": average_precision,
    "Recall@10": lambda ranking, relevance: recall_at_k(ranking, relevance, 10),
    "Recall@100": lambda ranking, relevance: recall_at_k(ranking, relevance, 100),
}


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Bir yöntemin değerlendirme çıktısı."""

    retriever_name: str
    # Sorgu bazındaki skorlar saklanır: istatistiksel testler ve hata analizi
    # yalnızca ortalamayla yapılamaz.
    per_query: dict[str, dict[str, float]]
    latencies_ms: list[float]

    @property
    def means(self) -> dict[str, float]:
        """Her metriğin sorgular üzerindeki ortalaması."""
        return {
            name: fmean(scores[name] for scores in self.per_query.values())
            for name in METRICS
        }

    @property
    def mean_latency_ms(self) -> float:
        return fmean(self.latencies_ms)

    def to_dict(self) -> dict:
        """JSON olarak kaydedilebilecek özet."""
        return {
            "retriever": self.retriever_name,
            "query_count": len(self.per_query),
            "metrics": {name: round(value, 4) for name, value in self.means.items()},
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "per_query": self.per_query,
        }


class Evaluator:
    """Yöntemleri aynı sorgu ve etiketlerle, aynı koşullarda karşılaştırır."""

    def __init__(self, dataset: Dataset, depth: int = RETRIEVAL_DEPTH) -> None:
        if not dataset.queries:
            raise ValueError("Değerlendirilecek sorgu yok.")
        self._dataset = dataset
        self._depth = depth

    def evaluate(self, retriever: Retriever) -> EvaluationResult:
        """Yöntemi her sorguda çalıştırır; skorları ve süreleri toplar."""
        per_query: dict[str, dict[str, float]] = {}
        latencies: list[float] = []
        for query_id, text in self._dataset.queries.items():
            start = time.perf_counter()
            results = retriever.search(text, top_k=self._depth)
            latencies.append((time.perf_counter() - start) * 1000)

            ranking = [result.doc_id for result in results]
            relevance = self._dataset.qrels[query_id]
            per_query[query_id] = {
                name: metric(ranking, relevance) for name, metric in METRICS.items()
            }
        return EvaluationResult(retriever.name, per_query, latencies)
