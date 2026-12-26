"""Deneylerde kullanılan sıralamaların bir kez hesaplanıp saklanması."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

from hybrid_search.config import DATA_DIR, RERANK_MODEL, RERANK_REVISION, RETRIEVAL_DEPTH
from hybrid_search.engine import SearchEngine
from hybrid_search.evaluation.metrics import ndcg_at_k
from hybrid_search.retrieval.base import Retriever, SearchResult
from hybrid_search.retrieval.fusion import FusionMethod
from hybrid_search.retrieval.reranker import PairScorer

logger = logging.getLogger(__name__)

Run = dict[str, list[SearchResult]]


def search_all(retriever: Retriever, queries: Mapping[str, str]) -> Run:
    """Bütün sorguların ilk 100 sonucu."""
    return {
        query_id: retriever.search(text, top_k=RETRIEVAL_DEPTH)
        for query_id, text in queries.items()
    }


def fuse_all(fusion: FusionMethod, first: Run, second: Run) -> Run:
    return {
        query_id: fusion.fuse([first[query_id], second[query_id]])[:RETRIEVAL_DEPTH]
        for query_id in first
    }


def ndcg_scores(run: Run, qrels: Mapping[str, Mapping[str, int]]) -> dict[str, float]:
    """Sorgu başına NDCG@10."""
    return {
        query_id: ndcg_at_k([result.doc_id for result in results], qrels[query_id], 10)
        for query_id, results in run.items()
    }


class CachedPairScorer:
    """Cross-encoder puanlarını diske yazar.

    Aday sayısını değiştiren deneyler aynı çiftleri tekrar tekrar kullanır;
    modeli her seferinde çalıştırmak saatler sürerdi.
    """

    def __init__(
        self, scorer: PairScorer, engine: SearchEngine, directory: Path = DATA_DIR / "cache"
    ) -> None:
        self._scorer = scorer
        self._engine = engine
        model_key = hashlib.sha256(f"{RERANK_MODEL}@{RERANK_REVISION}".encode()).hexdigest()[:12]
        self._path = Path(directory) / f"cross_encoder_{model_key}.json"
        self._scores: dict[str, dict[str, float]] = {}
        if self._path.is_file():
            self._scores = json.loads(self._path.read_text(encoding="utf-8"))

    def prepare(self, queries: Mapping[str, str], runs: Sequence[Run], depth: int) -> None:
        """Verilen listelerin ilk `depth` sonucunu puanlar."""
        for count, (query_id, query) in enumerate(queries.items(), start=1):
            known = self._scores.setdefault(query, {})
            candidates = dict.fromkeys(
                result.doc_id for run in runs for result in run[query_id][:depth]
            )
            missing = [doc_id for doc_id in candidates if doc_id not in known]
            if missing:
                texts = [self._engine.document(doc_id).content for doc_id in missing]
                known.update(zip(missing, self._scorer.score(query, texts), strict=True))
            if count % 25 == 0:
                logger.info("  cross-encoder: %d/%d sorgu", count, len(queries))
                self._save()
        self._save()

    def rerank(self, query: str, results: Sequence[SearchResult], depth: int) -> list[SearchResult]:
        """İlk `depth` sonucu puanına göre sıralar, gerisini olduğu gibi bırakır."""
        scores = self._scores[query]
        head = [SearchResult(r.doc_id, scores[r.doc_id]) for r in results[:depth]]
        return sorted(head, key=lambda r: r.score, reverse=True) + list(results[depth:])

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._scores), encoding="utf-8")
