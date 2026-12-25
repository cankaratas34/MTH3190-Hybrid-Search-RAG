"""Metrik testleri: elle hesap ve pytrec_eval ile sağlama."""

import math
import random

import pytest
import pytrec_eval

from hybrid_search.dataset import Dataset
from hybrid_search.evaluation.evaluator import Evaluator
from hybrid_search.evaluation.metrics import average_precision, ndcg_at_k, recall_at_k
from hybrid_search.retrieval.base import Retriever, SearchResult

RANKING = ["a", "x", "b", "y"]
RELEVANCE = {"a": 1, "b": 1, "kacan": 1}


def test_metrics_match_hand_calculation():
    assert recall_at_k(RANKING, RELEVANCE, 2) == pytest.approx(1 / 3)
    assert average_precision(RANKING, RELEVANCE) == pytest.approx((1 / 1 + 2 / 3) / 3)

    dcg = 1 + 1 / math.log2(4)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKING, RELEVANCE, 10) == pytest.approx(dcg / ideal)


def test_perfect_and_empty_rankings():
    assert ndcg_at_k(["a", "b", "kacan"], RELEVANCE, 10) == pytest.approx(1.0)
    for ranking, relevance in (([], RELEVANCE), (RANKING, {}), (RANKING, {"a": 0})):
        assert ndcg_at_k(ranking, relevance, 10) == 0.0
        assert average_precision(ranking, relevance) == 0.0
        assert recall_at_k(ranking, relevance, 10) == 0.0


def test_metrics_agree_with_pytrec_eval():
    """Rastgele sıralamalarda standart TREC aracıyla aynı sonucu vermeli."""
    rng = random.Random(42)
    doc_ids = [f"d{i}" for i in range(200)]
    qrels = {
        f"q{q}": {doc: rng.randint(0, 3) for doc in rng.sample(doc_ids, 15)}
        for q in range(50)
    }
    rankings = {query: rng.sample(doc_ids, 100) for query in qrels}
    # pytrec_eval sıralamayı skordan çıkarır; skor olarak ters sıra veriliyor.
    run = {
        query: {doc: float(-rank) for rank, doc in enumerate(ranking)}
        for query, ranking in rankings.items()
    }
    reference = pytrec_eval.RelevanceEvaluator(
        qrels, {"ndcg_cut_10", "map", "recall_10"}
    ).evaluate(run)

    for query, ranking in rankings.items():
        expected = reference[query]
        assert ndcg_at_k(ranking, qrels[query], 10) == pytest.approx(expected["ndcg_cut_10"])
        assert average_precision(ranking, qrels[query]) == pytest.approx(expected["map"])
        assert recall_at_k(ranking, qrels[query], 10) == pytest.approx(expected["recall_10"])


class _FixedRetriever(Retriever):
    name = "sabit"

    def search(self, query, top_k=10):
        return [SearchResult("a", 1.0)] if query == "bulunur" else []


def test_evaluator_averages_over_queries():
    dataset = Dataset(
        documents=[],
        queries={"q1": "bulunur", "q2": "bulunmaz"},
        qrels={"q1": {"a": 1}, "q2": {"a": 1}},
    )
    result = Evaluator(dataset).evaluate(_FixedRetriever())

    assert result.per_query["q1"]["NDCG@10"] == 1.0
    assert result.means["NDCG@10"] == 0.5
    assert len(result.latencies_ms) == 2
