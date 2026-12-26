"""Deneyler. Her fonksiyon bir soruya cevap verir ve JSON'a yazılabilir sonuç döner.

Kural: parametreler yalnızca train sorgularıyla seçilir, başarım yalnızca test
sorgularında raporlanır. Aynı sorgularla hem ayar yapıp hem ölçmek sonucu
olduğundan iyi gösterirdi.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import fmean

from experiments.query_groups import SynonymRewriter, group_by_overlap, lexical_overlap
from experiments.rankings import CachedPairScorer, Run, fuse_all, ndcg_scores, search_all
from hybrid_search.config import RERANK_CANDIDATES
from hybrid_search.dataset import Dataset
from hybrid_search.engine import SearchEngine
from hybrid_search.evaluation.evaluator import METRICS
from hybrid_search.evaluation.significance import (
    bootstrap_interval,
    holm_correction,
    paired_randomization_test,
)
from hybrid_search.retrieval.fusion import ReciprocalRankFusion, WeightedScoreFusion
from hybrid_search.text.preprocessor import TextPreprocessor

K1_VALUES = (0.4, 0.8, 1.2, 1.6, 2.0, 2.4)
B_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)
RRF_K_VALUES = (0, 5, 10, 20, 40, 60, 100, 200)
DENSE_WEIGHTS = tuple(i / 10 for i in range(11))
RERANK_DEPTHS = (5, 10, 20, 50)

BM25, DENSE, HYBRID = "BM25", "Dense", "Hibrit (RRF)"
WEIGHTED, RERANKED = "Hibrit (ağırlıklı)", "Hibrit + CE"


def tune_parameters(engine: SearchEngine, train: Dataset) -> dict:
    """BM25 (k1, b), RRF (k) ve dense ağırlığının train NDCG@10'a etkisi."""
    grid = [
        [
            _mean(ndcg_scores(
                search_all(engine.bm25.with_parameters(k1, b), train.queries), train.qrels
            ))
            for b in B_VALUES
        ]
        for k1 in K1_VALUES
    ]
    bm25 = search_all(engine.bm25, train.queries)
    dense = search_all(engine.dense, train.queries)
    rrf = [
        _mean(ndcg_scores(fuse_all(ReciprocalRankFusion(k), bm25, dense), train.qrels))
        for k in RRF_K_VALUES
    ]
    weighted = [
        _mean(ndcg_scores(
            fuse_all(WeightedScoreFusion((1 - weight, weight)), bm25, dense), train.qrels
        ))
        for weight in DENSE_WEIGHTS
    ]
    best_k1, best_b = max(
        ((k1, b) for k1 in range(len(K1_VALUES)) for b in range(len(B_VALUES))),
        key=lambda cell: grid[cell[0]][cell[1]],
    )
    return {
        "query_count": len(train.queries),
        "bm25": {
            "k1": K1_VALUES, "b": B_VALUES, "ndcg": grid,
            "best": {"k1": K1_VALUES[best_k1], "b": B_VALUES[best_b]},
        },
        "rrf": {
            "k": RRF_K_VALUES, "ndcg": rrf, "best": RRF_K_VALUES[rrf.index(max(rrf))],
        },
        "weighted": {
            "dense_weight": DENSE_WEIGHTS, "ndcg": weighted,
            "best": DENSE_WEIGHTS[weighted.index(max(weighted))],
        },
    }


def build_test_runs(
    engine: SearchEngine, queries: Mapping[str, str], dense_weight: float
) -> dict[str, Run]:
    """Cross-encoder dışındaki dört yöntemin sıralamaları."""
    bm25 = search_all(engine.bm25, queries)
    dense = search_all(engine.dense, queries)
    return {
        BM25: bm25,
        DENSE: dense,
        HYBRID: fuse_all(ReciprocalRankFusion(), bm25, dense),
        WEIGHTED: fuse_all(
            WeightedScoreFusion((1 - dense_weight, dense_weight)), bm25, dense
        ),
    }


def compare_methods(test: Dataset, runs: Mapping[str, Run]) -> dict:
    """Bütün test sorgularında yöntemler ve aralarındaki farkın anlamlılığı."""
    ndcg = {name: ndcg_scores(run, test.qrels) for name, run in runs.items()}
    methods = {}
    for name, run in runs.items():
        rankings = {q: [r.doc_id for r in results] for q, results in run.items()}
        methods[name] = {
            metric: fmean(function(rankings[q], test.qrels[q]) for q in rankings)
            for metric, function in METRICS.items()
        }
        methods[name]["ndcg_interval"] = bootstrap_interval(list(ndcg[name].values()))
    pairs = [
        (HYBRID, BM25), (HYBRID, DENSE), (DENSE, BM25), (HYBRID, WEIGHTED), (HYBRID, RERANKED),
    ]
    return {
        "query_count": len(test.queries),
        "methods": methods,
        "tests": _compare_pairs(ndcg, pairs, list(test.queries)),
    }


def evaluate_tuned_parameters(
    engine: SearchEngine, test: Dataset, runs: Mapping[str, Run], tuning: Mapping
) -> dict:
    """Train'de seçilen değerler, varsayılanlara göre test'te bir şey kazandırıyor mu?"""
    tuned_runs = {
        BM25: search_all(
            engine.bm25.with_parameters(**tuning["bm25"]["best"]), test.queries
        ),
        HYBRID: fuse_all(
            ReciprocalRankFusion(tuning["rrf"]["best"]), runs[BM25], runs[DENSE]
        ),
    }
    result = {}
    for name, tuned_run in tuned_runs.items():
        default = ndcg_scores(runs[name], test.qrels)
        tuned = ndcg_scores(tuned_run, test.qrels)
        result[name] = {
            "default_ndcg": _mean(default),
            "tuned_ndcg": _mean(tuned),
            "p_value": paired_randomization_test(
                list(tuned.values()), list(default.values())
            ),
        }
    return result


def compare_by_overlap(test: Dataset, runs: Mapping[str, Run]) -> list[dict]:
    """Sorgu ile doğru doküman az kelime paylaşınca hangi yöntem ayakta kalıyor?"""
    ndcg = {name: ndcg_scores(run, test.qrels) for name, run in runs.items()}
    groups = group_by_overlap(lexical_overlap(test, TextPreprocessor()))
    return [
        {
            "group": group,
            "query_count": len(query_ids),
            "ndcg": {
                name: fmean(scores[q] for q in query_ids) for name, scores in ndcg.items()
            },
            "intervals": {
                name: bootstrap_interval([scores[q] for q in query_ids])
                for name, scores in ndcg.items()
            },
            "tests": _compare_pairs(
                ndcg, [(DENSE, BM25), (HYBRID, BM25), (HYBRID, DENSE)], query_ids
            ),
        }
        for group, query_ids in groups.items()
    ]


def compare_on_synonyms(
    engine: SearchEngine, test: Dataset, runs: Mapping[str, Run], dense_weight: float
) -> dict:
    """Aynı sorgu eş anlamlı kelimelerle yazılınca başarım ne kadar düşüyor?"""
    rewriter = SynonymRewriter()
    rewritten = {
        q: new for q, text in test.queries.items() if (new := rewriter.rewrite(text)) != text
    }
    new_runs = build_test_runs(engine, rewritten, dense_weight)
    result = {"query_count": len(rewritten), "methods": {}, "examples": []}
    after = {}
    for name in (BM25, DENSE, HYBRID):
        original = ndcg_scores({q: runs[name][q] for q in rewritten}, test.qrels)
        after[name] = ndcg_scores(new_runs[name], test.qrels)
        result["methods"][name] = {
            "original": _mean(original),
            "synonym": _mean(after[name]),
            "p_value": paired_randomization_test(
                list(original.values()), list(after[name].values())
            ),
        }
    result["tests"] = _compare_pairs(
        after, [(DENSE, BM25), (HYBRID, BM25), (HYBRID, DENSE)], list(rewritten)
    )
    result["examples"] = [
        {"original": test.queries[q], "synonym": rewritten[q]} for q in list(rewritten)[:5]
    ]
    return result


def measure_reranking(
    test: Dataset, runs: Mapping[str, Run], scorer: CachedPairScorer
) -> dict:
    """Cross-encoder'ın katkısı: ilk aşamaya ve aday sayısına göre NDCG@10."""
    result: dict = {"depths": RERANK_DEPTHS, "first_stages": {}}
    for name in (BM25, HYBRID):
        before = ndcg_scores(runs[name], test.qrels)
        after, p_values = [], []
        for depth in RERANK_DEPTHS:
            scores = ndcg_scores(rerank_all(test, runs[name], scorer, depth), test.qrels)
            after.append(_mean(scores))
            p_values.append(
                paired_randomization_test(list(scores.values()), list(before.values()))
            )
        result["first_stages"][name] = {
            "before": _mean(before),
            "after": after,
            "p_values": holm_correction(p_values),
        }
    return result


def rerank_all(
    test: Dataset, run: Run, scorer: CachedPairScorer, depth: int = RERANK_CANDIDATES
) -> Run:
    return {q: scorer.rerank(test.queries[q], results, depth) for q, results in run.items()}


def find_examples(engine: SearchEngine, test: Dataset, runs: Mapping[str, Run]) -> dict:
    """Hata analizi: yöntemlerin en çok ayrıştığı ve hepsinin zorlandığı sorgular."""
    ndcg = {name: ndcg_scores(runs[name], test.qrels) for name in (BM25, DENSE, HYBRID)}

    def describe(query_id: str) -> dict:
        relevant = [doc for doc, grade in test.qrels[query_id].items() if grade > 0]
        return {
            "query": test.queries[query_id],
            "relevant": [engine.document(doc_id).title for doc_id in relevant],
            "ranks": {name: _best_rank(runs[name][query_id], relevant) for name in ndcg},
        }

    gap = {q: ndcg[DENSE][q] - ndcg[BM25][q] for q in test.queries}
    by_gap = sorted(gap, key=lambda q: (gap[q], q))
    return {
        "dense_wins": [describe(q) for q in by_gap[-4:][::-1]],
        "bm25_wins": [describe(q) for q in by_gap[:4]],
        "all_fail": [
            describe(q) for q in test.queries if not any(ndcg[name][q] for name in ndcg)
        ][:4],
        "all_fail_count": sum(
            not any(ndcg[name][q] for name in ndcg) for q in test.queries
        ),
    }


def _best_rank(results: Sequence, relevant: Sequence[str]) -> int | None:
    """İlk doğru dokümanın sırası; ilk 100'de yoksa None."""
    ranks = [rank for rank, r in enumerate(results, start=1) if r.doc_id in relevant]
    return ranks[0] if ranks else None


def _compare_pairs(
    scores: Mapping[str, Mapping[str, float]],
    pairs: Sequence[tuple[str, str]],
    query_ids: Sequence[str],
) -> list[dict]:
    pairs = [pair for pair in pairs if pair[0] in scores and pair[1] in scores]
    values = {name: [by_query[q] for q in query_ids] for name, by_query in scores.items()}
    p_values = [paired_randomization_test(values[a], values[b]) for a, b in pairs]
    return [
        {"first": a, "second": b, "difference": fmean(values[a]) - fmean(values[b]),
         "p_value": p, "p_holm": corrected}
        for (a, b), p, corrected in zip(pairs, p_values, holm_correction(p_values), strict=True)
    ]


def _mean(scores: Mapping[str, float]) -> float:
    return fmean(scores.values())
