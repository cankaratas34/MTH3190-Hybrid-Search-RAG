"""Bütün deneyleri çalıştırıp sonuçları ve grafikleri kaydeder."""

from __future__ import annotations

import json
import logging

from experiments import rag_study, studies
from experiments.rankings import CachedPairScorer
from hybrid_search.config import RESULTS_DIR
from hybrid_search.dataset import SciFactLoader
from hybrid_search.engine import SearchEngine
from hybrid_search.retrieval.reranker import CrossEncoderScorer

logger = logging.getLogger(__name__)

RESULTS_PATH = RESULTS_DIR / "experiments.json"


def run_experiments() -> dict:
    """Deneyleri sırayla çalıştırır ve results/experiments.json'a yazar."""
    loader = SciFactLoader()
    train, test = loader.load("train"), loader.load("test")
    engine = SearchEngine(test.documents)

    logger.info("1/5 Parametre taraması (train, %d sorgu)...", len(train.queries))
    tuning = studies.tune_parameters(engine, train)
    dense_weight = tuning["weighted"]["best"]

    logger.info("2/5 Cross-encoder puanları (en uzun adım, ilk seferde 20-40 dakika)...")
    runs = studies.build_test_runs(engine, test.queries, dense_weight)
    scorer = CachedPairScorer(CrossEncoderScorer(), engine)
    scorer.prepare(
        test.queries, [runs[studies.BM25], runs[studies.HYBRID]], max(studies.RERANK_DEPTHS)
    )

    logger.info("3/5 Yöntem karşılaştırmaları (test, %d sorgu)...", len(test.queries))
    all_runs = {
        **runs, studies.RERANKED: studies.rerank_all(test, runs[studies.HYBRID], scorer)
    }
    results = {
        "tuning": tuning,
        "tuned_on_test": studies.evaluate_tuned_parameters(engine, test, runs, tuning),
        "comparison": studies.compare_methods(test, all_runs),
        "overlap": studies.compare_by_overlap(test, all_runs),
        "synonyms": studies.compare_on_synonyms(engine, test, runs, dense_weight),
        "reranking": studies.measure_reranking(test, runs, scorer),
        "examples": studies.find_examples(engine, test, runs),
    }

    logger.info("4/5 RAG ölçümleri (50 cevap üretiliyor, 10-20 dakika)...")
    results["rag"] = {
        "source_retrieval": rag_study.measure_source_retrieval(test, runs),
        "topic_check": rag_study.measure_topic_check(engine, test),
        "answers": rag_study.measure_answers(engine, test),
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return results
