"""RAG hattının ölçülmesi.

Cevabın doğruluğu burada ölçülmez; bunun için insan değerlendirmesi gerekir.
Ölçülen şey, sistemin doğru kaynağa ulaşıp ulaşmadığı ve onu gösterip
göstermediğidir. Bunun için hazır alakalılık etiketleri yeterlidir.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Mapping
from pathlib import Path
from statistics import fmean

from experiments.rankings import Run
from hybrid_search.config import RAG_DOCUMENTS
from hybrid_search.dataset import Dataset
from hybrid_search.engine import SearchEngine

logger = logging.getLogger(__name__)

OFF_TOPIC_PATH = Path(__file__).with_name("off_topic_questions.json")
SAMPLE_SIZE = 50


def measure_source_retrieval(test: Dataset, runs: Mapping[str, Run]) -> dict[str, float]:
    """Modele verilen ilk 4 dokümanda en az bir doğru doküman bulunan sorgu oranı."""
    return {
        name: fmean(
            any(test.qrels[q].get(r.doc_id, 0) > 0 for r in results[:RAG_DOCUMENTS])
            for q, results in run.items()
        )
        for name, run in runs.items()
    }


def measure_topic_check(engine: SearchEngine, test: Dataset) -> dict:
    """Konu kontrolü doğru soruyu geçiriyor, konu dışını durduruyor mu?"""
    off_topic = json.loads(OFF_TOPIC_PATH.read_text(encoding="utf-8"))
    return {
        "on_topic_count": len(test.queries),
        "on_topic_accepted": fmean(
            engine.rag.is_on_topic(q) for q in test.queries.values()
        ),
        "off_topic_count": len(off_topic),
        "off_topic_rejected": fmean(not engine.rag.is_on_topic(q) for q in off_topic),
    }


def measure_answers(engine: SearchEngine, test: Dataset) -> dict:
    """Rastgele 50 sorguda üretilen cevapların kaynak gösterme başarısı."""
    sample = random.Random(0).sample(sorted(test.queries), SAMPLE_SIZE)
    engine.rag.answer("Does vitamin D affect bone health?")  # model yüklenmesi süreye karışmasın
    records = []
    for count, query_id in enumerate(sample, start=1):
        question = f"Is it true that {test.queries[query_id].rstrip('.')}?"
        start = time.perf_counter()
        answer = engine.rag.answer(question)
        relevant = {d for d, grade in test.qrels[query_id].items() if grade > 0}
        retrieved = {s.document.doc_id for s in answer.sources}
        cited = {
            s.document.doc_id for s in answer.sources if s.number in answer.cited_numbers
        }
        records.append({
            "question": question,
            "answer": [{"text": s.text, "citations": s.citations} for s in answer.sentences],
            "seconds": round(time.perf_counter() - start, 1),
            "relevant_retrieved": bool(retrieved & relevant),
            "relevant_cited": bool(cited & relevant),
        })
        if count % 10 == 0:
            logger.info("  cevap: %d/%d", count, SAMPLE_SIZE)

    answered = [r for r in records if r["answer"]]
    sentences = [s for r in answered for s in r["answer"]]
    reachable = [r for r in answered if r["relevant_retrieved"]]
    return {
        "sample_size": SAMPLE_SIZE,
        "answered": len(answered) / len(records),
        "sentences_with_source": fmean(bool(s["citations"]) for s in sentences),
        # Doğru doküman modele verilmişken cevapta gerçekten kaynak gösterildi mi?
        "relevant_cited_when_retrieved": fmean(r["relevant_cited"] for r in reachable),
        "relevant_retrieved": fmean(r["relevant_retrieved"] for r in records),
        "mean_seconds": fmean(r["seconds"] for r in records),
        "records": records,
    }
