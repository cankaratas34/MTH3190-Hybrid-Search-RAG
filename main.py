"""Komut satırı giriş noktası.

    python main.py prepare              veri setini, modelleri ve vektörleri hazırlar
    python main.py app                  web arayüzünü açar
    python main.py ask "soru"           soruyu kaynak göstererek cevaplar
    python main.py search "sorgu"       arama yapar
    python main.py evaluate             yöntemleri test sorgularında karşılaştırır
    python main.py experiments          rapordaki deneyleri ve grafikleri üretir
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys

from hybrid_search.config import RESULTS_DIR, ROOT_DIR
from hybrid_search.dataset import SPLITS, SciFactLoader
from hybrid_search.engine import METHODS, SearchEngine
from hybrid_search.errors import HybridSearchError
from hybrid_search.evaluation.evaluator import EvaluationResult, Evaluator

logger = logging.getLogger(__name__)


def run_prepare(_: argparse.Namespace) -> None:
    engine = SearchEngine(SciFactLoader().load_documents())
    for method in METHODS:
        # Bir deneme araması, gereken bütün model ve vektörleri hazırlar.
        engine.retriever(method).search("vitamin D", top_k=1)
    logger.info("Dil modeli hazırlanıyor (ilk seferde yaklaşık 1,8 GB iner)...")
    engine.rag.answer("Does vitamin D affect bone health?")
    logger.info("Her şey hazır.")


def run_app(_: argparse.Namespace) -> None:
    print("Arayüz açılıyor: http://localhost:8501 (kapatmak için Ctrl+C)")
    try:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", "app.py"], cwd=ROOT_DIR, check=False
        )
    except KeyboardInterrupt:
        print("Arayüz kapatıldı.")


def run_ask(args: argparse.Namespace) -> None:
    engine = SearchEngine(SciFactLoader().load_documents())
    answer = engine.rag.answer(args.question)
    if not answer.is_answered:
        print("Koleksiyondaki dokümanlar bu soruyu cevaplamıyor.")
    for sentence in answer.sentences:
        citations = "".join(f"[{number}]" for number in sentence.citations)
        print(f"{sentence.text} {citations or '(kaynakla eşleşmedi)'}")
    if answer.sources:
        print("\nBulunan dokümanlar:")
    for source in answer.sources:
        print(f"[{source.number}] {source.document.title} (doküman {source.document.doc_id})")


def run_search(args: argparse.Namespace) -> None:
    engine = SearchEngine(SciFactLoader().load_documents())
    results = engine.retriever(args.method).search(args.query, top_k=args.top_k)
    if not results:
        print("Sonuç bulunamadı.")
        return

    explain = _build_explainer(engine, args.method, args.query)
    for rank, result in enumerate(results, start=1):
        print(f"{rank}. [{result.score:.4f}] {engine.document(result.doc_id).title}")
        print(f"   doküman {result.doc_id}{explain(result.doc_id)}")


def _build_explainer(engine: SearchEngine, method: str, query: str):
    """Bir sonucun neden o sırada olduğunu kısaca yazan fonksiyonu döner."""
    if method == "bm25":

        def explain_terms(doc_id: str) -> str:
            contributions = engine.bm25.explain(query, doc_id)
            ordered = sorted(contributions.items(), key=lambda item: -item[1])
            return " | " + ", ".join(f"{term} {score:.2f}" for term, score in ordered)

        return explain_terms

    if method in ("hybrid", "rerank"):
        ranks = {
            name: {result.doc_id: rank for rank, result in enumerate(results, start=1)}
            for name, results in engine.hybrid.search_sources(query).items()
        }

        def explain_ranks(doc_id: str) -> str:
            return " | " + ", ".join(
                f"{name}: {positions[doc_id]}. sıra" if doc_id in positions
                else f"{name}: listede yok"
                for name, positions in ranks.items()
            )

        return explain_ranks

    return lambda doc_id: ""


def run_evaluate(args: argparse.Namespace) -> None:
    dataset = SciFactLoader().load(args.split)
    engine = SearchEngine(dataset.documents)
    evaluator = Evaluator(dataset)
    RESULTS_DIR.mkdir(exist_ok=True)

    results = []
    for method in [args.method] if args.method else METHODS:
        logger.info("%s ölçülüyor (%d sorgu)...", method, len(dataset.queries))
        retriever = engine.retriever(method)
        # Modelin ilk yüklenme süresi sorgu süresine karışmasın.
        retriever.search("warm up", top_k=1)
        result = evaluator.evaluate(retriever)
        results.append(result)
        path = RESULTS_DIR / f"{method}_{args.split}.json"
        path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")

    print()
    _print_table(results)
    print("\nSorgu bazındaki skorlar results/ klasörüne kaydedildi.")


def run_all_experiments(_: argparse.Namespace) -> None:
    # Grafik kütüphanesi yalnızca bu komutta gerekir.
    from experiments.plots import draw_all
    from experiments.runner import run_experiments

    results = run_experiments()
    logger.info("5/5 Grafikler çiziliyor...")
    draw_all(results)
    logger.info("Bitti: results/experiments.json ve docs/figures/")


def _print_table(results: list[EvaluationResult]) -> None:
    columns = list(results[0].means)
    print(f"{'Yöntem':<12}" + "".join(f"{name:>12}" for name in columns) + f"{'ms/sorgu':>12}")
    for result in results:
        scores = "".join(f"{result.means[name]:>12.4f}" for name in columns)
        print(f"{result.retriever_name:<12}{scores}{result.mean_latency_ms:>12.2f}")


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("pozitif bir sayı olmalı")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hibrit arama ve RAG sistemi")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser(
        "prepare", help="veri setini, modelleri ve doküman vektörlerini hazırlar"
    )
    prepare.set_defaults(handler=run_prepare)

    app = commands.add_parser("app", help="web arayüzünü tarayıcıda açar")
    app.set_defaults(handler=run_app)

    ask = commands.add_parser("ask", help="soruyu kaynak göstererek cevaplar (RAG)")
    ask.add_argument("question", help="İngilizce soru")
    ask.set_defaults(handler=run_ask)

    search = commands.add_parser("search", help="koleksiyonda arama yapar")
    search.add_argument("query", help="İngilizce arama sorgusu")
    search.add_argument("--method", choices=METHODS, default="hybrid", help="arama yöntemi")
    search.add_argument("--top-k", type=_positive_int, default=5, help="sonuç sayısı")
    search.set_defaults(handler=run_search)

    evaluate = commands.add_parser("evaluate", help="başarımı hazır etiketlerle ölçer")
    evaluate.add_argument("--method", choices=METHODS, help="tek yöntem (varsayılan: hepsi)")
    evaluate.add_argument("--split", choices=SPLITS, default="test", help="sorgu bölümü")
    evaluate.set_defaults(handler=run_evaluate)

    experiments = commands.add_parser(
        "experiments", help="rapordaki deneyleri ve grafikleri yeniden üretir (yaklaşık 1 saat)"
    )
    experiments.set_defaults(handler=run_all_experiments)
    return parser


def _configure_output() -> None:
    # Windows konsolu varsayılan olarak UTF-8 değildir; Türkçe ve Yunan
    # harflerini yazarken hata vermesin.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for package in ("hybrid_search", "experiments"):
        logging.getLogger(package).setLevel(logging.INFO)
    logger.setLevel(logging.INFO)
    # Hugging Face'in Windows'a özgü, sonucu etkilemeyen önbellek uyarısı.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def main() -> int:
    _configure_output()
    args = build_parser().parse_args()
    try:
        args.handler(args)
    except HybridSearchError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nİptal edildi.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
