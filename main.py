"""Komut satırı giriş noktası.

    python main.py download             veri setini indirir
    python main.py search "sorgu"       arama yapar
    python main.py evaluate             test sorgularında başarımı ölçer
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from hybrid_search.config import RESULTS_DIR
from hybrid_search.dataset import SPLITS, DatasetError, SciFactLoader
from hybrid_search.evaluation.evaluator import EvaluationResult, Evaluator
from hybrid_search.retrieval.bm25 import BM25Retriever


def run_download(_: argparse.Namespace) -> None:
    SciFactLoader().download()


def run_search(args: argparse.Namespace) -> None:
    documents = {doc.doc_id: doc for doc in SciFactLoader().load_documents()}
    retriever = BM25Retriever.from_documents(documents.values())

    results = retriever.search(args.query, top_k=args.top_k)
    if not results:
        print("Sonuç bulunamadı.")
        return
    for rank, result in enumerate(results, start=1):
        contributions = retriever.explain(args.query, result.doc_id)
        details = ", ".join(
            f"{term} {score:.2f}"
            for term, score in sorted(contributions.items(), key=lambda item: -item[1])
        )
        print(f"{rank}. [{result.score:.2f}] {documents[result.doc_id].title}")
        print(f"   doküman {result.doc_id} | {details}")


def run_evaluate(args: argparse.Namespace) -> None:
    dataset = SciFactLoader().load(args.split)
    retriever = BM25Retriever.from_documents(dataset.documents)
    result = Evaluator(dataset).evaluate(retriever)
    _print_table([result])

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{result.retriever_name.lower()}_{args.split}.json"
    path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    print(f"\nSorgu bazındaki skorlar: {path.relative_to(RESULTS_DIR.parent).as_posix()}")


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

    download = commands.add_parser("download", help="SciFact veri setini indirir")
    download.set_defaults(handler=run_download)

    search = commands.add_parser("search", help="koleksiyonda arama yapar")
    search.add_argument("query", help="İngilizce arama sorgusu")
    search.add_argument("--top-k", type=_positive_int, default=5, help="sonuç sayısı")
    search.set_defaults(handler=run_search)

    evaluate = commands.add_parser("evaluate", help="başarımı hazır etiketlerle ölçer")
    evaluate.add_argument("--split", choices=SPLITS, default="test", help="sorgu bölümü")
    evaluate.set_defaults(handler=run_evaluate)
    return parser


def main() -> int:
    # Windows konsolu varsayılan olarak UTF-8 değildir; Türkçe ve Yunan
    # harflerini yazarken hata vermesin.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    args = build_parser().parse_args()
    try:
        args.handler(args)
    except DatasetError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
