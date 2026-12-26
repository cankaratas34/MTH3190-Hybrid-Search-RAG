"""Sorguların "eş anlamlı" ve "kelime eşleşmeyen" gruplara ayrılması.

Gruplar elle seçilmez; ikisi de kurala bağlıdır ve her çalıştırmada aynı çıkar.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

from hybrid_search.dataset import Dataset
from hybrid_search.text.preprocessor import TextPreprocessor

SYNONYMS_PATH = Path(__file__).with_name("synonyms.json")

# (grup adı, en düşük örtüşme, en yüksek örtüşme)
OVERLAP_GROUPS = (
    ("Düşük (en çok %50)", 0.0, 0.5),
    ("Orta (%50-80)", 0.5, 0.8),
    ("Yüksek (%80 üstü)", 0.8, 1.0),
)


def lexical_overlap(dataset: Dataset, preprocessor: TextPreprocessor) -> dict[str, float]:
    """Sorgu terimlerinin kaçta kaçı doğru dokümanda aynen geçiyor?

    Birden fazla doğru doküman varsa en çok örtüşeni alınır. Değer düşükse
    BM25'in tutunacağı ortak kelime azdır.
    """
    terms = {doc.doc_id: set(preprocessor.process(doc.content)) for doc in dataset.documents}
    overlap = {}
    for query_id, text in dataset.queries.items():
        query_terms = set(preprocessor.process(text))
        overlap[query_id] = max(
            len(query_terms & terms[doc_id]) / len(query_terms)
            for doc_id, grade in dataset.qrels[query_id].items()
            if grade > 0
        )
    return overlap


def group_by_overlap(overlap: Mapping[str, float]) -> dict[str, list[str]]:
    """Sorgu kimliklerini örtüşme gruplarına dağıtır (üst sınır dahildir)."""
    return {
        name: [
            query_id for query_id, value in overlap.items()
            if value <= high and (value > low or low == 0.0)
        ]
        for name, low, high in OVERLAP_GROUPS
    }


class SynonymRewriter:
    """Sorgudaki kelimeleri sözlükteki eş anlamlılarıyla değiştirir.

    Sorgunun anlamı, dolayısıyla doğru dokümanları aynı kalır; değişen yalnızca
    kelimelerdir. Tireli bileşiklerin (ör. DNA-binding) içine dokunulmaz.
    """

    def __init__(self, synonyms: Mapping[str, str] | None = None) -> None:
        if synonyms is None:
            synonyms = json.loads(SYNONYMS_PATH.read_text(encoding="utf-8"))
        self._synonyms = {term.lower(): synonym for term, synonym in synonyms.items()}
        # Uzun ifadeler önce denenir: "breast cancer", "cancer"dan önce gelir.
        alternatives = "|".join(
            re.escape(term) for term in sorted(self._synonyms, key=len, reverse=True)
        )
        self._pattern = re.compile(rf"(?<![\w-])({alternatives})(?![\w-])", re.IGNORECASE)

    def rewrite(self, query: str) -> str:
        return self._pattern.sub(lambda m: self._synonyms[m.group(1).lower()], query)
