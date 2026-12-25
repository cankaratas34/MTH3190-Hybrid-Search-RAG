"""Sıralama kalitesi metrikleri, sıfırdan.

Ortak girdiler:
    ranking    sistemin döndürdüğü doküman kimlikleri, en iyiden kötüye
    relevance  bu sorgu için doküman kimliği -> alakalılık derecesi (qrels)

Etiketi olmayan doküman alakasız (0) sayılır.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def recall_at_k(ranking: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    """Alakalı dokümanların kaçta kaçı ilk k sonuçta bulundu?"""
    relevant = _relevant_ids(relevance)
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranking[:k])) / len(relevant)


def average_precision(ranking: Sequence[str], relevance: Mapping[str, int]) -> float:
    """Her alakalı dokümanın bulunduğu sıradaki precision'ların ortalaması.

    Toplam, bulunanların değil bütün alakalı dokümanların sayısına bölünür;
    hiç bulunamayan doküman da böylece skoru düşürür. Bu değerin sorgular
    üzerindeki ortalaması MAP'tir.
    """
    relevant = _relevant_ids(relevance)
    if not relevant:
        return 0.0

    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant)


def dcg_at_k(gains: Sequence[int], k: int) -> float:
    """İndirimli kümülatif kazanç: alt sıradaki kazanç log2(sıra + 1)'e bölünür."""
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains[:k], start=1))


def ndcg_at_k(ranking: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    """DCG'nin, mümkün olan en iyi sıralamanın DCG'sine oranı (0 ile 1 arası)."""
    ideal = dcg_at_k(sorted(relevance.values(), reverse=True), k)
    if ideal == 0:
        return 0.0
    return dcg_at_k([relevance.get(doc_id, 0) for doc_id in ranking], k) / ideal


def _relevant_ids(relevance: Mapping[str, int]) -> set[str]:
    return {doc_id for doc_id, grade in relevance.items() if grade > 0}
