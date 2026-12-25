"""Bütün arama yöntemlerinin uyduğu ortak arayüz.

BM25, dense ve hibrit arama aynı `search` metodunu sağlar. Böylece
değerlendirme kodu ve arayüz hangi yöntemin çalıştığını bilmek zorunda kalmaz.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Sıralı sonuç listesindeki tek bir doküman."""

    doc_id: str
    score: float


class Retriever(ABC):
    """Sorgu alıp alakalıdan alakasıza sıralı doküman listesi dönen yöntem."""

    name: str

    @abstractmethod
    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Sorguya en uygun en fazla `top_k` dokümanı döner."""
