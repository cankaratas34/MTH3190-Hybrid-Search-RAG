"""Ters indeks (inverted index).

Bir kitabın arkasındaki dizin gibidir: her terim için o terimin hangi
dokümanlarda, kaçar kez geçtiğini tutar. Arama sırasında bütün koleksiyon değil,
yalnızca sorgu terimlerinin listeleri okunur.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import NamedTuple


class Posting(NamedTuple):
    """Bir terimin bir dokümandaki kaydı."""

    doc_index: int
    term_frequency: int


class InvertedIndex:
    """Terim -> gönderim listesi (postings list) eşlemesi ve doküman uzunlukları."""

    def __init__(self) -> None:
        self._postings: dict[str, list[Posting]] = {}
        self._doc_ids: list[str] = []
        self._doc_lengths: list[int] = []
        self._doc_positions: dict[str, int] = {}
        self._total_length = 0

    @classmethod
    def build(cls, documents: Iterable[tuple[str, Sequence[str]]]) -> InvertedIndex:
        """(doküman kimliği, terimler) çiftlerinden indeks kurar."""
        index = cls()
        for doc_id, terms in documents:
            index.add(doc_id, terms)
        return index

    def add(self, doc_id: str, terms: Sequence[str]) -> None:
        """İndekse bir doküman ekler."""
        if doc_id in self._doc_positions:
            raise ValueError(f"Bu doküman zaten indekste: {doc_id}")

        doc_index = len(self._doc_ids)
        self._doc_positions[doc_id] = doc_index
        self._doc_ids.append(doc_id)
        self._doc_lengths.append(len(terms))
        self._total_length += len(terms)
        for term, frequency in Counter(terms).items():
            self._postings.setdefault(term, []).append(Posting(doc_index, frequency))

    def postings(self, term: str) -> list[Posting]:
        """Terimin geçtiği dokümanlar; terim hiç geçmiyorsa boş liste."""
        return self._postings.get(term, [])

    def document_frequency(self, term: str) -> int:
        """Terimin kaç farklı dokümanda geçtiği (df)."""
        return len(self.postings(term))

    def doc_id(self, doc_index: int) -> str:
        return self._doc_ids[doc_index]

    def doc_index(self, doc_id: str) -> int:
        """Doküman kimliğinin indeksteki sırası; yoksa KeyError."""
        return self._doc_positions[doc_id]

    @property
    def doc_lengths(self) -> Sequence[int]:
        """Dokümanların terim sayıları (dl)."""
        return self._doc_lengths

    @property
    def document_count(self) -> int:
        """Koleksiyondaki doküman sayısı (N)."""
        return len(self._doc_ids)

    @property
    def average_doc_length(self) -> float:
        """Ortalama doküman uzunluğu (avgdl)."""
        if not self._doc_ids:
            return 0.0
        return self._total_length / len(self._doc_ids)

    @property
    def vocabulary_size(self) -> int:
        """Farklı terim sayısı."""
        return len(self._postings)
