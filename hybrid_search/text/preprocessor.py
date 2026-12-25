"""Metin ön işleme hattı.

Ham metin -> normalizasyon -> parçalama (tokenization) -> stop-word temizliği
-> gövdeleme. Dokümanlar ve sorgular aynı hattan geçmek zorundadır; aksi halde
"studies" yazan sorgu "study" geçen dokümanla eşleşemez.
"""

from __future__ import annotations

import re
import unicodedata

from hybrid_search.text.porter import PorterStemmer

# Lucene'in varsayılan İngilizce stop-word listesi. Bilerek kısa: uzun listeler
# bilimsel metinde anlam taşıyan kelimeleri de atabiliyor.
STOP_WORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "′": "'"})
_POSSESSIVE = re.compile(r"'s\b")
# Harf ve rakam dizileri. Yunan harfleri (β, γ) dahildir, alt çizgi hariçtir.
_TOKEN = re.compile(r"[^\W_]+")


class TextPreprocessor:
    """Metni arama terimlerine çevirir."""

    def __init__(
        self,
        stop_words: frozenset[str] = STOP_WORDS,
        use_stemming: bool = True,
    ) -> None:
        self._stop_words = stop_words
        self._stemmer = PorterStemmer() if use_stemming else None
        # Aynı kelime binlerce kez geçtiği için gövdeler bir kez hesaplanır.
        self._stem_cache: dict[str, str] = {}

    def process(self, text: str) -> list[str]:
        """Metindeki terimleri geçiş sırasıyla (tekrarlar dahil) döner."""
        return [
            self._stem(token)
            for token in self.tokenize(text)
            if token not in self._stop_words
        ]

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Metni küçük harfe çevirir ve kelimelere böler."""
        # NFKC, görünüşü aynı kodu farklı karakterleri birleştirir (µ -> μ).
        text = unicodedata.normalize("NFKC", text).lower().translate(_APOSTROPHES)
        return _TOKEN.findall(_POSSESSIVE.sub("", text))

    def _stem(self, token: str) -> str:
        if self._stemmer is None:
            return token
        if token not in self._stem_cache:
            self._stem_cache[token] = self._stemmer.stem(token)
        return self._stem_cache[token]
