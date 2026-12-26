"""Cevaptaki cümlelerin kaynaklara bağlanması.

Küçük dil modelleri "[2]" gibi kaynak numaralarını sık sık yanlış yazar veya
unutur. Bu yüzden numaralar modele bırakılmaz: cevaptaki her cümle, modele
verilen kaynak cümlelerle vektör benzerliği üzerinden karşılaştırılır. Yeterince
benzeyen kaynak yoksa cümle kaynaksız işaretlenir ve kullanıcı uyarılır.

Sınırı: benzerlik konuyu ölçer, doğruluğu kanıtlamaz. "Artırır" ile "azaltır"
yazan iki cümle birbirine yakın çıkabilir.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from hybrid_search.config import CITATION_SIMILARITY
from hybrid_search.rag.context import Source
from hybrid_search.retrieval.encoder import TextEncoder, cosine_similarity
from hybrid_search.text.sentences import split_sentences

_MODEL_CITATION = re.compile(r"\s*\[\d+\]")


@dataclass(frozen=True, slots=True)
class AnswerSentence:
    """Cevabın bir cümlesi ve onu destekleyen kaynakların numaraları."""

    text: str
    citations: tuple[int, ...]


class SourceAttributor:
    """Her cevap cümlesi için destekleyen kaynakları bulur."""

    def __init__(
        self, encoder: TextEncoder, threshold: float = CITATION_SIMILARITY
    ) -> None:
        self._encoder = encoder
        self._threshold = threshold

    def attribute(self, answer: str, sources: Sequence[Source]) -> list[AnswerSentence]:
        sentences = _clean_sentences(answer)
        passages = [(s.number, passage) for s in sources for passage in s.passages]
        if not sentences or not passages:
            return [AnswerSentence(sentence, ()) for sentence in sentences]

        similarities = cosine_similarity(
            self._encoder.encode_documents(sentences),
            self._encoder.encode_documents([passage for _, passage in passages]),
        )
        return [
            AnswerSentence(
                sentence,
                tuple(sorted({
                    number
                    for (number, _), similarity in zip(passages, row, strict=True)
                    if similarity >= self._threshold
                })),
            )
            for sentence, row in zip(sentences, similarities, strict=True)
        ]


def _clean_sentences(answer: str) -> list[str]:
    """Modelin yazdığı numaraları, tekrarları ve yarım kalan sonu atar."""
    sentences = split_sentences(_MODEL_CITATION.sub("", answer))
    unique = list(dict.fromkeys(sentences))
    # Uzunluk sınırına takılan cevabın son cümlesi yarım kalır.
    if len(unique) > 1 and not unique[-1].endswith((".", "!", "?")):
        unique.pop()
    return unique
