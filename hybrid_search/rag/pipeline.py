"""RAG: önce ilgili dokümanları bul, sonra cevabı yalnızca onlara dayandır."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from hybrid_search.rag.attribution import AnswerSentence, SourceAttributor
from hybrid_search.rag.context import ContextBuilder, Source
from hybrid_search.rag.generator import TextGenerator

INSTRUCTIONS = (
    "Answer the question in one short paragraph of 2 to 3 sentences, using only "
    "facts stated in the abstracts. Begin with the direct answer. Ignore abstracts "
    "that are not about the question. If the abstracts do not contain the answer, "
    "reply only: The retrieved documents do not answer this question."
)

# Model aynı şeyi farklı kelimelerle söyleyebiliyor ("The provided abstracts do
# not contain information regarding...").
_NO_ANSWER = re.compile(
    r"\b(abstracts?|documents?)\b[^.]*\b(do|does|did) not\b[^.]*"
    r"\b(answer|contain|provide|address|mention|include|state|discuss)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Answer:
    """Bir soruya verilen cevap ve dayandığı kaynaklar."""

    question: str
    sentences: tuple[AnswerSentence, ...]
    sources: tuple[Source, ...]

    @property
    def is_answered(self) -> bool:
        """Dokümanlarda cevap bulunamadıysa False."""
        return bool(self.sentences)

    @property
    def cited_numbers(self) -> set[int]:
        return {number for s in self.sentences for number in s.citations}


class RagPipeline:
    """Arama, cevap üretimi ve kaynak eşleştirmeyi sırayla çalıştırır.

    `answer` hepsini tek adımda yapar. Arayüz ise cevabı yazıldıkça gösterebilmek
    için adımları ayrı ayrı çağırır: `retrieve`, `stream`, `finish`.
    """

    def __init__(
        self,
        context: ContextBuilder,
        generator: TextGenerator,
        attributor: SourceAttributor,
    ) -> None:
        self._context = context
        self._generator = generator
        self._attributor = attributor

    def answer(self, question: str) -> Answer:
        sources = self.retrieve(question)
        return self.finish(question, "".join(self.stream(question, sources)), sources)

    def is_on_topic(self, question: str) -> bool:
        return self._context.is_on_topic(question)

    def retrieve(self, question: str) -> list[Source]:
        """Soruyla ilgili kaynaklar; soru konu dışındaysa boş liste."""
        return self._context.build(question)

    def stream(self, question: str, sources: Sequence[Source]) -> Iterator[str]:
        """Cevabı parça parça üretir. Kaynak yoksa modele hiç sorulmaz."""
        if sources:
            yield from self._generator.stream(INSTRUCTIONS, _prompt(question, sources))

    def finish(self, question: str, text: str, sources: Sequence[Source]) -> Answer:
        """Üretilen metni cümlelere ayırıp kaynaklara bağlar."""
        if _NO_ANSWER.search(text):
            return Answer(question, (), tuple(sources))
        sentences = self._attributor.attribute(text, sources)
        return Answer(question, tuple(sentences), tuple(sources))


def _prompt(question: str, sources: Sequence[Source]) -> str:
    abstracts = "\n\n".join(
        f"{source.document.title}\n{' '.join(source.passages)}" for source in sources
    )
    return f"Abstracts:\n\n{abstracts}\n\nQuestion: {question}"
