"""RAG hattı testleri. Dil modeli indirilmez, sahtesi kullanılır."""

import numpy as np
import pytest

from hybrid_search.dataset import Document
from hybrid_search.engine import SearchEngine
from hybrid_search.rag.attribution import SourceAttributor
from hybrid_search.rag.context import Source
from hybrid_search.rag.generator import TextGenerator
from hybrid_search.retrieval.embedding_store import EmbeddingStore
from hybrid_search.retrieval.encoder import TextEncoder
from hybrid_search.text.sentences import split_sentences
from hybrid_search.ui.rank_links import render_rank_links

DOCUMENTS = [
    Document(
        "ilac", "Aspirin",
        "We studied adults. Aspirin lowers cancer risk. Weather was mild. "
        "Aspirin cancer benefit was large. Funding is listed.",
    ),
    Document("spor", "Exercise", "Exercise improves sleep."),
]
VOCABULARY = ["aspirin", "cancer", "exercise", "sleep"]


class WordEncoder(TextEncoder):
    """Metni, içinde geçen bilinen kelimelere göre vektöre çeviren sahte model."""

    identifier = "sahte"

    def encode_documents(self, texts):
        return np.array([self.encode_query(text) for text in texts])

    def encode_query(self, text):
        return np.array([float(word in text.lower()) for word in VOCABULARY])


class ScriptedGenerator(TextGenerator):
    """Önceden yazılmış cevabı parçalar halinde veren sahte dil modeli."""

    def __init__(self, answer):
        self.answer = answer
        self.prompts = []

    def stream(self, instructions, prompt):
        self.prompts.append(prompt)
        yield from (word + " " for word in self.answer.split())


@pytest.fixture
def ask(tmp_path):
    def run(question, generated):
        generator = ScriptedGenerator(generated)
        engine = SearchEngine(
            DOCUMENTS, WordEncoder(), store=EmbeddingStore(tmp_path), generator=generator
        )
        return engine.rag.answer(question), generator

    return run


def test_answer_cites_supporting_source_and_flags_unsupported_sentence(ask):
    answer, generator = ask(
        "Does aspirin prevent cancer?",
        "Yes, aspirin lowers cancer risk [7]. It also improves sleep.",
    )

    # Modelin uydurduğu [7] silinir, yerine doğrulanmış kaynak gelir.
    assert [(s.text, s.citations) for s in answer.sentences] == [
        ("Yes, aspirin lowers cancer risk.", (1,)),
        ("It also improves sleep.", ()),
    ]
    assert answer.cited_numbers == {1}
    assert "Question: Does aspirin prevent cancer?" in generator.prompts[0]


def test_context_keeps_only_relevant_sentences_in_original_order(ask):
    answer, _ = ask("aspirin cancer", "Aspirin lowers cancer risk.")
    passages = answer.sources[0].passages

    assert len(passages) == 3
    assert "Aspirin lowers cancer risk." in passages
    assert "Aspirin cancer benefit was large." in passages
    assert list(passages) == [s for s in split_sentences(DOCUMENTS[0].text) if s in passages]


def test_off_topic_question_never_reaches_the_model(ask):
    answer, generator = ask("Who won the world cup?", "Brazil.")

    assert generator.prompts == []
    assert answer.sources == ()
    assert not answer.is_answered


@pytest.mark.parametrize(
    "reply",
    [
        "The retrieved documents do not answer this question.",
        "No, the provided abstracts do not contain information regarding aspirin.",
    ],
)
def test_no_answer_reply_is_recognized_but_sources_are_kept(ask, reply):
    answer, _ = ask("aspirin", reply)
    assert not answer.is_answered
    assert answer.sources


def test_repeated_and_unfinished_sentences_are_dropped():
    source = Source(1, DOCUMENTS[0], ("Aspirin lowers cancer risk.",))
    result = SourceAttributor(WordEncoder()).attribute(
        "Aspirin lowers cancer risk. Aspirin lowers cancer risk. Aspirin and", [source]
    )
    assert [sentence.text for sentence in result] == ["Aspirin lowers cancer risk."]


def test_sentence_splitter_ignores_abbreviations():
    text = "Mice vs. 12 controls were used. Smith et al. Reported this."
    assert split_sentences(text) == [
        "Mice vs. 12 controls were used.",
        "Smith et al. Reported this.",
    ]


def test_rank_links_show_full_ranks_and_escape_titles():
    html = render_rank_links(
        ["a", "b", "c"], ["c"], ["c", "a"], get_title=lambda d: f"<b>{d}</b>", rows=2
    )
    # "c" BM25'in ekranda görünmeyen 3. sırasında olsa da doğru yazılır.
    assert "BM25: 3. sıra, Dense: 1. sıra" in html
    assert "BM25: 1. sıra, Dense: yok" in html
    assert "<b>" not in html
