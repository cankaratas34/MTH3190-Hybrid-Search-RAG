"""Ters indeks ve BM25 testleri."""

import math

import pytest

from hybrid_search.dataset import Document
from hybrid_search.retrieval.bm25 import BM25Retriever
from hybrid_search.retrieval.inverted_index import InvertedIndex, Posting

DOCUMENTS = [
    Document("kisa", "", "virus"),
    Document("tekrar", "", "virus virus virus vaccine"),
    Document("uzun", "", "virus protein cell gene tissue blood brain"),
    Document("diger", "", "heart disease"),
]


@pytest.fixture
def retriever():
    return BM25Retriever.from_documents(DOCUMENTS)


def test_index_statistics():
    index = InvertedIndex.build([("d1", ["a", "b", "a"]), ("d2", ["b"])])

    assert index.postings("a") == [Posting(0, 2)]
    assert index.postings("yok") == []
    assert index.document_frequency("b") == 2
    assert index.average_doc_length == 2.0


def test_index_rejects_duplicate_document():
    with pytest.raises(ValueError):
        InvertedIndex.build([("d1", ["a"]), ("d1", ["b"])])


def test_score_matches_hand_calculation(retriever):
    # N=4, df(vaccin)=1, tf=1, dl=4, avgdl=(1+4+7+2)/4=3.5, k1=1.2, b=0.75
    idf = math.log(1 + (4 - 1 + 0.5) / (1 + 0.5))
    norm = 1.2 * (1 - 0.75 + 0.75 * 4 / 3.5)
    expected = idf * 1 * 2.2 / (1 + norm)

    [result] = retriever.search("vaccine")

    assert result.doc_id == "tekrar"
    assert result.score == pytest.approx(expected)


def test_b_controls_length_penalty(retriever):
    def scores(b):
        results = retriever.with_parameters(k1=1.2, b=b).search("virus")
        return {result.doc_id: result.score for result in results}

    assert scores(0)["kisa"] == pytest.approx(scores(0)["uzun"])
    assert scores(1)["kisa"] > scores(1)["uzun"]


def test_k1_zero_ignores_term_frequency(retriever):
    results = retriever.with_parameters(k1=0, b=0.75).search("virus")
    assert len({round(result.score, 12) for result in results}) == 1


def test_idf_is_positive_even_for_common_terms(retriever):
    # "virus" 4 dokümanın 3'ünde geçiyor; klasik formül burada negatif olurdu.
    assert 0 < retriever.idf("viru") < retriever.idf("vaccin")


def test_explain_adds_up_to_score(retriever):
    query = "virus vaccine virus"
    best = retriever.search(query)[0]
    assert sum(retriever.explain(query, best.doc_id).values()) == pytest.approx(best.score)


@pytest.mark.parametrize("query", ["", "the of and", "zzzz"])
def test_queries_without_known_terms_return_nothing(retriever, query):
    assert retriever.search(query) == []


def test_top_k_limits_results(retriever):
    assert len(retriever.search("virus", top_k=2)) == 2


@pytest.mark.parametrize(("k1", "b"), [(-1, 0.5), (1.2, -0.1), (1.2, 1.1)])
def test_invalid_parameters_are_rejected(retriever, k1, b):
    with pytest.raises(ValueError):
        retriever.with_parameters(k1=k1, b=b)
