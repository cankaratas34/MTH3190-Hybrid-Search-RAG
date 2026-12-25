"""Dense arama, RRF, hibrit ve yeniden sıralama testleri.

Gerçek modeller indirilmez; yerlerine davranışı belli olan sahteleri konur.
"""

import numpy as np
import pytest

from hybrid_search.dataset import Document
from hybrid_search.engine import SearchEngine
from hybrid_search.retrieval.base import Retriever, SearchResult
from hybrid_search.retrieval.dense import DenseRetriever
from hybrid_search.retrieval.embedding_store import EmbeddingStore
from hybrid_search.retrieval.encoder import TextEncoder
from hybrid_search.retrieval.fusion import ReciprocalRankFusion
from hybrid_search.retrieval.hybrid import HybridRetriever
from hybrid_search.retrieval.reranker import PairScorer, RerankingRetriever

DOCUMENTS = [
    Document("d1", "", "car engine"),
    Document("d2", "", "automobile motor"),
    Document("d3", "", "banana bread"),
]


class ConceptEncoder(TextEncoder):
    """Eş anlamlıları aynı eksene yerleştiren iki boyutlu sahte model."""

    identifier = "sahte"
    AXES = {"car": 0, "automobile": 0, "engine": 0, "motor": 0, "banana": 1, "bread": 1}

    def __init__(self):
        self.document_calls = 0

    def encode_documents(self, texts):
        self.document_calls += 1
        return np.array([self.encode_query(text) for text in texts])

    def encode_query(self, text):
        vector = np.zeros(2, dtype=np.float32)
        for word in text.lower().split():
            if word in self.AXES:
                vector[self.AXES[word]] += 1
        return vector


class ListRetriever(Retriever):
    """Önceden verilen listeyi dönen sahte yöntem."""

    def __init__(self, name, doc_ids):
        self.name = name
        self._doc_ids = doc_ids

    def search(self, query, top_k=10):
        return _results(self._doc_ids)[:top_k]


class LengthScorer(PairScorer):
    """Uzun metne yüksek puan veren sahte cross-encoder."""

    def score(self, query, texts):
        return [float(len(text)) for text in texts]


def _results(doc_ids):
    return [SearchResult(doc_id, -float(i)) for i, doc_id in enumerate(doc_ids)]


def _ids(results):
    return [result.doc_id for result in results]


def test_dense_finds_synonyms_without_shared_words():
    encoder = ConceptEncoder()
    embeddings = encoder.encode_documents([doc.content for doc in DOCUMENTS])
    retriever = DenseRetriever(encoder, ["d1", "d2", "d3"], embeddings)

    results = retriever.search("car", top_k=2)

    assert set(_ids(results)) == {"d1", "d2"}
    assert results[0].score == pytest.approx(1.0)


def test_dense_score_is_cosine_not_raw_dot_product():
    encoder = ConceptEncoder()
    embeddings = np.array([[3.0, 4.0], [100.0, 0.0]])
    results = DenseRetriever(encoder, ["a", "b"], embeddings).search("banana")

    # cos([0,1], [3,4]) = 4/5; vektörün uzun olması avantaj sağlamamalı.
    assert _ids(results) == ["a", "b"]
    assert results[0].score == pytest.approx(0.8)


def test_dense_handles_blank_query_and_mismatched_input():
    encoder = ConceptEncoder()
    assert DenseRetriever(encoder, ["a"], np.ones((1, 2))).search("  ") == []
    with pytest.raises(ValueError):
        DenseRetriever(encoder, ["a", "b"], np.ones((1, 2)))


def test_rrf_matches_hand_calculation():
    fused = ReciprocalRankFusion(k=60).fuse([_results(["a", "b"]), _results(["b", "c"])])

    assert _ids(fused) == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)


def test_rrf_k_decides_between_agreement_and_single_winner():
    lists = [_results(["tek", "ortak"]), _results(["x", "y", "ortak"])]
    # k=60: iki listede de geçen doküman kazanır. k=0: 1/1 > 1/2 + 1/3.
    assert ReciprocalRankFusion(k=60).fuse(lists)[0].doc_id == "ortak"
    assert ReciprocalRankFusion(k=0).fuse(lists)[0].doc_id == "tek"


def test_hybrid_merges_and_exposes_sources():
    hybrid = HybridRetriever([ListRetriever("A", ["a", "b"]), ListRetriever("B", ["b", "c"])])

    assert _ids(hybrid.search("x", top_k=2)) == ["b", "a"]
    assert {name: _ids(r) for name, r in hybrid.search_sources("x").items()} == {
        "A": ["a", "b"],
        "B": ["b", "c"],
    }


def test_reranker_only_reorders_candidates():
    texts = {"a": "1", "b": "333", "c": "22", "d": "4444"}
    retriever = RerankingRetriever(
        ListRetriever("ilk", ["a", "b", "c", "d"]), LengthScorer(), texts, candidates=3
    )
    assert _ids(retriever.search("x", top_k=4)) == ["b", "c", "a", "d"]


def test_embeddings_are_cached_until_documents_change(tmp_path):
    store, encoder = EmbeddingStore(tmp_path), ConceptEncoder()

    first = store.load_or_compute(DOCUMENTS, encoder)
    second = store.load_or_compute(DOCUMENTS, encoder)
    assert encoder.document_calls == 1
    assert np.array_equal(first, second)

    store.load_or_compute(DOCUMENTS[:2], encoder)
    assert encoder.document_calls == 2


def test_corrupted_embedding_file_is_recomputed(tmp_path):
    (tmp_path / "documents.npz").write_bytes(b"bozuk")
    encoder = ConceptEncoder()
    assert len(EmbeddingStore(tmp_path).load_or_compute(DOCUMENTS, encoder)) == 3


def test_engine_hybrid_recovers_document_bm25_misses(tmp_path):
    engine = SearchEngine(
        DOCUMENTS, ConceptEncoder(), LengthScorer(), EmbeddingStore(tmp_path)
    )

    assert _ids(engine.retriever("bm25").search("car")) == ["d1"]
    assert _ids(engine.retriever("hybrid").search("car", top_k=2)) == ["d1", "d2"]
    assert engine.retriever("rerank").search("car", top_k=1)[0].doc_id == "d2"
    with pytest.raises(ValueError):
        engine.retriever("yok")
