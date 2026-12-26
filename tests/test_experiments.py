"""Deney altyapısı testleri: istatistik, ağırlıklı birleştirme, sorgu grupları."""

import numpy as np
import pytest
from scipy import stats

from experiments.query_groups import SynonymRewriter, group_by_overlap, lexical_overlap
from hybrid_search.dataset import Dataset, Document
from hybrid_search.evaluation.significance import (
    bootstrap_interval,
    holm_correction,
    paired_randomization_test,
)
from hybrid_search.retrieval.base import SearchResult
from hybrid_search.retrieval.fusion import WeightedScoreFusion
from hybrid_search.text.preprocessor import TextPreprocessor


def test_randomization_test_agrees_with_scipy():
    rng = np.random.default_rng(1)
    first = rng.uniform(size=80)
    second = first - rng.normal(0.04, 0.2, size=80)

    reference = stats.permutation_test(
        (first, second), lambda x, y, axis: np.mean(x - y, axis=axis),
        permutation_type="samples", vectorized=True, n_resamples=20_000, rng=2,
    )
    assert paired_randomization_test(first, second) == pytest.approx(
        reference.pvalue, abs=0.015
    )


def test_randomization_test_extremes():
    same = [0.2, 0.5, 0.9]
    assert paired_randomization_test(same, same) == 1.0
    assert paired_randomization_test([1.0] * 30, [0.0] * 30) < 0.001
    with pytest.raises(ValueError):
        paired_randomization_test([1.0], [1.0, 2.0])


def test_bootstrap_interval_agrees_with_scipy():
    values = np.random.default_rng(3).beta(2, 1, size=200)
    reference = stats.bootstrap((values,), np.mean, method="percentile", rng=4)
    assert bootstrap_interval(values) == pytest.approx(
        tuple(reference.confidence_interval), abs=0.005
    )


def test_holm_correction_matches_hand_calculation():
    # Sıralı: 0.01*3, 0.03*2, 0.04*1; sonuncusu öncekinden küçük olamaz.
    assert holm_correction([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])


def test_weighted_fusion_matches_hand_calculation():
    first = [SearchResult("a", 30.0), SearchResult("b", 20.0), SearchResult("c", 10.0)]
    second = [SearchResult("b", 0.9), SearchResult("a", 0.5)]

    fused = {r.doc_id: r.score for r in WeightedScoreFusion((0.4, 0.6)).fuse([first, second])}

    assert fused == pytest.approx({"a": 0.4, "b": 0.4 * 0.5 + 0.6, "c": 0.0})


@pytest.mark.parametrize("weights", [(), (0, 0), (-1, 2)])
def test_weighted_fusion_rejects_invalid_weights(weights):
    with pytest.raises(ValueError):
        WeightedScoreFusion(weights)


def test_synonym_rewriter_prefers_long_phrases_and_skips_compounds():
    rewriter = SynonymRewriter(
        {"cancer": "malignancy", "breast cancer": "mammary carcinoma", "binding": "attachment"}
    )
    assert rewriter.rewrite("Breast cancer and cancer") == "mammary carcinoma and malignancy"
    assert rewriter.rewrite("DNA-binding cancers") == "DNA-binding cancers"


def test_project_dictionary_really_changes_the_terms():
    """Eş anlamlı, gövdelemeden sonra da özgün kelimeden farklı olmalı."""
    process = TextPreprocessor().process
    for term, synonym in SynonymRewriter()._synonyms.items():
        assert not set(process(term)) & set(process(synonym)), term


def test_queries_are_grouped_by_overlap_with_best_relevant_document():
    dataset = Dataset(
        documents=[Document("d1", "", "heart attack risk"), Document("d2", "", "cardiac")],
        queries={"tam": "heart attack", "yarim": "heart surgery", "sifir": "kidney"},
        qrels={"tam": {"d1": 1, "d2": 1}, "yarim": {"d1": 1}, "sifir": {"d2": 1}},
    )
    overlap = lexical_overlap(dataset, TextPreprocessor())

    assert overlap == {"tam": 1.0, "yarim": 0.5, "sifir": 0.0}
    assert list(group_by_overlap(overlap).values()) == [["yarim", "sifir"], [], ["tam"]]
