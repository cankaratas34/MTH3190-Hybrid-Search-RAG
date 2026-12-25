"""Ön işleme hattı testleri."""

import pytest

from hybrid_search.text.porter import PorterStemmer
from hybrid_search.text.preprocessor import TextPreprocessor


# Beklenen değerler Porter'ın yayımladığı resmi kelime listesindendir
# (tartarus.org/martin/PorterStemmer: voc.txt ve output.txt).
@pytest.mark.parametrize(
    ("word", "stem"),
    [
        ("cats", "cat"), ("blesses", "bless"), ("allies", "alli"),
        ("agreed", "agre"), ("breed", "breed"), ("sing", "sing"),
        ("admitting", "admit"), ("bating", "bate"), ("happy", "happi"),
        ("rational", "ration"), ("abilities", "abil"), ("apology", "apolog"),
        ("forgiveness", "forgiv"), ("achievement", "achiev"),
        ("adoption", "adopt"), ("controlling", "control"), ("rate", "rate"),
    ],
)
def test_porter_matches_reference(word, stem):
    assert PorterStemmer().stem(word) == stem


@pytest.mark.parametrize("term", ["p53", "il2", "β", "as"])
def test_porter_leaves_short_and_technical_terms(term):
    assert PorterStemmer().stem(term) == term


def test_pipeline_normalizes_cleans_and_stems():
    text = "The patient’s IL-2 levels are increasing with TNF-α."
    assert TextPreprocessor().process(text) == [
        "patient", "il", "2", "level", "increas", "tnf", "α",
    ]


def test_micro_sign_and_greek_mu_are_the_same_term():
    preprocessor = TextPreprocessor()
    assert preprocessor.process("5 \u00b5g") == preprocessor.process("5 \u03bcg")


def test_stemming_can_be_disabled():
    assert TextPreprocessor(use_stemming=False).process("Running cells") == [
        "running", "cells",
    ]
