"""Veri yükleyici testleri. İnternet gerektirmez; indirme taklit edilir."""

import hashlib

import pytest

from hybrid_search import dataset
from hybrid_search.dataset import SciFactLoader
from hybrid_search.errors import DatasetError

FILES = {
    "corpus.jsonl": b'{"_id": "d1", "title": "Baslik", "text": "Metin"}\n',
    "queries.jsonl": b'{"_id": "q1", "text": "test"}\n{"_id": "q2", "text": "train"}\n',
    "qrels/train.tsv": b"query-id\tcorpus-id\tscore\nq2\td1\t1\n",
    "qrels/test.tsv": b"query-id\tcorpus-id\tscore\nq1\td1\t1\n",
}


@pytest.fixture
def loader(tmp_path, monkeypatch):
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in FILES.items()}
    monkeypatch.setattr(dataset, "_CHECKSUMS", checksums)
    return SciFactLoader(tmp_path)


def _offline():
    raise OSError("sunucu kapalı")


def test_falls_back_to_second_source_and_loads_split(loader, monkeypatch):
    monkeypatch.setattr(loader, "_fetch_hugging_face", _offline)
    monkeypatch.setattr(loader, "_fetch_beir", lambda: FILES)

    data = loader.load("test")

    assert data.queries == {"q1": "test"}
    assert data.qrels == {"q1": {"d1": 1}}
    assert data.documents[0].content == "Baslik Metin"


def test_corrupted_download_is_not_accepted(loader, monkeypatch):
    monkeypatch.setattr(loader, "_fetch_hugging_face", lambda: {**FILES, "corpus.jsonl": b"x"})
    monkeypatch.setattr(loader, "_fetch_beir", _offline)

    with pytest.raises(DatasetError):
        loader.download()
    assert not loader.is_ready()


def test_unknown_split_is_rejected(loader):
    with pytest.raises(ValueError):
        loader.load("dev")
