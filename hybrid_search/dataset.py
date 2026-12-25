"""SciFact test koleksiyonunun indirilmesi ve okunması.

SciFact (BEIR sürümü) 5.183 bilimsel makale özeti, bilimsel iddialardan oluşan
sorgular ve hangi sorguya hangi özetin cevap verdiğini söyleyen hazır alakalılık
etiketlerinden (qrels) oluşur.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import logging
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from hybrid_search.config import DATA_DIR

logger = logging.getLogger(__name__)

SPLITS = ("train", "test")

# Sürüm numaraları sabittir; depodaki sonraki değişiklikler sonucu etkilemez.
_HF_CORPUS = (
    "https://huggingface.co/datasets/BeIR/scifact/resolve/"
    "984eed826375f18d27936c4a32bf0f8491e3f414"
)
_HF_QRELS = (
    "https://huggingface.co/datasets/BeIR/scifact-qrels/resolve/"
    "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"
)
# BEIR'in kendi sunucusu yedektir: Windows'ta bazı Python kurulumları bu
# sunucunun SSL sertifikasını doğrulayamıyor.
_BEIR_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
)

# Dosyaların SHA-256 özetleri: eksik veya bozuk indirme sessizce geçmesin diye.
_CHECKSUMS = {
    "corpus.jsonl": "dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6",
    "queries.jsonl": "8ff84a7c903f722981cd8d595c022660140c51867b27608a6d4910db86080313",
    "qrels/train.tsv": "a53f2114831916c096b6c37d9e54da68cef4efdcdbd5ed46533601af972acf1d",
    "qrels/test.tsv": "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c",
}


class DatasetError(RuntimeError):
    """Veri seti indirilemediğinde veya bozuk olduğunda fırlatılır."""


@dataclass(frozen=True, slots=True)
class Document:
    """Koleksiyondaki tek bir makale özeti."""

    doc_id: str
    title: str
    text: str

    @property
    def content(self) -> str:
        """Aranabilir metin: başlık ve özet birlikte."""
        return f"{self.title} {self.text}".strip()


@dataclass(frozen=True, slots=True)
class Dataset:
    """Bir test koleksiyonu: dokümanlar, sorgular ve alakalılık etiketleri."""

    documents: list[Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


class SciFactLoader:
    """SciFact'i gerekiyorsa indirir ve belleğe okur."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self._dir = Path(data_dir) / "scifact"

    def is_ready(self) -> bool:
        """Bütün dosyalar yerinde ve sağlamsa True döner."""
        return all(
            (self._dir / name).is_file()
            and _sha256((self._dir / name).read_bytes()) == checksum
            for name, checksum in _CHECKSUMS.items()
        )

    def download(self) -> None:
        """Veri setini indirir; ilk kaynak yanıt vermezse yedeğe geçer."""
        if self.is_ready():
            logger.info("Veri seti zaten hazır.")
            return

        errors = []
        for source_name, fetch in (
            ("Hugging Face", self._fetch_hugging_face),
            ("BEIR sunucusu", self._fetch_beir),
        ):
            try:
                logger.info("SciFact indiriliyor (%s, yaklaşık 3 MB)...", source_name)
                files = fetch()
                _verify(files)
            except (OSError, EOFError, zipfile.BadZipFile, KeyError, DatasetError) as exc:
                logger.warning("%s kullanılamadı: %s", source_name, exc)
                errors.append(f"{source_name}: {exc}")
                continue
            self._write(files)
            logger.info("Veri seti hazır.")
            return

        raise DatasetError(
            "SciFact indirilemedi. İnternet bağlantını kontrol edip tekrar dene.\n"
            + "\n".join(errors)
        )

    def load(self, split: str = "test") -> Dataset:
        """Dokümanları ve seçilen bölümün (train/test) sorgularını döner."""
        if split not in SPLITS:
            raise ValueError(f"Bilinmeyen bölüm: {split!r}. Seçenekler: {SPLITS}")
        if not self.is_ready():
            self.download()

        qrels = self._read_qrels(split)
        queries = {
            row["_id"]: row["text"]
            for row in _read_jsonl(self._dir / "queries.jsonl")
            if row["_id"] in qrels
        }
        return Dataset(documents=self.load_documents(), queries=queries, qrels=qrels)

    def load_documents(self) -> list[Document]:
        """Yalnızca dokümanları döner (arama arayüzü için yeterli)."""
        if not self.is_ready():
            self.download()
        return [
            Document(doc_id=row["_id"], title=row["title"], text=row["text"])
            for row in _read_jsonl(self._dir / "corpus.jsonl")
        ]

    def _read_qrels(self, split: str) -> dict[str, dict[str, int]]:
        qrels: dict[str, dict[str, int]] = {}
        path = self._dir / "qrels" / f"{split}.tsv"
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file, delimiter="\t"):
                qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
        return qrels

    def _write(self, files: dict[str, bytes]) -> None:
        for name, content in files.items():
            path = self._dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    @staticmethod
    def _fetch_hugging_face() -> dict[str, bytes]:
        return {
            "corpus.jsonl": gzip.decompress(_http_get(f"{_HF_CORPUS}/corpus.jsonl.gz")),
            "queries.jsonl": gzip.decompress(_http_get(f"{_HF_CORPUS}/queries.jsonl.gz")),
            "qrels/train.tsv": _http_get(f"{_HF_QRELS}/train.tsv"),
            "qrels/test.tsv": _http_get(f"{_HF_QRELS}/test.tsv"),
        }

    @staticmethod
    def _fetch_beir() -> dict[str, bytes]:
        with zipfile.ZipFile(BytesIO(_http_get(_BEIR_URL))) as archive:
            return {name: archive.read(f"scifact/{name}") for name in _CHECKSUMS}


def _http_get(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "hybrid-search-rag"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _verify(files: dict[str, bytes]) -> None:
    for name, checksum in _CHECKSUMS.items():
        if _sha256(files[name]) != checksum:
            raise DatasetError(f"{name} bozuk indi (SHA-256 uyuşmuyor).")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
