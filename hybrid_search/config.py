"""Projenin ortak ayarları.

Bütün yollar bu dosyanın konumuna göre hesaplanır. Böylece proje hangi
bilgisayara, hangi klasöre klonlanırsa klonlansın aynı şekilde çalışır.
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

# BM25 için literatürde yaygın kullanılan başlangıç değerleri.
BM25_K1 = 1.2
BM25_B = 0.75

# Her sorgu için değerlendirmeye alınan sonuç sayısı.
RETRIEVAL_DEPTH = 100

# Metni 384 boyutlu vektöre çeviren model (bi-encoder). Sürüm sabitlenir ki
# sonuçlar her bilgisayarda aynı çıksın.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
# Modelin geliştiricileri kısa sorguların başına bu cümlenin eklenmesini önerir;
# dokümanlara eklenmez.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# RRF sabiti: Cormack, Clarke ve Büttcher (SIGIR 2009) 60 değerini önerir.
RRF_K = 60

# İlk aşamadan gelen adayları yeniden sıralayan cross-encoder.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
RERANK_CANDIDATES = 20
