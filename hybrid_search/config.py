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
