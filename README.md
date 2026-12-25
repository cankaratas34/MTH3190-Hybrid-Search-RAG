# Hibrit Anlamsal Arama Motoru ve RAG Tabanlı Soru-Cevap Sistemi

MTH3190 Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği, Güz 2026 dönem projesi
(Proje 4.1 – Hibrit Arama Mimarisi ve RAG Entegrasyonu)

Bilimsel makale özetlerinde kelime tabanlı (BM25) ve anlam tabanlı (dense) aramayı
birleştiren bir bilgi erişim sistemi.

| Modül | Durum |
|---|---|
| Ön işleme, ters indeks, BM25 (sıfırdan) | tamam |
| Değerlendirme: NDCG@10, MAP, Recall@k (sıfırdan) | tamam |
| Dense arama (Sentence-Transformers + FAISS) | yapılacak |
| Reciprocal Rank Fusion ve cross-encoder | yapılacak |
| RAG ve web arayüzü | yapılacak |

## Gereksinimler

- Python 3.11 veya üzeri
- Git
- İlk çalıştırmada internet bağlantısı (veri seti indirilir, yaklaşık 3 MB)

## Kurulum

```
git clone https://github.com/cankaratas34/MTH3190-Hybrid-Search-RAG.git
cd MTH3190-Hybrid-Search-RAG
```

Sanal ortam, Windows (PowerShell):

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\activate
```

Sanal ortam, Linux / macOS:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PowerShell `activate` komutunda "running scripts is disabled" hatası verirse
etkinleştirmeyi atlayıp komutlarda `python` yerine `.venv\Scripts\python` yazın.

## Çalıştırma

Veri setini indirme (atlanırsa ilk aramada kendiliğinden iner):

```
python main.py download
```

Arama:

```
python main.py search "vitamin D deficiency and immune response"
```

Her sonucun altında, skorun hangi terimden ne kadar geldiği yazar.

Başarım ölçümü:

```
python main.py evaluate
```

Testler:

```
python -m pytest
```

## Veri seti

SciFact (BEIR sürümü): 5.183 makale özeti ve etiketleri hazır 300 test sorgusu.
Hugging Face'ten indirilir; yanıt gelmezse program BEIR'in kendi sunucusunu dener.
İnen dosyalar SHA-256 ile doğrulanır.

## Sonuçlar

300 test sorgusu, k1 = 1.2, b = 0.75:

| Yöntem | NDCG@10 | MAP | Recall@10 | Recall@100 |
|---|---|---|---|---|
| BM25 | 0.6827 | 0.6404 | 0.8168 | 0.9276 |

MAP, sorgu başına ilk 100 sonuç üzerinden hesaplanır.

## Proje yapısı

```
main.py                          komut satırı
hybrid_search/
  config.py                      ortak ayarlar
  dataset.py                     veri setini indirme ve okuma
  text/porter.py                 Porter gövdeleme
  text/preprocessor.py           ön işleme hattı
  retrieval/base.py              arama yöntemlerinin ortak arayüzü
  retrieval/inverted_index.py    ters indeks
  retrieval/bm25.py              BM25
  evaluation/metrics.py          NDCG, MAP, Recall
  evaluation/evaluator.py        yöntemleri sorgular üzerinde puanlama
tests/                           testler
results/                         değerlendirme çıktıları
```
