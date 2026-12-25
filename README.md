# Hibrit Anlamsal Arama Motoru ve RAG Tabanlı Soru-Cevap Sistemi

MTH3190 Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği, Güz 2026 dönem projesi
(Proje 4.1 – Hibrit Arama Mimarisi ve RAG Entegrasyonu)

Bilimsel makale özetlerinde kelime tabanlı (BM25) ve anlam tabanlı (dense) aramayı
birleştiren bir bilgi erişim sistemi.

| Modül | Durum |
|---|---|
| Ön işleme, ters indeks, BM25 (sıfırdan) | tamam |
| Değerlendirme: NDCG@10, MAP, Recall@k (sıfırdan) | tamam |
| Dense arama (Sentence-Transformers + FAISS) | tamam |
| Reciprocal Rank Fusion (sıfırdan) ve cross-encoder | tamam |
| RAG ve web arayüzü | yapılacak |

## Gereksinimler

- Python 3.11 veya üzeri
- Git
- Yaklaşık 2 GB boş disk alanı
- İlk kurulumda internet bağlantısı
- Ekran kartı gerekmez, her şey işlemcide çalışır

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
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

(Linux'ta `torch` satırı, gereksiz yere birkaç GB'lık ekran kartı sürümünün inmesini önler.)

PowerShell `activate` komutunda "running scripts is disabled" hatası verirse
etkinleştirmeyi atlayıp komutlarda `python` yerine `.venv\Scripts\python` yazın.

## Çalıştırma

**1. Hazırlık.** Veri setini ve modelleri indirir, 5.183 dokümanın vektörünü hesaplar.
Yalnızca bir kez yapılır; işlemciye göre 3-15 dakika sürer.

```
python main.py prepare
```

**2. Arama.** Koleksiyon İngilizce olduğu için sorgular da İngilizce yazılır.

```
python main.py search "vitamin D deficiency and immune response"
python main.py search "vitamin D deficiency and immune response" --method bm25
```

`--method` seçenekleri: `bm25`, `dense`, `hybrid` (varsayılan), `rerank`.
Hibrit sonuçların altında, dokümanın BM25 ve dense listelerinde kaçıncı sırada
olduğu yazar.

**3. Başarım ölçümü.** Dört yöntemi 300 test sorgusunda karşılaştırır. Cross-encoder
yavaş olduğu için birkaç dakika sürer.

```
python main.py evaluate
```

**4. Testler.**

```
python -m pytest
```

## Veri seti

SciFact (BEIR sürümü): 5.183 makale özeti ve etiketleri hazır 300 test sorgusu.
Hugging Face'ten indirilir; yanıt gelmezse program BEIR'in kendi sunucusunu dener.
İnen dosyalar SHA-256 ile doğrulanır.

## Sonuçlar

300 test sorgusu:

| Yöntem | NDCG@10 | MAP | Recall@10 | Recall@100 |
|---|---|---|---|---|
| BM25 | 0.6827 | 0.6404 | 0.8168 | 0.9276 |
| Dense | 0.7127 | 0.6736 | 0.8362 | 0.9417 |
| **Hibrit (RRF)** | **0.7286** | **0.6858** | **0.8612** | **0.9683** |
| Hibrit + CE | 0.7060 | 0.6605 | 0.8518 | 0.9683 |

- BM25: k1 = 1.2, b = 0.75. Dense: `BAAI/bge-small-en-v1.5`. RRF: k = 60.
- Hibrit + CE: hibrit aramanın ilk 20 sonucu `ms-marco-MiniLM-L6-v2` ile yeniden sıralanır.
- MAP, sorgu başına ilk 100 sonuç üzerinden hesaplanır.

## Proje yapısı

```
main.py                          komut satırı
hybrid_search/
  config.py                      ortak ayarlar
  errors.py                      hata sınıfları
  dataset.py                     veri setini indirme ve okuma
  engine.py                      yöntemleri kuran ve bir arada tutan sınıf
  model_loading.py               hazır modelleri yükleme
  text/porter.py                 Porter gövdeleme
  text/preprocessor.py           ön işleme hattı
  retrieval/base.py              arama yöntemlerinin ortak arayüzü
  retrieval/inverted_index.py    ters indeks
  retrieval/bm25.py              BM25
  retrieval/encoder.py           metni vektöre çeviren model
  retrieval/embedding_store.py   doküman vektörlerini saklama
  retrieval/dense.py             FAISS ile kosinüs araması
  retrieval/fusion.py            Reciprocal Rank Fusion
  retrieval/hybrid.py            BM25 ve dense'i paralel çalıştırma
  retrieval/reranker.py          cross-encoder ile yeniden sıralama
  evaluation/metrics.py          NDCG, MAP, Recall
  evaluation/evaluator.py        yöntemleri sorgular üzerinde puanlama
tests/                           testler
results/                         değerlendirme çıktıları
```
