# Hibrit Anlamsal Arama Motoru ve RAG Tabanlı Soru-Cevap Sistemi

MTH3190 Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği, Güz 2026 dönem projesi
(Proje 4.1 – Hibrit Arama Mimarisi ve RAG Entegrasyonu)

Bilimsel makale özetlerinde kelime tabanlı (BM25) ve anlam tabanlı (dense) aramayı
birleştiren bir bilgi erişim sistemi. Kelime aramasının eş anlamlılarda, anlam
aramasının gen adı gibi kesin terimlerde kaçırdığı sonuçları yakalamayı amaçlar.
Bulduğu özetlerden, açık kaynaklı bir dil modeliyle kaynak göstererek cevap yazar (RAG).

Hazırlayan: Can Karataş (bireysel proje)

![Yöntem karşılaştırma ekranı](docs/arayuz.png)

## Ön Koşullar

- **Python:** `3.11` veya üzeri
- **Git:** depoyu klonlamak için kurulu olmalıdır
- **Ek sistem bağımlılıkları:** yok (ekran kartı da gerekmez, her şey işlemcide çalışır)
- **Donanım:** en az 8 GB RAM, yaklaşık 5 GB boş disk alanı
- **İnternet:** yalnızca ilk kurulumda

## Kurulum

**1. Depoyu klonlayın ve proje dizinine girin:**

```
git clone https://github.com/cankaratas34/MTH3190-Hybrid-Search-RAG.git
cd MTH3190-Hybrid-Search-RAG
```

**2. Sanal ortamı oluşturun, paketleri yükleyin ve ortamı etkinleştirin:**

Windows (PowerShell):

```
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

(Linux'ta `torch` satırı, gereksiz yere birkaç GB'lık ekran kartı sürümünün inmesini önler.)

PowerShell son satırda "running scripts is disabled" hatası verirse etkinleştirmeyi
atlayıp aşağıdaki komutlarda `python` yerine `.venv\Scripts\python` yazın.

**3. Ortam değişkenleri:** gerekmez. Proje API anahtarı kullanmaz, bu yüzden
`.env.example` dosyası yoktur.

## Veri ve Model Hazırlığı

Veri seti ve modeller repoda bulunmaz, aşağıdaki komut hepsini kendisi indirir. Elle bir
dosya koymak gerekmez. Yalnızca bir kez çalıştırılır; yaklaşık 2 GB indirir, bilgisayara
ve internet hızına göre 10-25 dakika sürer.

```
python main.py prepare
```

Beklenen çıktı: son satırda `Her şey hazır.` yazar.

| Ne iner / üretilir | Nereye |
|---|---|
| SciFact veri seti (5183 makale özeti, etiketleri hazır 300 test sorgusu) | `data/scifact/` |
| Dokümanların vektörleri | `data/embeddings/` |
| Üç hazır model (bge-small, MiniLM cross-encoder, Qwen3.5-0.8B) | Hugging Face önbelleği (`~/.cache/huggingface`) |

Veri seti SciFact'in BEIR sürümüdür. Hugging Face'ten indirilir; yanıt gelmezse program
BEIR'in kendi sunucusunu dener. İnen dosyalar SHA-256 ile doğrulanır.

## Çalıştırma

**Web arayüzü (ana uygulama):**

```
python main.py app
```

Beklenen çıktı: arayüz tarayıcıda http://localhost:8501 adresinde açılır. Kapatmak için
terminalde `Ctrl+C`.

- **Soru sor:** soruyu cevaplar, her cümlenin yanında kaynağını gösterir.
- **Yöntemleri karşılaştır:** BM25, dense ve hibrit listeleri yan yana gösterir.
- **Başarım:** deney sonuçlarını ve grafikleri gösterir.

Koleksiyon İngilizce olduğu için sorular ve sorgular da İngilizce yazılır.

**Komut satırından soru sorma ve arama (isteğe bağlı):**

```
python main.py ask "Do sugar-sweetened drinks increase the risk of type 2 diabetes?"
python main.py search "vitamin D deficiency and immune response"
python main.py search "vitamin D deficiency and immune response" --method bm25
```

Beklenen çıktı: `ask` kaynak numaralı bir cevap ve bulunan 4 dokümanı, `search` ise
sıralı doküman listesini yazar. `--method` seçenekleri: `bm25`, `dense`, `hybrid`
(varsayılan), `rerank`. Hibrit sonuçların altında, dokümanın BM25 ve dense listelerinde
kaçıncı sırada olduğu yazar.

**Başarım ölçümü.** Dört yöntemi 300 test sorgusunda karşılaştırır. Cross-encoder yavaş
olduğu için birkaç dakika sürer.

```
python main.py evaluate
```

Beklenen çıktı: her yöntem için bir satırlık tablo; hibrit satırında NDCG@10 değeri
0.7286 olmalıdır.

**Testler:**

```
python -m pytest
```

Beklenen çıktı: `74 passed`.

## Proje Yapısı

```
README.md                        bu dosya
requirements.txt                 Python paketleri
main.py                          komut satırı
app.py                           web arayüzü
hybrid_search/
  config.py                      ortak ayarlar
  errors.py                      hata sınıfları
  dataset.py                     veri setini indirme ve okuma
  engine.py                      yöntemleri kuran ve bir arada tutan sınıf
  model_loading.py               hazır modelleri yükleme
  text/porter.py                 Porter gövdeleme
  text/preprocessor.py           ön işleme hattı
  text/sentences.py              cümlelere bölme
  retrieval/base.py              arama yöntemlerinin ortak arayüzü
  retrieval/inverted_index.py    ters indeks
  retrieval/bm25.py              BM25
  retrieval/encoder.py           metni vektöre çeviren model
  retrieval/embedding_store.py   doküman vektörlerini saklama
  retrieval/dense.py             FAISS ile kosinüs araması
  retrieval/fusion.py            RRF ve ağırlıklı skor birleştirme
  retrieval/hybrid.py            BM25 ve dense'i paralel çalıştırma
  retrieval/reranker.py          cross-encoder ile yeniden sıralama
  rag/context.py                 konu kontrolü ve bağlam seçimi
  rag/generator.py               cevabı yazan dil modeli
  rag/attribution.py             cevap cümlelerini kaynaklara bağlama
  rag/pipeline.py                RAG adımlarını sırayla çalıştırma
  ui/styles.py                   arayüzün renkleri ve stilleri
  ui/rank_links.py               yöntem karşılaştırma çizimi
  evaluation/metrics.py          NDCG, MAP, Recall
  evaluation/significance.py     anlamlılık testi ve güven aralığı
  evaluation/evaluator.py        yöntemleri sorgular üzerinde puanlama
experiments/
  studies.py                     deneyler
  query_groups.py                sorguları türlerine ayırma, eş anlamlı yazım
  rag_study.py                   RAG ölçümleri
  plots.py                       grafikler
  synonyms.json                  eş anlamlı deneyinin sözlüğü
  off_topic_questions.json       konu dışı deneyinin soruları
tests/                           testler
data/                            indirilen veri (repoda yok, prepare oluşturur)
results/                         değerlendirme çıktıları
docs/                            grafikler ve ekran görüntüsü
```

## Nasıl çalışıyor?

![Sistem mimarisi](docs/figures/mimari.png)

BM25, ters indeks, Porter gövdeleme, RRF ve bütün değerlendirme metrikleri sıfırdan
yazılmıştır.

## Cevap nasıl üretiliyor?

1. Soru koleksiyonun konusu dışındaysa (en yakın dokümanın kosinüs benzerliği 0.60'ın
   altındaysa) dil modeline hiç sorulmaz.
2. Hibrit aramanın ilk 4 dokümanından, soruyla en ilgili 3'er cümle seçilir.
3. `Qwen/Qwen3.5-0.8B` modeli cevabı yalnızca bu cümlelere dayanarak yazar.
4. Cevabın her cümlesi, vektör benzerliğiyle kaynak cümlelere bağlanır. Eşleşme
   bulunamayan cümle "kaynakla eşleşmedi" diye işaretlenir.

Model küçüktür ve hata yapabilir. Benzerlik eşleştirmesi konunun tuttuğunu gösterir,
cümlenin doğru olduğunu kanıtlamaz.

## Sonuçlar

300 test sorgusu. Parametreler yalnızca train sorgularıyla seçildi.

| Yöntem | NDCG@10 | MAP | Recall@10 | Recall@100 |
|---|---|---|---|---|
| BM25 | 0.6827 | 0.6404 | 0.8168 | 0.9276 |
| Dense | 0.7127 | 0.6736 | 0.8362 | 0.9417 |
| **Hibrit (RRF)** | 0.7286 | 0.6858 | **0.8612** | **0.9683** |
| Hibrit (ağırlıklı, dense 0.6) | **0.7347** | **0.6959** | 0.8596 | 0.9667 |
| Hibrit + CE (ilk 20 aday) | 0.7060 | 0.6605 | 0.8518 | 0.9683 |

![Sorgu türlerine göre başarım](docs/figures/sorgu_turleri.png)

- Hibrit arama BM25'ten anlamlı ölçüde iyi (p < 0.001). Dense'e göre 0.016 önde, ama bu
  fark istatistiksel olarak anlamlı değil (p = 0.34).
- Sorgu ile doğru doküman az kelime paylaşınca BM25 0.385'e düşüyor, dense 0.482'de,
  hibrit 0.479'da kalıyor. Kelimeler tuttuğunda ise en iyisi BM25 (0.969).
- Sorgular eş anlamlı kelimelerle yazılınca BM25 0.075, dense 0.017 kaybediyor.
- Cross-encoder bu koleksiyonda fayda sağlamadı: hibrit listede skor düştü, BM25
  listesinde az arttı; iki değişim de istatistiksel olarak anlamlı değil.

p değerleri eşleştirilmiş rastgeleleştirme testinden gelir ve Holm yöntemiyle
düzeltilmiştir. MAP, sorgu başına ilk 100 sonuç üzerinden hesaplanır. Bütün sayılar
`results/experiments.json` dosyasındadır; yeniden üretmek için (yaklaşık 1 saat):

```
python main.py experiments
```
