# Açık Alanlı Videolarda Semantik Arama ve VLM Tabanlı Soru-Cevap Sistemi

**Open-Domain Semantic Video Retrieval and VLM-Based Question Answering**

Sayısal Görüntü İşleme dersi final projesinin kodları. Sistem, doğal dille yazılmış bir cümleyle (Türkçe ya da İngilizce) 1.000 videoluk bir koleksiyonda arama yapar (SigLIP 2 + FAISS) ve bulunan videolar hakkındaki soruları bir görsel-dil modeliyle cevaplar (Qwen3-VL-4B).

📄 **Projenin ayrıntılı anlatımı, deney sonuçları ve hata analizi:** [`docs/Proje_Raporu_Video_Arama_VLM.pdf`](docs/Proje_Raporu_Video_Arama_VLM.pdf)

---

## Depo yapısı

```
.
├── README.md
├── requirements.txt
├── docs/
│   └── Proje_Raporu_Video_Arama_VLM.pdf   ← proje raporu
├── notebooks/
│   ├── 01_arama_CLIP_SigLIP2.ipynb        ← arama deneyleri (D1–D3)
│   ├── 02_soru_cevap_Qwen3VL.ipynb        ← soru-cevap ve D4 analizi
│   └── 03_demo_Gradio.ipynb               ← etkileşimli demo
├── results/
│   ├── retrieval_D1_D3.csv                ← 21 arama ayarının tüm metrikleri
│   ├── qa_D4_dogruluk_3puanlama.csv       ← soru-cevap doğruluğu, üç puanlama
│   └── d4_cevaplar_judge.csv              ← 1.200 VLM cevabı ve puanları
└── figures/                               ← notebook'ların ürettiği görseller
```

Notebook'lar, çalıştırıldıkları hâliyle **çıktılarıyla birlikte** eklenmiştir; sonuçları görmek için yeniden çalıştırmak gerekmez.

---

## Gereksinimler

- **Ortam:** Google Colab, **T4 GPU** (ücretsiz katman yeterli). Kod yerel bir CUDA GPU'da da çalışır, ancak Drive bağlama hücrelerinin değiştirilmesi gerekir.
- **Bellek:** Qwen3-VL-4B float16 ile ~8 GB GPU belleği kullanır. T4 bfloat16'yı donanımda desteklemediği için tüm modeller float16 ile çalıştırılır.
- **Kütüphaneler:** [`requirements.txt`](requirements.txt). Colab'da gerekenler her notebook'un ilk hücresinde kurulur:

```bash
pip install -U "transformers>=4.57" accelerate open_clip_torch faiss-cpu gradio
```

- **Depolama:** Google Drive'da ~3 GB boş alan (1.000 test videosu + embedding'ler).

---

## Çalıştırma

Notebook'lar **sırayla** çalıştırılmalıdır; 2. ve 3. notebook, 1. notebook'un Drive'a kaydettiği videoları ve embedding'leri kullanır.

1. Notebook'u Colab'da açın: *File → Upload notebook*.
2. *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*. İlk hücrelerde Google Drive bağlantısı için izin istenir.

| Sıra | Notebook | Süre (T4, ilk çalıştırma) |
|---|---|---|
| 1 | `01_arama_CLIP_SigLIP2.ipynb` | ~15–20 dk |
| 2 | `02_soru_cevap_Qwen3VL.ipynb` | ~30 dk |
| 3 | `03_demo_Gradio.ipynb` | ~5 dk (model yükleme) |

> Ücretsiz Colab'da aynı anda açık tutulabilen GPU oturumu sınırlıdır. Yeni bir notebook açmadan önce *Oturumları yönet* bölümünden biten oturumu kapatın; tüm ara sonuçlar Drive'da olduğu için bir şey kaybolmaz.

---

## Notebook'lar

### 1 · `01_arama_CLIP_SigLIP2.ipynb` — Semantik arama

Videoları indirir, üç görüntü-metin modeliyle kodlar ve arama deneylerini yapar.

| Bölüm | İçerik |
|---|---|
| 1–2 | Kurulum, ayarlar, Drive klasörleri |
| 3 | MSR-VTT 1k-A notasyonları ve 1.000 test videosu (2,2 GB arşivden yalnızca test videoları çıkarılır) |
| 4 | Kare örnekleme: her videodan eşit aralıklı 16 kare; N = 1, 4, 8 bunun eşit aralıklı alt kümeleri |
| 5 | Model yükleme, kare/metin kodlama, mean pooling, FAISS, metrik fonksiyonları |
| 6 | Deneyler: 3 model × N ∈ {1, 4, 8, 16} × pooling ∈ {mean, max-sim} |
| 7 | Sonuç tabloları ve grafik |
| 8 | Örnek aramalar: başarılı, CLIP'ten SigLIP 2'ye iyileşen, hâlâ hatalı |
| 9 | Serbest sorgu ve Türkçe sorgu karşılaştırması |
| 10 | En iyi ayarın FAISS indeksi ve yapılandırmasının kaydı |

**Ayarlar (2. hücre):**

```python
N_MAX  = 16              # video başına okunan kare sayısı
N_LIST = [1, 4, 8, 16]   # denenen kare sayıları
MODELS = [
    ("CLIP ViT-B/32",     "ViT-B-32-quickgelu", "openai"),
    ("CLIP ViT-B/16",     "ViT-B-16-quickgelu", "openai"),
    ("SigLIP 2 ViT-B/16", "ViT-B-16-SigLIP2",   "webli"),
]
```

`open_clip` ile tanımlı başka bir model denemek için `MODELS` listesine satır eklemek yeterlidir.

> OpenAI CLIP ağırlıkları QuickGELU aktivasyonuyla eğitildiği için `-quickgelu` model tanımları kullanılır; düz `ViT-B-32` tanımı yanlış aktivasyonla çalışır ve uyarı verir.

**Kodlama mantığı:** Kare embedding'leri `[1000, 16, d]` boyutunda tek seferde hesaplanıp Drive'a kaydedilir; farklı N değerleri bu dizinin alt kümeleriyle hesaplanır. Böylece her model videoları yalnızca bir kez kodlar. Kare okuma ve ön işleme `ThreadPoolExecutor` ile paralel, GPU kodlaması sıralı ve `float16` otomatik karışık hassasiyetle yapılır.

### 2 · `02_soru_cevap_Qwen3VL.ipynb` — Soru-cevap ve D4 analizi

Arama sonuçlarının üzerine Qwen3-VL-4B ile soru-cevap ekler ve arama hatasının soru-cevaba etkisini (D4) ölçer.

| Bölüm | İçerik |
|---|---|
| 1–2 | Kurulum, ayarlar, Drive, notasyonlar |
| 3 | Arama: 1. notebook'un SigLIP 2 embedding'lerinden top-k videolar (model yeniden çalıştırılmaz) |
| 4 | MSRVTT-QA test seti, 1.000 videoya ait sorular, 300 soruluk örneklem |
| 5 | Qwen3-VL-4B yükleme ve tek soruluk deneme |
| 6 | D4 deneyi: her soru 4 koşulda (videosuz, doğru video, top-1, top-3) |
| 7 | Sonuçlar; **7b** kök eşleşmeyle yeniden puanlama ve bootstrap güven aralıkları; **7c** LLM-as-a-Judge puanlaması (Qwen3-4B-Instruct) |
| 8 | Örnek vakalar |
| 9 | Uçtan uca demo fonksiyonu (`video_rag(sorgu, soru)`) |

**Ayarlar (2. hücre):**

```python
RET_TAG     = "ViT-B-16-SigLIP2_webli_N16"   # 1. notebook'un embedding dosyası
RET_N       = 8          # arama için kare sayısı
RET_POOLING = "mean"     # "mean" veya "max"
TOP_K       = 3
VLM_ID      = "Qwen/Qwen3-VL-4B-Instruct"
N_FRAMES_QA = 8          # VLM'ye video başına verilen kare
N_QUESTIONS = 300        # D4 örneklem büyüklüğü
VIDEO_INPUT = "video"    # "video" veya yedek yol "images"
```

**Notlar:**

- D4 cevapları her 20 soruda bir `qa/d4_cevaplar.csv` dosyasına yazılır. Colab bağlantısı koparsa hücre yeniden çalıştırıldığında kaldığı yerden devam eder.
- 7b ve 7c, kayıtlı cevapları yeniden puanlar; VLM'yi tekrar çalıştırmaz. 7c, GPU belleğini boşaltmak için Qwen3-VL'yi bellekten çıkarır; 9. bölümü çalıştırmak için 5. bölümdeki model yükleme hücresi yeniden çalıştırılmalıdır.
- Kareler önceden örneklendiği için `transformers` "fps could not be inferred" uyarısı verir ve 24 fps varsayar. MSRVTT-QA soruları zamanlamaya dayanmadığı için sonuçlara etkisi küçüktür.
- MSRVTT-QA verisi `csuhan/OneLLM_InstructionTuning` deposundaki `video/msrvtt_vqa_test.json` dosyasından alınır; yükleyici soru, cevap ve video alanlarını otomatik bulur.

### 3 · `03_demo_Gradio.ipynb` — Etkileşimli demo

SigLIP 2 metin encoder'ı ile Qwen3-VL-4B'yi yükler ve bir Gradio arayüzü açar.

- **Girdiler:** arama cümlesi (TR/EN), isteğe bağlı soru, soru-cevap için video sayısı (top-1 / top-3)
- **Çıktılar:** bulunan videoların küçük resimleri ve skorları, 1. sıradaki videonun oynatıcısı, VLM cevabı, arama ve soru-cevap süreleri
- Son hücre `share=True` ile 72 saat geçerli geçici bir paylaşım bağlantısı üretir. Videolar Drive'dan sunulduğu için `launch()` çağrısında `allowed_paths=[VIDEO_DIR]` kullanılır.

---

## Drive klasör yapısı

Notebook'lar tüm veriyi ve ara sonuçları şu klasöre yazar:

```
MyDrive/video_rag_projesi/
├── videos_test1k/     ← 1.000 MSR-VTT test videosu (.mp4)
├── embeddings/        ← frames_<model>_N16.npy, text_<model>_N16.npy, FAISS indeksi
├── results/           ← sonuç tabloları (CSV/JSON)
├── figures/           ← görseller (PNG)
└── qa/                ← D4 cevapları (d4_cevaplar.csv, d4_cevaplar_judge.csv)
```

Klasör adı her notebook'un Drive hücresindeki `BASE_DIR` değişkeninden değiştirilebilir. Notebook 1'de `USE_DRIVE = False` yapılırsa her şey Colab'ın geçici diskine (`/content`) yazılır; bu durumda 2. ve 3. notebook aynı oturumda çalıştırılmalıdır.

---

## Veri kaynakları

| Veri | Kaynak | Kullanım |
|---|---|---|
| MSR-VTT 1k-A notasyonları | [`friedrichor/MSR-VTT`](https://huggingface.co/datasets/friedrichor/MSR-VTT) · `msrvtt_test_1k.json` | 1.000 video, 1.000 sorgu cümlesi |
| MSR-VTT videoları | aynı depo · `MSRVTT_Videos.zip` | yalnızca 1k-A test videoları çıkarılır |
| MSRVTT-QA test seti | [`csuhan/OneLLM_InstructionTuning`](https://huggingface.co/datasets/csuhan/OneLLM_InstructionTuning) · `video/msrvtt_vqa_test.json` | 72.821 soru; 24.519'u 1k-A videolarına ait |

Videolar boyutları ve MSR-VTT lisansı nedeniyle bu depoya eklenmemiştir; notebook'lar bunları Hugging Face'ten indirir.

## Kullanılan modeller

| Model | Kütüphane / kimlik | Rol |
|---|---|---|
| CLIP ViT-B/32 | `open_clip` · `ViT-B-32-quickgelu`, `openai` | arama baseline |
| CLIP ViT-B/16 | `open_clip` · `ViT-B-16-quickgelu`, `openai` | arama, aynı boyutta kontrol |
| SigLIP 2 ViT-B/16 | `open_clip` · `ViT-B-16-SigLIP2`, `webli` | arama, ana model |
| Qwen3-VL-4B-Instruct | `transformers` · `Qwen/Qwen3-VL-4B-Instruct` | soru-cevap |
| Qwen3-4B-Instruct-2507 | `transformers` · `Qwen/Qwen3-4B-Instruct-2507` | LLM-as-a-Judge puanlaması |

Hiçbir model eğitilmemiş ya da ince ayar yapılmamıştır.

## Tekrarlanabilirlik

- Rastgelelik içeren tüm adımlar (soru örneklemi, örnek vaka seçimi, bootstrap) `SEED = 0` ile sabitlenmiştir.
- VLM ve judge açgözlü kod çözme (`do_sample=False`) ile çalışır.
- Aynı donanım ve kütüphane sürümleriyle sonuçlar birebir tekrarlanmalıdır; farklı GPU ve sürümlerde float16 hesaplamaları nedeniyle küçük (±0,1–0,5 puan) farklar görülebilir.

## Sonuç dosyaları

| Dosya | İçerik |
|---|---|
| `results/retrieval_D1_D3.csv` | Model, N, pooling için R@1, R@5, R@10, MdR, MnR (21 satır) |
| `results/qa_D4_dogruluk_3puanlama.csv` | 4 koşul × tam eşleşme / kök eşleşme / LLM-judge doğruluğu ve %95 güven aralığı |
| `results/d4_cevaplar_judge.csv` | Her soru ve koşul için soru, referans cevap, VLM cevabı, arama sırası ve dört puan sütunu (`exact`, `contains`, `lemma`, `judge`) |

Sonuçların yorumu için: [`docs/Proje_Raporu_Video_Arama_VLM.pdf`](docs/Proje_Raporu_Video_Arama_VLM.pdf)
