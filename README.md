<div align="center">

<img src="assets/banner.png" alt="Sketch2Model — Active Continual Learning & Architectural Floor Plan Reconstruction" width="100%" />

<br />
<br />

[![Python](https://img.shields.io/badge/Python-3.11-1E293B?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%2F%20CUDA-1E293B?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20%2B%20ConvNeXt-1D4ED8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![GNN](https://img.shields.io/badge/Topology-Pure--PyTorch%20GATv2-0F766E?style=flat-square)](ai_engine/models/topo_gnn.py)
[![Tests](https://img.shields.io/badge/Pytest-20%2F20%20Passing-15803D?style=flat-square)](tests/)
[![Status](https://img.shields.io/badge/ML%20Core-Stage%204B%20Real%20CVC--FP%20%26%203D%20Verified-15803D?style=flat-square)](docs/02_ilerleme_ve_deney_raporu.md)

<p>
  <a href="#projenin-amacı-ve-araştırma-sorusu">Amaç & Araştırma</a> •
  <a href="#sistem-ve-ml-mimarisi">Mimari</a> •
  <a href="#karşılaştırılan-yöntemler-ve-topofeedback-v2">TopoFeedback v2</a> •
  <a href="#veri-setleri-dijital-sentetik-ve-gerçek-dünya">Veri Setleri</a> •
  <a href="#doğrulanmış-deney-sonuçları">Bulgular (Sentetik & Gerçek)</a> •
  <a href="#literatür-karşılaştırması-ve-özgün-katkı">Literatür</a> •
  <a href="#kurulum-ve-kullanım">Kurulum</a>
</p>

</div>

---

## Projenin Amacı ve Araştırma Sorusu

**Sketch2Model**, kullanıcıların elle çizdikleri veya taradıkları mimari kat planlarını analiz ederek duvar, kapı, pencere ve oda yapılarını **düzenlenebilir 2B topoloji grafına (`PlanGraph`)** ve **3B mimari modele (`.obj` + izometrik render)** dönüştüren; aynı zamanda kullanıcıların yaptığı **sınırlı sayıdaki düzeltmeden eski bilgilerini unutmadan öğrenebilen** (*Human-in-the-Loop Active Continual Learning*) bir makine öğrenmesi araştırma ve uygulama sistemidir.

Çalışmanın temel araştırma sorusu şudur:

> *"Dijital kat planlarıyla eğitilmiş bir makine öğrenmesi modeli, kullanıcıdan aldığı sınırlı sayıdaki düzeltmeyi kullanarak daha önce karşılaşmadığı el çizimi ve gerçek dünya mimari plan tarzlarına uyum sağlayabilir mi ve bunu yaparken eski öğrendiklerini koruyabilir mi?"*

Proje iki tamamlayıcı eksende ilerler:
1. **Akademik / Bilimsel Çekirdek *(Tamamlandı & Doğrulandı)*:** Mimari topoloji kısıtlarını (açık duvar ucu, kapanmayan oda, duvara oturmayan kapı) hem aktif sorgu seçimine (**`TopoFeedback v2 / TopoBADGE`**) hem de parametre verimli sürekli öğrenmeye (**Frozen ConvNeXt + `%0.65` Adapter + 5× `TopoGATv2` + `DER++` Replay**) bağlayarak hem sentetik ($D_{\text{syn}}$) hem de gerçek dünya (`CVC-FP`, 122 plan) verilerinde ayrı ayrı doğrulamak.
2. **Mühendislik / Uygulama Katmanı *(Sırada — Aşama 5–6)*:** Doğrulanmış ML çekirdeğini **FastAPI + Next.js + Three.js** (2B düzeltme & anlık 3B ekstrüzyon) ve ardından **Flutter** mobil istemciyle uçtan uca bir ürüne dönüştürmek.

---

## Sistem ve ML Mimarisi

Sistem, yerel tüketici seviyesi donanım (`CPU`, kısıtlı RAM) ile bulut GPU (`Google Colab T4/L4`) arasında **hibrit mimari** olarak tasarlanmıştır:

<div align="center">
  <img src="assets/architecture.png" alt="Sketch2Model Sistem ve Active Continual Learning Mimarisi" width="100%" />
</div>

### Temel Mimari Kararlar
- **BatchNorm'suz Çok-Görevli Görsel Omurga (`FloorPlanMultiTaskNet`):** `ConvNeXt-Tiny` (`LayerNorm`) + `stride 1 & 2` yüksek çözünürlüklü `GroupNorm` detay skip kolu. Küçük batch'li sürekli öğrenme güncellemelerinde `BatchNorm` istatistik çöküşünü engeller ve ince duvar/kapı sınırlarını korur.
- **Sıfır Harici Bağımlılıklı `TopoGATv2` Ensemble (`ai_engine/models/topo_gnn.py`):** Kırık duvar uçları arasında aday köprü kenarları (`gap_bridge`) üreten *over-complete* aday graf üzerinde 5 üyeli saf PyTorch dinamik **GATv2** (`index_add_` + kararlı segment-softmax). Her aday kenar için hem bağlantı olasılığı hem de kalibre edilmiş **epistemik belirsizlik entropisi $U(i)$** üretir.
- **Parametre Verimli Sürekli Öğrenme (`%0.65` Adapter + `DER++` + `Masked Loss`):** `ConvNeXt` omurgası (`%99.35` ağırlık) dondurulur; yalnızca **`189.7K / 29.17M` (`%0.65`)** adaptör/detay parametresi ve `TopoGNNEnsemble` katmanları güncellenir. Eski stiller stil-dengeli **Experience Replay + DER++ logit damıtması** ile korunur.
- **Deterministik 2B → 3B Mimari Model Üretici (`ai_engine/mesh3d.py`):** Temizlenmiş 2B `PlanGraph` JSON'u ek ağır 3B derin öğrenme gerektirmeden milisaniyeler içinde Three.js / Blender uyumlu 3B **Wavefront `.obj`** dosyasına ve izometrik mimari önizlemeye dönüştürülür.

---

## Karşılaştırılan Yöntemler ve TopoFeedback v2

Aynı düzeltme bütçesi ($B \in \{10, 25, 50, 100\}$) ve 3 rastgele tohum altında 6 strateji izole olarak karşılaştırılır (`ai_engine/learning/query_strategies.py`):

| # | Strateji | Kısa Tanım | Rolü |
| :---: | :--- | :--- | :--- |
| **1** | `fixed` | Kullanıcı düzeltmesi almayan sabit model | Alt taban çizgisi |
| **2** | `random` | Rastgele seçilen $B$ kenar üzerinden sürekli öğrenme | Rastgele AL tabanı |
| **3** | `uncertainty` | Yalnızca ensemble entropisi + epistemik varyans $U(i)$ | Klasik AL tabanı |
| **4** | `badge` | Hayali-etiketli gradyan embedding'leri + `k-means++` (Ash et al., ICLR 2020) | Güçlü literatür rakibi |
| **5** | `topology_only` | Yalnızca mimari topoloji ihlal etkisi $T(i)$ | Saf yapısal taban |
| **6** | **`topofeedback` (v2 — TopoBADGE)** | Topoloji & temsil ağırlıklı gradyan embedding'i: $\tilde{\mathbf{g}}_i = (1 + \beta_T \tilde{T}_i + \beta_R \tilde{R}_i)\mathbf{g}_i$ + `k-means++` | **Önerilen yöntem** |

---

## Veri Setleri (Dijital, Sentetik ve Gerçek Dünya)

Ders hocası protokolü doğrultusunda **sentetik ($D_{\text{syn}}$)** ve **gerçek dünya ($D_{\text{real}}$ / `CVC-FP`)** değerlendirmeleri birbirinden tamamen ayrı raporlanır:

| Veri Katmanı | Kaynak | Kapsam ve Amaç |
| :--- | :--- | :--- |
| **$D_0$ (Dijital Temel)** | **CubiCasa5K** (`4.200 train / 400 val`, resmi split) | Dijital kat planı ön eğitimi ve eski bilgiyi koruma (`Forgetting`) ölçümü |
| **$D_{\text{syn}}$ (Sentetik El Çizimi)** | `ai_engine/data/sketch_styles.py` — 4 deterministik stil | Kontrollü *Style-Incremental* deneyler, `DER++` ve `TopoFeedback v1 → v2` ablasyonu |
| **$D_{\text{real}}$ (Gerçek Dış Veri)** | **`CVC-FP`** *(de las Heras et al., IJDAR 2015, UAB Barcelona — 122 gerçek taranmış/çizilmiş plan, 4+ stil, SVG)* | Sentetikten bağımsız gerçek cross-dataset alan kayması, `%0.65` Adapter, 6 yöntemli ACL & 3B test |
| **Mürekkep Kâğıt Stres Testi** | **Hugging Face `ossaili/ink_sketch_v1`** *(nitel)* | Gerçek kareli defter mürekkep çizimlerinde 2B/3B sıfır-atış dayanıklılık kontrolü |

<div align="center">
  <img src="assets/sketch_styles_preview.png" alt="4 Sentetik El Çizimi Stili Önizlemesi" width="100%" />
  <br />
  <sub><em><code>sketch_styles.py</code> tarafından aynı 2B plandan piksel hizalamalı üretilen 4 farklı sentetik el çizimi stili: tek çizgi tükenmez kalem, kurşun kalem çift çizgi, kareli defter mavi kalem ve kalın keçe kalem kroki.</em></sub>
</div>

---

## Doğrulanmış Deney Sonuçları

> Aşağıdaki tüm metrikler Colab GPU üzerinde üretilmiş doğrulanmış gerçek deney çıktılarıdır ([`docs/02_ilerleme_ve_deney_raporu.md`](docs/02_ilerleme_ve_deney_raporu.md)).

### 1. Gerçek Dünya Dış Veri Benchmark'ı (`CVC-FP`, 122 Gerçek Plan — Sentetikten Tamamen Ayrı)

#### A) Cross-Dataset Alan Kayması, `%0.65` CNN Adapter Kurtarımı & Unutma Ablasyonu (`62` Görülmemiş Gerçek Test Planı)

| Koşul (`CVC-FP` Adaptasyon Planı $K$) | Eğitilen Param | `CVC-FP` Macro F1 | `CVC-FP` mIoU | `CVC-FP` Wall F1 | `CVC-FP` Door F1 | `CVC-FP` TVR | Eski `CubiCasa5K` ($D_0$) | Eski $D_0$ Unutma |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`K=0` (Sabit CubiCasa5K Modeli)** | `0` (`%0.00`) | 0.2676 | 0.2152 | 0.0168 | 0.0000 | 0.2962 | 0.5450 | 0.0000 |
| **`K=5` + `D_0` Replay** | `189.7K` (`%0.65`) | 0.6393 | 0.5435 | 0.6642 *(+64.7p)* | 0.2877 | 0.6657 | 0.5307 | **0.0143** |
| **`K=15` + `D_0` Replay** | `189.7K` (`%0.65`) | 0.6691 | 0.5693 | 0.6863 | 0.3679 | 0.7763 | **0.5375** | **0.0075** *(23× az)* |
| `K=15` **No-Replay (Ablasyon)** | `189.7K` (`%0.65`) | 0.6972 | 0.6033 | 0.7170 | 0.4090 | 0.7321 | **0.3724** *(çöküş)* | **0.1726** *(felaket)* |
| **`K=30` + `D_0` Replay (Final)** | `189.7K` (`%0.65`) | **0.6997** | **0.6006** | **0.8596** *(+84.3p)* | **0.3690** | **0.8171** | **0.5379** *(TVR 0.668)* | **0.0071** *(%0.71)* |

#### B) Gerçek `CVC-FP` Üzerinde 6 Yöntemli ACL Kıyaslaması (`B ∈ {10, 25, 50, 100}`, 3 Seed, `DER++` Replay)

| Strateji | `B=10` EdgeCls / TVR | `B=25` EdgeCls / TVR | `B=50` EdgeCls / GraphF1 / TVR | `B=100` EdgeCls / TVR | `B=100` Eski $D_0$ Unutma |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fixed` | 0.2657 / 0.5141 | 0.2657 / 0.5141 | 0.2657 / 0.2302 / 0.5141 | 0.2657 / 0.5141 | 0.0000 |
| `uncertainty` | 0.4463 / 0.7094 | 0.5066 / 0.7634 | 0.4995 / 0.3986 / 0.7456 | 0.5682 / 0.8149 | 0.0048 |
| `topology_only` | 0.4410 / 0.6908 | 0.5267 / 0.7249 | 0.5638 / 0.4287 / 0.7676 | 0.5980 / 0.7944 | 0.0163 |
| `badge` *(ICLR 2020)* | 0.6230 / 0.7997 | 0.6890 / 0.8722 | 0.6871 / 0.4789 / 0.8643 | 0.7397 / 0.9042 | 0.0155 |
| **`topofeedback` (v2 — Önerilen)** | **0.6748** / **0.8522** | **0.7342** / **0.8997** | **0.7730** / **0.4863** / **0.9127** | **0.7998** / **0.9198** | **0.0142** |
| `random` *(Dürüst referans)* | 0.7703 / 0.9144 | 0.8218 / 0.9291 | 0.8041 / 0.4550 / 0.9222 | 0.8171 / 0.9318 | 0.0098 |

- **Önemli Bilimsel Bulgular:** (1) Gerçek `CVC-FP` verisinde **`TopoFeedback v2`**, tüm aktif literatür rakiplerini (`BADGE`, `Uncertainty`, `Topology-Only`) **4 bütçenin tamamında `+4.5`–`+8.6` puan geçmiştir**. (2) Ağır soğuk-başlangıçta (`fixed=0.266`) `random` ikili sınıflandırmada (`Edge Cls F1`) hızlı başlasa da, katı geometrik duvar eşleşmesinde (**`Graph Edge F1`**) `TopoFeedback v2` (`0.4863` @ `B=50`) ve `BADGE` (`0.4902` @ `B=100`), `random`'ı (`0.4550` / `0.4411`) **`+3.1`–`+4.9` puan geride bırakmıştır**.

<div align="center">
  <img src="docs/stage4b_real_cvcfp/cvcfp_real_benchmark_curves.png" alt="CVC-FP Gerçek Dünya Adapter Kurtarım ve 6-Yöntem ACL Eğrileri" width="100%" />
</div>

#### C) Gerçek `CVC-FP` Planından Önce (`K=0`) → Sonra 2B (`K=30`) → 3B Mimari Model Üretimi

| Adaptasyon Öncesi (`K=0`, 0 Duvar) | Adaptasyon Sonrası 2B (`K=30`, `%0.65` Adapter) | Üretilen 3B Mimari Model (`125` duvar, `63` açıklık) |
| :---: | :---: | :---: |
| <img src="docs/stage4b_real_cvcfp/cvcfp_before_adapter_0_2d.png" width="260" /> | <img src="docs/stage4b_real_cvcfp/cvcfp_after_adapter_k30_0_2d.png" width="260" /> | <img src="docs/stage4b_real_cvcfp/cvcfp_after_adapter_k30_0_3d.png" width="320" /> |

---

### 2. Kontrollü Sentetik El Çizimi Benchmark'ı ($D_{\text{syn}}$ — Aşama 1, 2, 3 & 4 Özeti)

| Deney / Aşama | Ana Doğrulanmış Sonuç |
| :--- | :--- |
| **Aşama 1 (`CubiCasa5K` Baseline, 4.200/400)** | `Macro F1=0.5284` *(Global 0.5559)*, `mIoU=0.4320`, `Room F1=0.8538`, `Wall=0.3249`, `Window=0.3808`, `Door=0.1745` *(+%59)*, `Edge F1=0.0642` *(+%35)* |
| **Aşama 2 (`Domain Shift` & 5× `TopoGATv2`)** | Sabit CNN `style_a`/`style_d` el çizimlerinde duvarlarda `4×`, kapılarda `%97–99` çöktü; `TopoGATv2` `D_0`'da `TVR +8.14` puan (`0.647→0.728`) ve kapalı odayı `2×` artırdı |
| **Aşama 3 (`DER++` GNN Unutma Ablasyonu)** | `Naive Fine-Tune` unutma `0.0411` → `ER Only` `0.0422` → **`DER++ + Logit Distill` `0.0013` (`31×` daha az unutma!)** |
| **Aşama 3–4 (`%0.65` CNN Adapter, $D_{\text{syn}}$)** | `style_a` (`K=30`): `Wall 0.061→0.765`, `Win 0.009→0.802`, `Door 0.000→0.329`, `Forget=0.0051` *(No-Replay `0.0570`)*; `style_d` (`K=30`): `Wall 0.097→0.728`, `Forget=0.0000` |
| **Aşama 4 (`TopoFeedback v1 → v2` Ablasyonu, `style_c`, $B=50$)** | `v1 Linear`: `0.7952 (TVR 0.5905, Forget 0.0100)` → **`v2 TopoBADGE`**: **`0.8384` (+4.32p, `TVR 0.6203`, `Forget 0.0015` — `6.7×` az)**; `BADGE` (`0.8456 ± 0.0088`) ile istatistiksel başa baş |

---

## Literatür Karşılaştırması ve Özgün Katkı

Ayrıntılı 8 makalelik doğrulanmış tablo [`docs/02_ilerleme_ve_deney_raporu.md`](docs/02_ilerleme_ve_deney_raporu.md) ve [`docs/03_hoca_sunum_ve_makale_ozeti.md`](docs/03_hoca_sunum_ve_makale_ozeti.md) dosyalarında yer almaktadır:

- **Dijital Kat Planı Yöntemleri** (*Raster-to-Vector* ICCV'17, *CubiCasa5K* SCIA'19, *DFPR* ICCV'19, *Lv et al.* CVPR'21, *VectorFloorSeg* CVPR'23): Yalnızca statik dijital planlarda çalışır; el çizimi stil kayması ve sürekli öğrenme yoktur.
- **Al-Turki et al. (Scientific Reports, 2023):** Dijital planlarda tek havuzlu YOLOv5 Active Learning uygular; topoloji ve unutma ölçümü yoktur.
- **Sketch2BIM (`arXiv:2510.20838`, 2025):** El çiziminde çoklu-ajan MLLM (`9B+` param) + HITL ile tekil çizimi düzeltir, ancak **ağırlık güncelleyerek yeni çizim stilini kalıcı öğrenmez**.
- **Vu et al. (2023) & AccuACL (2025):** Active Continual Learning çalışır ancak yalnızca düz görüntü/metin sınıflandırmada (`CIFAR`/`TinyImageNet`); yapısal 2B kat planı grafı yoktur.
- **Sketch2Model'in Doğrulanmış Özgün Katkısı:** Saf dijital statik segmentasyonda offline modellerle yarışmak yerine; **görülmemiş el çizimi / gerçek dünya mimari plan stillerine `%0.65` parametreyle, 5–30 plan içinde, `%0.00–%0.71` unutmayla kalıcı adapte olabilen ve 3B model üretebilen** ilk yapısal Active Continual Learning çerçevelerinden biridir.

---

## Proje Dizin Yapısı

```text
Sketch2Model/
├── ai_engine/
│   ├── schemas.py                      # PlanGraph, TopologyReport & metrik Pydantic v2 şemaları
│   ├── preprocessing.py                # OpenCV perspektif deskew (parlaklık polarite korumalı) & CLAHE
│   ├── vectorizer.py                   # İskeletleştirme, RDP, doğrusal duvar birleştirme (collinear merge)
│   ├── topology.py                     # Shapely düzlemsel oda çıkarımı, TVR & yapısal etki skoru T(i)
│   ├── mesh3d.py                       # Deterministik 2B PlanGraph -> 3B .obj & izometrik mimari render
│   ├── metrics.py                      # Seg/Graph F1, Learning Gain, Forgetting Rate, ResourceMonitor
│   ├── visualize.py                    # 2B PlanGraph + topoloji ihlali görsel bindirme
│   ├── cli.py                          # Yerel CPU komut satırı aracı (preprocess / parse-svg)
│   ├── data/
│   │   ├── cubicasa_parser.py          # Saf Python CubiCasa5K SVG ayrıştırıcı
│   │   ├── cvcfp_parser.py             # Saf Python gerçek CVC-FP (UAB Barcelona, 122 plan) SVG ayrıştırıcı
│   │   ├── sketch_styles.py            # 4 deterministik sentetik el çizimi stili (D_syn)
│   │   └── real_sketch_manifest.py     # Gerçek el çizimi benchmark manifesti (D_real)
│   ├── graph/
│   │   └── candidate_builder.py        # Over-complete gap-bridge aday grafı & GNN refiner
│   ├── models/
│   │   ├── baseline_net.py             # ConvNeXt-Tiny + HighRes Skip + BottleneckAdapter2d (BatchNorm'suz)
│   │   └── topo_gnn.py                 # Saf PyTorch GATv2 & 5 üyeli Deep Ensemble
│   └── learning/
│       ├── query_strategies.py         # 6 sorgu stratejisi (Fixed, Random, Uncertainty, BADGE, Topo, TopoFeedback v1/v2)
│       ├── replay_buffer.py            # Stil-dengeli DER++ Experience Replay bellek tamponu
│       ├── continual_trainer.py        # Blok-graf batch'li DER++ GNN & Frozen-Backbone %0.65 CNN Adapter
│       └── acl_benchmark.py            # İzole, çok-tohumlu simüle Oracle ACL benchmark motoru
├── assets/                             # Kapak görseli, mimari diyagram ve 4 stil önizlemesi
├── docs/
│   ├── 01_proje_analizi_ve_gereksinimler.md
│   ├── 02_ilerleme_ve_deney_raporu.md  # Makale taslak kaynağı & zorunlu iterasyon günlüğü
│   ├── 03_hoca_sunum_ve_makale_ozeti.md# Akademik sunum & makale savunma özeti
│   ├── stage1_baseline/                # Aşama 1 Koşu 1 (600 plan)
│   ├── stage1_baseline_run2/           # Aşama 1 Koşu 2 Final (4.200 plan)
│   ├── stage2_gnn/                     # Aşama 2 Domain Shift & GNN sonuçları
│   ├── stage3_4_acl/                   # Aşama 3–4 Koşu 1 (CNN Adapter, DER++, 6-Yöntem v1)
│   ├── stage3_4_acl_v2/                # Aşama 3–4 Koşu 2 (TopoFeedback v2 / TopoBADGE)
│   └── stage4b_real_cvcfp/             # Aşama 4B Gerçek CVC-FP (122 plan) & 3B çıktıları
├── notebooks/
│   ├── stage1_colab_cubicasa_baseline.ipynb
│   ├── stage2_colab_gnn_and_styles.ipynb
│   ├── stage3_4_colab_acl_topofeedback.ipynb
│   └── stage4b_colab_real_cvcfp_benchmark.ipynb
├── tests/                              # Yerel CPU birim testleri (20/20 geçiyor)
├── AGENTS.md                           # Aşamalı geliştirme & akademik raporlama kuralları
├── requirements-local.txt              # Yerel CPU bağımlılıkları
└── requirements-colab.txt              # Google Colab T4/L4 GPU bağımlılıkları
```

---

## Kurulum ve Kullanım

### 1. Yerel CPU Geliştirme Ortamı (Windows / Linux / macOS — Python 3.11)

```powershell
git clone https://github.com/omartthr/Sketch2Model.git
cd Sketch2Model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-local.txt
```

### 2. Birim Testlerini Çalıştır (`20 / 20` Yerel CPU Doğrulama)

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 3. Google Colab GPU Deney Defterleri (T4 / L4)

| Aşama | Colab Defteri | Ürettiği Doğrulanmış Çıktılar |
| :---: | :--- | :--- |
| **Aşama 1** | [`notebooks/stage1_colab_cubicasa_baseline.ipynb`](notebooks/stage1_colab_cubicasa_baseline.ipynb) | `stage1_baseline_best.pt`, `stage1_baseline_metrics.json`, `loss_curve.png` |
| **Aşama 2** | [`notebooks/stage2_colab_gnn_and_styles.ipynb`](notebooks/stage2_colab_gnn_and_styles.ipynb) | `stage2_gnn_ensemble.pt`, `stage2_metrics.json`, 4-stil & GNN görselleri |
| **Aşama 3 & 4** | [`notebooks/stage3_4_colab_acl_topofeedback.ipynb`](notebooks/stage3_4_colab_acl_topofeedback.ipynb) | $D_{\text{syn}}$ 6 yöntem × 4 bütçe × 3 seed, `DER++` Forgetting, `%0.65` Adapter & `TopoFeedback v2` |
| **Aşama 4B** | [`notebooks/stage4b_colab_real_cvcfp_benchmark.ipynb`](notebooks/stage4b_colab_real_cvcfp_benchmark.ipynb) | Gerçek **`CVC-FP` (122 plan)** Adapter + 6-Yöntem ACL + 3B `.obj`/PNG & `ink_sketch_v1` canlı demo |

---

## Geliştirme Yol Haritası

| Aşama | Kapsam | Durum |
| :--- | :--- | :---: |
| **Aşama 0** | Proje Analizi, Literatür Çerçevesi, Mimari Kararlar & Raporlama Altyapısı | **Tamamlandı** |
| **Aşama 1** | OpenCV Ön İşleme + Tam CubiCasa5K Baseline (`ConvNeXt + HighResSkip`) & Vektörleştirme | **Tamamlandı** |
| **Aşama 2** | 4 Stilli Sentetik El Çizimi Benchmark'ı ($D_{\text{syn}}$) & 5× `TopoGATv2` GNN Rafinasyonu | **Tamamlandı** |
| **Aşama 3 & 4** | Active Continual Learning (`DER++` + `%0.65` Adapter + `GNN`) & `TopoFeedback v1 → v2` ($D_{\text{syn}}$) | **Tamamlandı** |
| **Aşama 4B** | Gerçek Dünya Dış Veri (`CVC-FP`, 122 Plan) Benchmark'ı & Deterministik 2B → 3B `.obj`/Render | **Tamamlandı** |
| **Aşama 5** | Web 2B Düzeltme + Canlı 3B Three.js Uygulaması (`FastAPI` + `Next.js`) & Gerçek Kullanıcı Testi | **Sırada** |
| **Aşama 6** | Mobil İstemci (`Flutter`) & Akademik Makale Derlemesi | Planlandı |

---

## Dokümantasyon

- **[Proje Analizi ve Gereksinim Dokümanı](docs/01_proje_analizi_ve_gereksinimler.md)** — Araştırma sorusu, mimari kararlar ve değerlendirme protokolü.
- **[İlerleme, Deney ve Sonuç Raporu](docs/02_ilerleme_ve_deney_raporu.md)** — Makale taslak kaynağı, tüm gerçek deney tabloları ve kronolojik teknik sorun / iterasyon günlüğü.
- **[Akademik Sunum & Makale Savunma Özeti](docs/03_hoca_sunum_ve_makale_ozeti.md)** — Ders hocası sunumu için kanıtlı özet, literatür konumlandırması ve muhtemel jüri/hoca sorularına dürüst yanıtlar.
