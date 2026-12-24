<div align="center">

<img src="assets/banner.png" alt="Sketch2Model — Active Continual Learning & Architectural Floor Plan Reconstruction" width="100%" />

<br />
<br />

[![Python](https://img.shields.io/badge/Python-3.11-1E293B?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%2F%20CUDA-1E293B?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20%2B%20ConvNeXt-1D4ED8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![GNN](https://img.shields.io/badge/Topology-Pure--PyTorch%20GATv2-0F766E?style=flat-square)](ai_engine/models/topo_gnn.py)
[![Tests](https://img.shields.io/badge/Pytest-16%2F16%20Passing-15803D?style=flat-square)](tests/)
[![Status](https://img.shields.io/badge/Stage-3%2F4%20ACL%20Benchmark-B45309?style=flat-square)](docs/02_ilerleme_ve_deney_raporu.md)

<p>
  <a href="#projenin-amacı-ve-araştırma-sorusu">Amaç & Araştırma</a> •
  <a href="#sistem-ve-ml-mimarisi">Mimari</a> •
  <a href="#karşılaştırılan-yöntemler-ve-topofeedback">TopoFeedback & ACL</a> •
  <a href="#veri-setleri-ve-4-stilli-el-çizimi-benchmarkı">Veri Setleri</a> •
  <a href="#doğrulanmış-deney-sonuçları">Bulgular</a> •
  <a href="#kurulum-ve-kullanım">Kurulum</a> •
  <a href="#geliştirme-yol-haritası">Yol Haritası</a>
</p>

</div>

---

## Projenin Amacı ve Araştırma Sorusu

**Sketch2Model**, kullanıcıların elle çizdikleri mimari kat planlarını analiz ederek duvar, kapı, pencere ve oda yapılarını **düzenlenebilir 2B topoloji grafına (`PlanGraph`)** ve **3B mimari modele** dönüştüren; aynı zamanda kullanıcıların yaptığı **sınırlı sayıdaki kısmi düzeltmeden eski bilgilerini unutmadan öğrenebilen** (*Human-in-the-Loop Active Continual Learning*) bir makine öğrenmesi araştırma ve uygulama sistemidir.

Çalışmanın temel araştırma sorusu şudur:

> *"Dijital kat planlarıyla eğitilmiş bir makine öğrenmesi modeli, kullanıcıdan aldığı sınırlı sayıdaki kısmi düzeltmeyi kullanarak daha önce karşılaşmadığı el çizimi mimari plan tarzlarına uyum sağlayabilir mi ve bunu yaparken eski öğrendiklerini koruyabilir mi?"*

Proje iki tamamlayıcı eksende ilerler:
1. **Akademik / Bilimsel Çekirdek:** Mimari topoloji kısıtlarını (açık duvar ucu, kapanmayan oda, duvara oturmayan kapı) hem aktif sorgu seçimine (**`TopoFeedback`**) hem de kısmi etiketli sürekli öğrenmeye (**Frozen Backbone + Adapter + GNN + DER++ Replay**) bağlayarak 6 farklı yöntemi kontrollü deneylerle karşılaştırmak.
2. **Mühendislik / Uygulama Katmanı:** Doğrulanmış ML çekirdeğini **FastAPI + Next.js + Three.js** (2B düzeltme & anlık 3B ekstrüzyon) ve ardından **Flutter** mobil istemciyle uçtan uca bir ürüne dönüştürmek.

---

## Sistem ve ML Mimarisi

Sistem, yerel tüketici seviyesi donanım (`CPU`, kısıtlı RAM) ile bulut GPU (`Google Colab T4/L4`) arasında **hibrit mimari** olarak tasarlanmıştır:

<div align="center">
  <img src="assets/architecture.png" alt="Sketch2Model Sistem ve Active Continual Learning Mimarisi" width="100%" />
</div>

### Temel Mimari Kararlar
- **BatchNorm'suz Çok-Görevli Görsel Omurga (`FloorPlanMultiTaskNet`):** `ConvNeXt-Tiny` (`LayerNorm`) + `stride 1 & 2` yüksek çözünürlüklü `GroupNorm` detay skip kolu. Küçük batch'li sürekli öğrenme güncellemelerinde `BatchNorm` istatistik çöküşünü engeller ve 3–5 px kalınlığındaki ince duvar/kapı sınırlarını korur.
- **Sıfır Harici Bağımlılıklı `TopoGATv2` Ensemble (`ai_engine/models/topo_gnn.py`):** Kırık duvar uçları arasında aday köprü kenarları (`gap_bridge`) üreten *over-complete* aday graf üzerinde 5 üyeli saf PyTorch dinamik **GATv2** (`index_add_` + kararlı segment-softmax). Her aday kenar için hem bağlantı olasılığı hem de kalibre edilmiş **epistemik belirsizlik entropisi $U(i)$** üretir.
- **Parametre Verimli Sürekli Öğrenme (`DER++` + `Masked Loss`):** `ConvNeXt` omurgası (`> %95` ağırlık) dondurulur; yalnızca hafif `BottleneckAdapter2d` + detay adaptörleri ve `TopoGNNEnsemble` katmanları **yalnızca kullanıcı/Oracle tarafından düzeltilen bölgelerde** (`valid_mask`) güncellenir. Eski stiller stil-dengeli **Experience Replay + DER++ logit damıtması** ile korunur.
- **Deterministik 3B Ekstrüzyon:** Temizlenmiş 2B `PlanGraph` JSON'u ek ağır derin öğrenme gerektirmeden milisaniyeler içinde %100 düzenlenebilir 3B mimari modele yükseltilir.

---

## Karşılaştırılan Yöntemler ve TopoFeedback

Aynı düzeltme bütçesi ($B \in \{10, 25, 50, 100\}$) ve çoklu rastgele tohumlar altında 6 strateji izole olarak karşılaştırılır (`ai_engine/learning/query_strategies.py`):

| # | Strateji | Kısa Tanım | Rolü |
| :---: | :--- | :--- | :--- |
| **1** | `fixed` | Kullanıcı düzeltmesi almayan sabit model | Alt taban çizgisi |
| **2** | `random` | Rastgele seçilen $B$ kenar üzerinden sürekli öğrenme | Rastgele AL tabanı |
| **3** | `uncertainty` | Yalnızca ensemble entropisi + epistemik varyans $U(i)$ | Klasik AL tabanı |
| **4** | `badge` | Hayali-etiketli gradyan embedding'leri + `k-means++` (Ash et al., ICLR 2020) | Güçlü literatür rakibi |
| **5** | `topology_only` | Yalnızca mimari topoloji ihlal etkisi $T(i)$ | Saf yapısal taban |
| **6** | **`topofeedback`** | $S(i) = w_u \tilde{U}(i) + w_t \tilde{T}(i) + w_r \tilde{R}(i)$ + açgözlü MMR çeşitlilik | **Önerilen yöntem (deneysel hipotez)** |

- **Ölçülen Metrikler:** `Macro F1`, `mIoU`, `Wall/Door/Window/Room F1`, `Node F1`, `Graph Edge F1`, `Opening F1`, `Topological Validity Rate (TVR)`, `Learning Gain`, `Forgetting Rate`, `Correction Efficiency` ve gerçek kullanıcı düzeltme süresi (en iyi 2 yöntemle).

---

## Veri Setleri ve 4 Stilli El Çizimi Benchmark'ı

Ders hocası yönlendirmesi doğrultusunda **sentetik ($D_{\text{syn}}$)** ve **gerçek el çizimi ($D_{\text{real}}$)** değerlendirmeleri birbirinden tamamen ayrı raporlanır:

| Veri Katmanı | Kaynak | Amaç |
| :--- | :--- | :--- |
| **$D_0$ (Temel Ön Eğitim)** | **CubiCasa5K** (`4.200 train / 400 val`, resmi split) | Dijital kat planı duvar, oda, kapı, pencere ve köşe temsili |
| **$D_{\text{syn}}$ (Kontrollü Stil Kayması)** | `ai_engine/data/sketch_styles.py` — 4 deterministik el çizimi stili | Tekrarlanabilir *Style-Incremental* deneyler, GNN & `TopoFeedback` ablasyonları |
| **$D_{\text{real}}$ (Gerçek El Çizimi)** | `ai_engine/data/real_sketch_manifest.py` — 50–100 gerçek kâğıt-kalem plan | Yazar/stil bazlı gerçek dünya doğrulaması (ayrı raporlanır) |

<div align="center">
  <img src="assets/sketch_styles_preview.png" alt="4 Sentetik El Çizimi Stili Önizlemesi" width="100%" />
  <br />
  <sub><em><code>sketch_styles.py</code> tarafından aynı 2B plandan piksel hizalamalı üretilen 4 farklı çizim stili ve sembol konvansiyonu: tek çizgi tükenmez kalem, kurşun kalem çift çizgi, kareli defter mavi kalem ve kalın keçe kalem kroki.</em></sub>
</div>

---

## Doğrulanmış Deney Sonuçları

> Tüm sayılar gerçek deney çıktılarıdır ([`docs/02_ilerleme_ve_deney_raporu.md`](docs/02_ilerleme_ve_deney_raporu.md)). Henüz tamamlanmamış Aşama 3–4 GPU koşuları için tahmini sonuç eklenmemiştir.

### 1. Aşama 1 — CubiCasa5K Baseline İterasyonu (Koşu 1 vs. Koşu 2 Final)

| Koşu / Konfigürasyon | Donanım | Eğitim / Val | Macro F1 | mIoU | Room F1 | Wall F1 | Window F1 | Door F1 | Opening F1 | Edge F1 | TVR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Koşu 1** (`v1`, 12 ep) | Colab T4 | 600 / 100 | 0.4815 | 0.3852 | 0.8051 | 0.3074 | 0.2977 | 0.1099 | 0.2865 | 0.0474 | 0.6959 |
| **Koşu 2 Final** (`v2 + HighResSkip + Collinear Merge`, 18 ep) | Colab L4 | 4.200 / 400 | **0.5284** *(Global: 0.5559)* | **0.4320** | **0.8538** | **0.3249** | **0.3808** | **0.1745** *(+%59)* | **0.3649** | **0.0642** *(+%35)* | 0.6573 |

### 2. Aşama 2 — Alan Kayması (Domain Shift) ve `TopoGNNEnsemble` (5× GATv2, 80 Plan/Stil)

| Alan / Stil | GNN Eğitimi | Sabit CNN Macro F1 | Sabit CNN Wall F1 | Sabit CNN Door F1 | TVR (GNN Önce → Sonra) | Kapalı Oda (Önce → Sonra) | Ort. Kenar Entropisi $U$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`digital_D0` (CubiCasa5K)** | Görüldü | **0.5163** | **0.3035** | **0.1701** | `0.6466 → 0.7279` **(+0.081)** | `0.34 → 0.69` **(2×)** | 0.4841 |
| `style_b_double_pencil` | Görüldü | 0.4162 | 0.2212 | 0.0765 | `0.5759 → 0.5679` | `0.14 → 0.23` **(+%64)** | 0.2810 |
| `style_c_grid_notebook` | **Görülmedi** | 0.4218 | 0.2954 | 0.0645 | `0.4900 → 0.5177` **(+0.028)** | `0.00 → 0.01` | **0.5120** |
| `style_a_single_pen` | Görüldü | 0.3265 | 0.0738 | **0.0051** | `0.4058 → 0.3651` | `0.00 → 0.03` | 0.2018 |
| `style_d_rough_marker` | **Görülmedi** | 0.3319 | 0.0843 | **0.0013** | `0.4790 → 0.4398` | `0.01 → 0.09` | 0.2550 |

- **Temel Çıkarım:** Dijital planlarla eğitilen sabit model, kapı ve çizgi konvansiyonu değişen el çizimlerinde (`style_a`, `style_d`) kapılarda `%97–%99`, duvarlarda `4×` çöküş yaşamaktadır. `TopoGNNEnsemble` yeterli aday duvar bulunan `D_0`'da `TVR`'yi `+8.14` puan ve kapalı oda sayısını `2×` artırırken, ağır görsel kaymada tek başına yeterli olmamakta; bu bulgu **Aşama 3–4'teki Frozen Backbone + CNN Adapter + GNN + DER++ Continual Learning** mimarisini doğrudan deneysel olarak gerekçelendirmektedir.

---

## Proje Dizin Yapısı

```text
Sketch2Model/
├── ai_engine/
│   ├── schemas.py                      # PlanGraph, TopologyReport & metrik Pydantic v2 şemaları
│   ├── preprocessing.py                # OpenCV perspektif deskew (parlaklık polarite korumalı) & CLAHE
│   ├── vectorizer.py                   # İskeletleştirme, RDP, doğrusal duvar birleştirme (collinear merge)
│   ├── topology.py                     # Shapely düzlemsel oda çıkarımı, TVR & yapısal etki skoru T(i)
│   ├── metrics.py                      # Seg/Graph F1, Learning Gain, Forgetting Rate, ResourceMonitor
│   ├── visualize.py                    # 2B PlanGraph + topoloji ihlali görsel bindirme
│   ├── cli.py                          # Yerel CPU komut satırı aracı (preprocess / parse-svg)
│   ├── data/
│   │   ├── cubicasa_parser.py          # Saf Python CubiCasa5K SVG ayrıştırıcı (nested Door/Threshold)
│   │   ├── sketch_styles.py            # 4 deterministik sentetik el çizimi stili (D_syn)
│   │   └── real_sketch_manifest.py     # Gerçek el çizimi benchmark manifesti (D_real)
│   ├── graph/
│   │   └── candidate_builder.py        # Over-complete gap-bridge aday grafı, GT maske süpervizyonu & refiner
│   ├── models/
│   │   ├── baseline_net.py             # ConvNeXt-Tiny + HighRes Skip + BottleneckAdapter2d (BatchNorm'suz)
│   │   └── topo_gnn.py                 # Saf PyTorch GATv2 & 5 üyeli Deep Ensemble belirsizlik modeli
│   └── learning/
│       ├── query_strategies.py         # 6 sorgu stratejisi (Fixed, Random, Uncertainty, BADGE, Topo, TopoFeedback)
│       ├── replay_buffer.py            # Stil-dengeli DER++ Experience Replay bellek tamponu
│       ├── continual_trainer.py        # Masked BCE + DER++ GNN & Frozen-Backbone CNN Adapter güncelleyici
│       └── acl_benchmark.py            # İzole, çok-tohumlu simüle Oracle ACL benchmark motoru
├── assets/                             # Kapak görseli, mimari diyagram ve 4 stil önizlemesi
├── docs/
│   ├── 01_proje_analizi_ve_gereksinimler.md
│   ├── 02_ilerleme_ve_deney_raporu.md  # Makale taslak kaynağı & zorunlu iterasyon günlüğü
│   ├── stage1_baseline/                # Koşu 1 (600 plan) metrikleri ve görselleri
│   ├── stage1_baseline_run2/           # Koşu 2 Final (4.200 plan) metrikleri ve görselleri
│   └── stage2_gnn/                     # Aşama 2 Domain Shift & GNN sonuçları
├── notebooks/
│   ├── stage1_colab_cubicasa_baseline.ipynb
│   ├── stage2_colab_gnn_and_styles.ipynb
│   └── stage3_4_colab_acl_topofeedback.ipynb
├── tests/                              # Yerel CPU birim testleri (16/16 geçiyor)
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

### 2. Birim Testlerini Çalıştır (`16 / 16` Yerel CPU Doğrulama)

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 3. Yerel CLI Kullanımı (Ön İşleme ve SVG Topoloji Denetimi)

```powershell
# Eğik/gölgeli kâğıt fotoğrafını düzelt ve 512x512 normalize et
.\.venv\Scripts\python.exe -m ai_engine.cli preprocess --image path/to/sketch.jpg --output-dir outputs/pre

# CubiCasa5K model.svg dosyasını PlanGraph JSON + topoloji raporuna dönüştür
.\.venv\Scripts\python.exe -m ai_engine.cli parse-svg --svg path/to/model.svg --output-dir outputs/svg_audit
```

### 4. Google Colab GPU Deney Defterleri (T4 / L4)

| Aşama | Colab Defteri | Ürettiği Çıktılar |
| :---: | :--- | :--- |
| **Aşama 1** | [`notebooks/stage1_colab_cubicasa_baseline.ipynb`](notebooks/stage1_colab_cubicasa_baseline.ipynb) | `stage1_baseline_best.pt`, `stage1_baseline_metrics.json`, `loss_curve.png` |
| **Aşama 2** | [`notebooks/stage2_colab_gnn_and_styles.ipynb`](notebooks/stage2_colab_gnn_and_styles.ipynb) | `stage2_gnn_ensemble.pt`, `stage2_metrics.json`, 4-stil & GNN görselleri |
| **Aşama 3 & 4** | [`notebooks/stage3_4_colab_acl_topofeedback.ipynb`](notebooks/stage3_4_colab_acl_topofeedback.ipynb) | 6 yöntem × 4 bütçe × 3 seed sonuçları, `DER++` Forgetting & $U/T/R$ ablasyonu, CNN Adapter kurtarım eğrileri |

---

## Geliştirme Yol Haritası

| Aşama | Kapsam | Durum |
| :--- | :--- | :---: |
| **Aşama 0** | Proje Analizi, Literatür Çerçevesi, Mimari Kararlar & Raporlama Altyapısı | Tamamlandı |
| **Aşama 1** | OpenCV Ön İşleme + Tam CubiCasa5K Baseline (`ConvNeXt + HighResSkip`) & Vektörleştirme | Tamamlandı |
| **Aşama 2** | 4 Stilli Sentetik El Çizimi Benchmark'ı ($D_{\text{syn}}$) & 5× `TopoGATv2` GNN Rafinasyonu | Tamamlandı |
| **Aşama 3 & 4** | Active Continual Learning (`DER++` + `Adapter` + `GNN`) & `TopoFeedback` 6-Yöntem Deneyleri | Kod Hazır *(Colab GPU Koşusu Sırada)* |
| **Aşama 5** | Web 2B Düzeltme + 3B Three.js Prototipi (`FastAPI` + `Next.js`) & Gerçek Kullanıcı Testi ($D_{\text{real}}$) | Planlandı |
| **Aşama 6** | Mobil İstemci (`Flutter`) & Akademik Makale Derlemesi | Planlandı |

---

## Dokümantasyon

- **[Proje Analizi ve Gereksinim Dokümanı](docs/01_proje_analizi_ve_gereksinimler.md)** — Araştırma sorusu, doğrulanmış literatür karşılaştırması, mimari kararlar ve değerlendirme protokolü.
- **[İlerleme, Deney ve Sonuç Raporu](docs/02_ilerleme_ve_deney_raporu.md)** — Makale taslak kaynağı, gerçek nicel deney tabloları ve kronolojik teknik sorun / iterasyon günlüğü.
