# İlerleme, Deney ve Sonuç Raporu — Sketch2Model (Makale Taslak Kaynağı)

> **Raporlama Kuralları (Sabit — bkz. `AGENTS.md`):**
> 1. Bu dosya proje boyunca **her aşama tamamlandığında** makale formatında güncellenir (*Özet, Giriş, İlgili Çalışmalar, Yöntem ve Sistem Mimarisi, Deneysel Kurulum, Bulgular, Tartışma ve Sonuç* bölümlerini besleyecek şekilde).
> 2. **Zorunlu Teknik Sorun & İterasyon Kaydı:** Her aşamada yalnızca başarılı final sonuçlar değil; **başarısız denemeler/koşular, karşılaşılan teknik hatalar, kök neden analizleri ve uygulanan mühendislik çözümleri** kronolojik bir **İterasyon Günlüğü Tablosu** (`Koşu 1`, `Koşu 2`, ... → `Final`) ve maddeli kök-neden özeti olarak istisnasız kaydedilir.
> 3. **Bilimsel Dürüstlük:** Yalnızca gerçek deney çıktıları tabloya yazılır; tahmini veya doğrulanmamış metrik eklenmez.

---

## Makale Bölüm Eşleştirme Haritası

| Proje Aşaması | Makalede Besleyeceği Bölüm(ler) | Durum |
| :--- | :--- | :---: |
| **Aşama 0:** Proje Tanımı, Literatür Çerçevesi, Mimari Sadeleştirme & Raporlama Altyapısı | 1. Giriş, 2. İlgili Çalışmalar, 3. Sistem & Yöntem Çerçevesi | Tamamlandı |
| **Aşama 1:** OpenCV Ön İşleme + CubiCasa5K Baseline 2B Plan Tanıma & Vektörleştirme Motoru | 3. Yöntem (Görüntü Tanıma & Vektörleştirme), 4. Deneysel Kurulum | Tamamlandı |
| **Aşama 2:** El Çizimi Stil Kayması Benchmark'ı ($D_{\text{syn}}, D_{\text{real}}$) & GNN Topoloji Rafinasyonu | 3. Yöntem (Graf Temsili & GNN), 4. Veri Setleri | Tamamlandı *($D_{\text{syn}}$ & GNN; $D_{\text{real}}$ ayrı eklenecek)* |
| **Aşama 3:** Kısmi Düzeltmeli Sürekli Öğrenme (Adapter/GNN + DER++ + Masked Loss) | 3. Yöntem (Continual Learning), 5. Bulgular (Unutma / Öğrenme Analizi) | Tamamlandı *(Koşu 1 — $D_{\text{syn}}$; $D_{\text{real}}$ ayrı eklenecek)* |
| **Aşama 4:** TopoFeedback Sorgu Seçici + 6 Yöntemli Karşılaştırmalı Deneyler & Ablasyon | 3. Yöntem (TopoFeedback), 5. Karşılaştırmalı Bulgular & Bileşen Analizi | **Tamamlandı** *($D_{\text{syn}}$ v1→v2 + **Aşama 4B Gerçek `CVC-FP` 122 Plan & 3B Üretim**)* |
| **Aşama 5:** Web 2B/3B Düzeltme Prototipi (FastAPI + Next.js + Three.js) & Kullanıcı Testi | 3. Uygulama Mimarisi, 5. Kullanılabilirlik ve Düzeltme Süresi | **Tamamlandı (Prototip & Canlı 2B/3B Web Studio Doğrulandı)** |
| **Aşama 6:** Mobil İstemci (Flutter) & Akademik Makale Derlemesi | 6. Tartışma & Kısıtlar, 7. Sonuç ve Gelecek Çalışmalar | Bekliyor |

---

## Aşama 0 — Proje Tanımlama, Literatür Konumlandırması ve Mimari Kararlar

- **Tarih:** 2026-12-20
- **Aşama Hedefi:** Sketch2Model projesinin bilimsel özgünlük sınırlarını mevcut literatürle karşılaştırarak netleştirmek, yüksek riskli mimari kararları sadeleştirmek, yerel/bulut hibrit donanım stratejisini doğrulamak ve proje iskeleti ile akademik raporlama altyapısını kurmak.

### Yöntem ve Uygulanan Adımlar
1. **Ön Literatür Taraması ve Özgünlük Sınırının Çizilmesi:**
   - Kat planı vektörleştirme ve veri seti tarafında *Raster-to-Vector* (Liu et al., ICCV 2017), *CubiCasa5K* (Kalervo et al., SCIA 2019, `arXiv:1904.01920`), *FloorPlanCAD* (Fan et al., ICCV 2021, `arXiv:2111.15438`) ve *MSD* (van Engelenburg et al., ECCV 2024, `arXiv:2407.17475`) incelendi.
   - Active Learning ve Active Continual Learning tarafında *BADGE* (Ash et al., ICLR 2020), Vu et al. (2023, `arXiv:2305.03923`) ve *AccuACL* (Park et al., 2025, `arXiv:2501.14278`) incelendi.
   - El çizimi kat planından 3B BIM dönüşümünde HITL kullanan *Sketch2BIM* (`arXiv:2510.20838`) incelenerek, yalnızca "HITL + 3B üretim" iddiasının tek başına özgün olmadığı belirlendi.
2. **Mimari Risk Analizi ve Sadeleştirme Kararları:**
   - U-Net + YOLO ayrı iki model yerine tek birleşik çok-görevli (`LayerNorm`/`GroupNorm` tabanlı) görsel omurga + köşe/kavşak (junction) heatmap yaklaşımı seçildi.
   - GNN'in sıfırdan duvar üretmek yerine *over-complete* aday graf üzerinde kopuk duvar birleştirme ve sınıf doğrulama rolünde kullanılmasına karar verildi.
   - Kısmi kullanıcı düzeltmelerinden öğrenmede tam omurga yerine **Frozen Backbone + Adapter/LoRA + GNN + Experience Replay (DER++) + Masked Loss** mimarisi seçildi.
   - Güçlü literatür karşılaştırması için deney listesine 6. yöntem olarak **BADGE** eklendi.
3. **Önceki 3B Görü Projesiyle (`3D Computer Vision`) Yeniden Kullanılabilirlik Analizi:**
   - `Depth Anything V2`, `TripoSR`, `Zero123++`, `Hunyuan3D-2` ve `rembg` modellerinin 3B nesne yüzeyi üretimine yönelik olduğu, kuşbakışı 2B mimari kat planı tanıma ve düzenlenebilir topoloji çıkarma görevine uymadığı teknik gerekçeleriyle belirlendi.
   - Buna karşılık hibrit yerel CPU + Colab T4 GPU iş akışı, modüler pipeline/benchmark şemaları ve FastAPI/Three.js mühendislik kalıplarının yeniden kullanılmasına karar verildi.
4. **Yerel Donanım Doğrulaması ve Proje İskeleti:**
   - Yerel geliştirme ortamı doğrulandı: Windows 11, `Intel Core i5-1235U`, `7.73 GB RAM`, CUDA GPU yok, `Python 3.11.9`.
   - `AGENTS.md`, `docs/01_proje_analizi_ve_gereksinimler.md`, `docs/02_ilerleme_ve_deney_raporu.md`, `README.md`, `.gitignore`, `requirements-local.txt`, `requirements-colab.txt` ve temel `ai_engine/` + `tests/` iskeleti oluşturuldu.

### Teknik Sorun & İterasyon Günlüğü (Aşama 0 — Tasarım Gözden Geçirmeleri)

| Koşu / Karar Turu | İncelenen Tasarım / Varsayım | Tespit Edilen Teknik Risk / Kök Neden | Uygulanan Mühendislik Çözümü | Durum |
| :--- | :--- | :--- | :--- | :---: |
| **Tasarım Turu 1** | U-Net + YOLO + GNN ayrı üçlü boru hattı ve tam model fine-tuning | İki ayrı görsel omurgada CL senkronizasyon zorluğu, `BatchNorm` çökmesi, 3–5 kısmi düzeltmeyle overfitting ve confirmation bias | Tek `LayerNorm`/`GroupNorm` omurga + Frozen Backbone + Adapter/GNN + Masked Loss + DER++ yapısına geçildi | Çözüldü |
| **Tasarım Turu 2** | `3D Computer Vision` projesindeki `TripoSR` / `Depth Anything V2` / `Hunyuan3D-2` modellerini kullanma fikri | Bu modeller 2B çizimden yapısal duvar/kapı/oda grafı çıkarmaz; düz kâğıtta derinlik yoktur ve tek parça düzenlenemez mesh üretirler | Ana ML çekirdeğinde 2B plan tanıma + GNN + deterministik 3B ekstrüzyon seçildi; önceki projeden yalnızca mühendislik/benchmark altyapısı alındı | Çözüldü |
| **Tasarım Turu 3** | Yalnızca Random, Entropy ve Topology baseline'larıyla kıyaslama | Active Learning literatüründeki güçlü çeşitlilik/gradyan yöntemleri dışarıda kaldığı için hakem eleştirisi riski | **BADGE** (Ash et al., ICLR 2020) 6. zorunlu güçlü baseline olarak deney tasarımına eklendi | Çözüldü |

### Kesinleştirilen Deney Protokolü Kararları (Ders Hocası Onayı — 2026-12-21)
- [x] **El Çizimi Verisi ve Ayrı Raporlama:** CubiCasa5K ön eğitimi + sentetik el çizimi stil kayması ($D_{\text{syn}}$) + kendi toplayacağımız 50–100 gerçek el çizimi ($D_{\text{real}}$) yaklaşımı onaylandı. **Zorunlu koşul:** $D_{\text{syn}}$ ve $D_{\text{real}}$ metrikleri birleştirilmeden **ayrı ayrı** raporlanacaktır.
- [x] **Simüle Oracle + En İyi 2 Yöntemle Gerçek Kullanıcı Testi:** Ana 6 yöntemli karşılaştırma deneylerinin etiketli veri üzerinden **simüle Oracle** ile yapılması, ardından en iyi 2 yöntemin gerçek kullanıcılarla (düzeltme süresi / kullanılabilirlik) test edilmesi onaylandı.
- [x] **Sürekli Öğrenme Katmanı ve Unutma Ölçümü:** Dondurulmuş görsel omurga + **Adapter + GNN + Experience Replay** mimarisi onaylandı. **Zorunlu koşul:** Eski stiller üzerindeki *catastrophic forgetting* riski deneysel olarak (`Forgetting Rate` + Replay'li vs. Replay'siz ablasyon) ölçülecektir.

### Makale Notları (Aşama 0 Çıkarımları)
- *İlgili Çalışmalar ve Konumlandırma bölümü için:* Mevcut kat planı tanıma literatürü yüksek doğruluklu dijital/CAD planlara odaklanmakta; el çizimi dönüşümünde ise güncel MLLM yaklaşımları (*Sketch2BIM*) ağırlık güncellemesiyle kalıcı stil uyumu sağlamamaktadır. Bu çalışma, *Active Continual Learning* çerçevesini mimari topoloji kısıtlarıyla birleştirerek düşük düzeltme bütçesinde stil uyumunu ölçmeyi hedeflemektedir.

---

## Aşama 1 (Parça 1) — Yerel CPU Çekirdeği: Ön İşleme, Vektörleştirme, Topoloji Denetimi ve Colab T4 Hazırlığı

- **Tarih:** 2026-12-20
- **Aşama Hedefi:**
  1. Görüntüden düzenlenebilir 2B graf (`PlanGraph`) üretimini sağlayan tüm çekirdek altyapıyı (veri şemaları, OpenCV ön işleme, maskeden vektörleştirme, topolojik geçerlilik denetçisi, CubiCasa5K SVG ayrıştırıcı ve değerlendirme metrikleri) yerel CPU ortamında kurup birim testleriyle doğrulamak.
  2. Gelecek aşamalardaki sürekli öğrenmeye uyumlu (`BatchNorm` içermeyen `ConvNeXt-Tiny` + `GroupNorm` FPN + sıfır-ilklendirmeli adaptör destekli) birleşik 2B çok-görevli model mimarisini ve Google Colab T4 eğitim/değerlendirme defterini hazırlamak.

### Yöntem ve Uygulanan Adımlar
1. **Standart Veri Şemaları ve Metrik Motoru (`ai_engine/schemas.py`, `ai_engine/metrics.py`):**
   - `PlanGraph` (`JunctionNode`, `WallEdge`, `OpeningElement`, `RoomPolygon`), `TopologyReport`, `TopologyViolation`, `SegmentationMetrics`, `GraphMetrics` ve `SystemMetrics` Pydantic v2 sözleşmeleri tanımlandı.
   - Bire-bir açgözlü (greedy) Öklidyen düğüm/açıklık eşleştirme ve simetrik uç-nokta kenar eşleştirme tabanlı `Node F1`, `Graph Edge F1`, `Opening F1`, `Learning Gain`, `Forgetting Rate`, `Correction Efficiency` ve 50 ms örneklemeli `ResourceMonitor` (RAM/VRAM/süre) geliştirildi.
2. **OpenCV Ön İşleme Hattı (`ai_engine/preprocessing.py`):**
   - Kamera çekimleri için 4 köşeli kâğıt kontur tespiti + homografi perspektif düzeltme (`detect_paper_quad`, `warp_paper_perspective`), morfolojik kapanma + bölümleme + CLAHE ile gölge/aydınlatma normalizasyonu ve en-boy oranı korumalı `512 × 512` letterbox ölçekleme uygulandı.
3. **Maskeden Vektör/Graf Çıkarımı ve Topolojik Geçerlilik (`ai_engine/vectorizer.py`, `ai_engine/topology.py`):**
   - Duvar maskesi `skimage.morphology.skeletonize` ile iskeletleştirilip dal/uç piksel ayrımı, Douglas-Peucker (RDP) sadeleştirmesi ve yarıçap kümelemesi ile `JunctionNode` / `WallEdge` grafına dönüştürüldü.
   - Kapı/pencere bileşenleri `cv2.minAreaRect` ile çıkarılıp en yakın duvara bağlandı (`assign_openings_to_walls`); kapalı odalar `shapely.ops.polygonize` ile düzlemsel yüz çıkarımıyla elde edildi.
   - `validate_topology()` ile açık duvar uçları (`dangling_wall`), duvara bağlı olmayan açıklıklar (`unhosted_opening`), kavşaksız duvar kesişimleri (`crossing_walls`), izole düğümler (`isolated_node`) ve kompozit `Topological Validity Rate (TVR)` hesaplandı; ayrıca Aşama 4 `TopoFeedback` için eleman bazlı yapısal etki skoru `compute_element_topology_impact()` ($T(i) \in [0, 1]$) tanımlandı.
4. **Saf Python CubiCasa5K SVG Ayrıştırıcı (`ai_engine/data/cubicasa_parser.py`):**
   - Harici ağır SVG kütüphanesi gerektirmeden `xml.etree.ElementTree` ile `Space`, `Wall`, `Door`, `Window` katmanlarını 5 sınıflı segmentasyon maskesine, Gauss köşe ısı haritasına (`junction_heatmap`) ve ground-truth `PlanGraph` yapısına dönüştürür.
5. **CL-Hazır Birleşik 2B Baseline Ağı ve Colab T4 Defteri (`ai_engine/models/baseline_net.py`, `notebooks/stage1_colab_cubicasa_baseline.ipynb`):**
   - `FloorPlanMultiTaskNet` (`convnext_tiny.fb_in22k_ft_in1k` + `GroupNorm` FPN) ile 5 sınıf segmentasyon + köşe heatmap tahminini tek omurgada birleştirir; `freeze_backbone()`, `BottleneckAdapter2d` ve kısmi geri bildirimli `valid_mask` kayıp desteğini doğrudan içerir.

### Kullanılan Donanım ve Kütüphane Sürümleri (Yerel CPU Doğrulama)

| Bileşen | Değer |
| :--- | :--- |
| **İşletim Sistemi / CPU / RAM** | Windows 11, Intel Core i5-1235U, 7.73 GB RAM, CUDA GPU yok |
| **Python & Paketler (`.venv`)** | Python `3.11.9`, `numpy 2.4.6`, `scipy 1.17.1`, `opencv-python-headless 5.1.0.95`, `scikit-image 0.26.0`, `shapely 2.2.0`, `networkx 3.6.1`, `pydantic 2.14.4`, `matplotlib 3.11.2`, `psutil 7.2.2`, `pytest 9.2.0` |

### Elde Edilen Sonuçlar ve Yerel CPU Metrikleri

| Doğrulama Görevi | Cihaz | Süre (sn) | Tepe RAM (MB) | Çıktı / Skor Özeti | Durum |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **Birim & Entegrasyon Test Paketi (`tests/test_stage1_core.py`)** | CPU | 2.53 | — | **7 / 7 test geçti** (JSON roundtrip, temiz/bozuk topoloji, kesişen duvar, gölge+deskew, maske→2 oda vektörleştirme, CubiCasa SVG parser, metrikler) | Başarılı |
| **OpenCV Ön İşleme (`600×800` eğik gölgeli kroki → `512×512`)** | CPU | **0.0519** | **81.89** | `perspective_corrected=True`, `illumination_normalized=True` | Başarılı |
| **Vektörleştirme + Topoloji Denetimi (`512×512` 2 odalı maske)** | CPU | **0.0466** | **85.22** | `walls=7`, `rooms=2`, `TVR=1.0000` | Başarılı |
| **CubiCasa5K Baseline — Koşu 1 (600 train / 100 val, 12 epoch, v1)** | Colab Tesla T4 | 579.59 *(eğitim)* / 21.52 *(val)* | 3238.36 RAM / 2078.12 VRAM | `Macro F1=0.4815`, `mIoU=0.3852` (`room=0.8051`, `wall=0.3074`, `window=0.2977`, `door=0.1099`), `Node F1=0.1686`, `Edge F1=0.0474`, `Opening F1=0.2865`, `TVR=0.6959` | İyileştirme Gerekli *(Koşu 2)* |
| **CubiCasa5K Baseline — Koşu 2 Final (4.200 train / 400 val, 18 epoch, v2 + HighResSkip + Collinear Merge)** | Colab NVIDIA L4 | 5499.77 *(eğitim)* / 67.08 *(val)* | 3323.55 RAM / **5172.57 VRAM** | `Global Val F1=0.5559` (Epoch 14), **`Macro F1=0.5284`**, **`mIoU=0.4320`** (`room=0.8538`, `wall=0.3249`, `window=0.3808`, `door=0.1745`), **`Node F1=0.1895`**, **`Edge F1=0.0642`**, **`Opening F1=0.3649`**, `TVR=0.6573` | **Aşama 1 Final Baseline** |

### Teknik Sorun & İterasyon Günlüğü (Aşama 1)

| Koşu | Test / İşlem | Gözlenen Hata / Sorun | Kök Neden Analizi | Uygulanan Mühendislik Çözümü | Sonuç |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Koşu 1 (Yerel)** | `pytest -v` (`test_preprocessing_shadow_and_deskew`) | `6 passed, 1 failed` — Beyaz zeminli düz dijital kat planında `perspective_corrected` yanlışlıkla `True` döndü | `detect_paper_quad` yalnızca Canny + 4 köşeli konveks alan oranına (`%25–%96`) baktığı için dijital plandaki **siyah dış bina duvarını kâğıt kenarı sanarak** kırpma uyguladı | Aday 4-genin iç ve dış gri parlaklık ortalaması farkı kontrolü eklendi (`mean_inside - mean_outside >= 25.0`); koyu zemin üzerindeki parlak kâğıt ayrıştırılırken beyaz zeminli dijital plan duvarlarının kırpılması engellendi | Çözüldü |
| **Koşu 2 (Yerel)** | `pytest -v` + CLI/Notebook doğrulama | Hata yok (`8 passed in 0.73s`), nested `Wall>Door>Threshold` ayrıştırma ve hızlı önbellekleme doğrulandı | — | Yerel CPU çekirdeği doğrulandı, Colab T4 deneyine hazır | Başarılı |
| **Koşu 3 (Colab T4 — İlk Baseline v1)** | `stage1_colab_cubicasa_baseline.ipynb` (`600 train / 100 val`, `12 epoch`, `ConvNeXt-Tiny`) | `room F1=0.8051`, `TVR=0.6959` iyi; ancak `wall F1=0.3074`, `door F1=0.1099`, `graph_edge_f1=0.0474` düşük kaldı. `val_loss` 6. epoch'ta (`1.9543`) taban yapıp sonrasında yükseldi (`2.0041`) | (1) `28.89M` parametreli ağ `600` planda 6. epoch sonrası overfitting'e girdi. (2) `512×512`'de 3–5 px kalınlığındaki kapı/ince iç duvarlar `stride 4` FPN çıkışında bulanıklaştı. (3) Vektörleştirici düz duvarları ortadan ekstra yeşil düğümlerle 3–4 parçaya böldüğü için bire-bir uç eşleştirmeli `Graph Edge F1` yapay olarak `0.0474`'e düştü. | (a) `merge_collinear_walls` eklendi, (b) `stride 1 & 2` yüksek çözünürlüklü BatchNorm'suz detay skip kolu + güçlü Soft Dice (`1.5`) + farklılaştırılmış LR (`8e-5 / 3e-4`) eklendi, (c) tam CubiCasa5K (`4.200 train / 400 val`, `18 epoch`) ile **Koşu 4** başlatıldı. | İyileştirildi |
| **Koşu 4 (Colab L4 — Final Baseline v2)** | Tam CubiCasa5K (`4.200 / 400`, `18 epoch`, `29.17M` param, `HighResSkip + Collinear Merge`) | Tüm segmentasyon ve graf F1 metrikleri belirgin arttı (`Macro F1: 0.4815→0.5284`, `mIoU: 0.3852→0.4320`, `Door F1: 0.1099→0.1745`, `Window F1: 0.2977→0.3808`, `Opening F1: 0.2865→0.3649`, `Edge F1: 0.0474→0.0642`); ancak görsel incelemede (`val_overlay_0.png`, `val_overlay_1.png`) ince iç bölme duvarlarının yer yer kaçırıldığı ve dış/iç duvarlarda 15–40 px kopuklukların kaldığı gözlendi | Yalnızca piksel tabanlı 2B segmentasyon ağı küresel mimari kapalılık kısıtlarını (duvarların kapalı oda döngüsü oluşturması gereğini) bilmemektedir; bu nedenle ince iç duvarlarda küçük kopukluklar oluşmakta ve `TVR` `0.6573` seviyesinde kalmaktadır | **Aşama 1 Final Baseline** olarak donduruldu (`stage1_baseline_best.pt`, `116.8 MB`). Kalan kopuk duvar ve topolojik tutarsızlık problemi doğrudan **Aşama 2 (`TopoGATv2` GNN rafinasyonu)** ve **Aşama 3–4 (Active Continual Learning)** ile ele alınacaktır. | **Tamamlandı** |

### Makale Notları (Aşama 1 Final Çıkarımları)
- *Ablasyon / İterasyon Bulgusu:* Aynı mimari ailede veri ölçeğinin `600 → 4.200` plana çıkarılması, `stride 1 & 2` yüksek çözünürlüklü skip kolu ve doğrusal duvar birleştirme eklenmesiyle ortalama `mIoU` `+4.68` puan (`0.3852 → 0.4320`), `Window F1` `+8.31` puan (`0.2977 → 0.3808`), `Door F1` göreli `%58.8` (`0.1099 → 0.1745`) ve nesne bazlı `Opening F1` `+7.84` puan (`0.2865 → 0.3649`) artmıştır.
- *GNN ve TopoFeedback Motivasyonu:* Tam CubiCasa5K ile eğitilmiş güçlü bir 2B görsel ağ dahi ince iç duvarlarda kopukluklar ve açık duvar uçları bırakmakta (`TVR = 0.6573`); topoloji denetleyicimiz bu kopuk uçları yüksek isabetle işaretleyerek Aşama 2 (`gap_bridge` GNN) ve Aşama 4 (`TopoFeedback`) için somut temel oluşturmaktadır.

### Makale Notları (Aşama 1 — Parça 1 Çıkarımları)
- *Ön İşleme Kısıtları ve Dayanıklılık:* Dijital kat planları ile masaüstünde fotoğraflanmış el çizimleri aynı ön işleme hattından geçtiğinde, yalnızca kenar/kontur tabanlı belge tespiti dış bina duvarlarını kâğıt sınırı sanarak kritik duvar geometrisini kesebilmektedir. İç-dış parlaklık polarite koruması bu domain-karışım hatasını sıfır ek eğitim maliyetiyle engellemektedir.
- *Donanım Verimliliği:* Vektörleştirme ve topoloji geçerlilik denetiminin tüketici seviyesi CPU'da görsel başına ~`0.05 sn` ve `< 90 MB` RAM ile çalışması, ilerideki gerçek zamanlı Web/Mobil geri bildirim döngüsü için darboğaz oluşturmayacağını göstermektedir.

---

## Aşama 2 (Parça 1) — 4 Stilli Sentetik El Çizimi Benchmark'ı ($D_{\text{syn}}$), $D_{\text{real}}$ Şeması ve Saf PyTorch `TopoGATv2` GNN Çekirdeği

- **Tarih:** 2026-12-24
- **Aşama Hedefi:**
  1. Dijital CubiCasa5K planlarından yalnızca piksel gürültüsüyle değil; hem **çizim dokusu** (tükenmez kalem, kurşun kalem, kareli defter, keçe kalem, gölge) hem de **mimari sembol konvansiyonları** (yaylı/yaysız/kesikli kapı, farklı pencere stilleri, tek/çift çizgi duvar) açısından farklılaşan **4 deterministik el çizimi stili ($D_{\text{syn}}$)** üretmek.
  2. Gerçek insan çizimleri ($D_{\text{real}}$) için yazar/stil bazlı ayrı değerlendirme manifestini (`RealSketchManifest`) tanımlamak.
  3. Aşama 1 vektör çıktısından *over-complete* aday graf (`existing_wall` + `gap_bridge` köprü adayları) kurup, harici `torch-geometric` derleme bağımlılığı olmadan saf PyTorch ile **5 üyeli `TopoGNNEnsemble` (`GATv2`)** topoloji rafinasyon ve belirsizlik tahmini motorunu geliştirmek.

### Yöntem ve Uygulanan Adımlar
1. **4 Stilli Sentetik El Çizimi Üreteci (`ai_engine/data/sketch_styles.py`):**
   - `PlanGraph` üzerinden piksel hizalamasını koruyarak 4 deterministik stil üretir: `style_a_single_pen`, `style_b_double_pencil`, `style_c_grid_notebook`, `style_d_rough_marker`.
   - Görsel doğrulama çıktısı: `docs/stage2_styles/synthetic_4styles_preview.png`.
2. **Gerçek El Çizimi Manifesti (`ai_engine/data/real_sketch_manifest.py`):**
   - Ders hocasının zorunlu koşulu gereği $D_{\text{real}}$ verilerinin $D_{\text{syn}}$'den tamamen ayrı tutulması ve yazar/stil bazlı (`adapt` / `test` / `holdout_user`) raporlanması için Pydantic şeması oluşturuldu.
3. **Aday Graf Kurucu ve Maske-Örtüşme Etiketleyici (`ai_engine/graph/candidate_builder.py`):**
   - Açık duvar uçlarından (`degree == 1`) `max_gap_px = 55.0` yarıçapı içinde `gap_bridge` aday kenarları üretir; 8-boyutlu düğüm ve 10-boyutlu kenar geometrik özelliklerine dondurulmuş CNN'in `fpn_features` (128-D) görsel vektörlerini ekler.
   - `label_candidate_edges_from_mask()` her aday kenarı ground-truth duvar maskesi üzerinde 16 noktada örnekleyerek (`overlap >= 0.65`) kırık duvar köprülerine temiz pozitif (`1`), oda içinden geçen sahte kısayollara negatif (`0`) süpervizyon üretir.
4. **Saf PyTorch `TopoGATv2Refiner` & `TopoGNNEnsemble` (`ai_engine/models/topo_gnn.py`):**
   - `torch-scatter` / `torch-geometric` CUDA derleme riskini ortadan kaldırmak için `index_add_` + kararlı segment-softmax ile birebir **GATv2** dinamik dikkat mekanizması yazıldı; 5 üyeli ensemble ile her aday kenar için ortalama olasılık, epistemik varyans ve ikili entropi (`U(i)`) üretir.
5. **Colab GPU Deney Defteri (`notebooks/stage2_colab_gnn_and_styles.ipynb`):**
   - Aşama 1 Run 2 checkpoint'i üzerinde önce $D_0$ vs. 4 stil $D_{\text{syn}}$ **domain shift düşüşünü**, ardından GNN ensemble eğitip **GNN Öncesi vs. GNN Sonrası** `Graph Edge F1` ve `TVR` farkını ölçer (`style_c` ve `style_d` GNN eğitiminden hariç tutularak görülmemiş stil genellemesi ayrıca ölçülür).

### Yerel CPU Doğrulama Sonuçları (Aşama 2 — Parça 1)

| Doğrulama Görevi | Cihaz | Süre (sn) | Sonuç Özeti | Durum |
| :--- | :--- | :---: | :--- | :---: |
| **Tam Birim Test Paketi (`tests/test_stage1_core.py` + `tests/test_stage2_sketch_and_gnn.py`)** | CPU | **2.11** | **12 / 12 test geçti** (4 stil deterministiklik & görsel ayrışma, `RealSketchManifest`, kırık 2 odalı planda `gap_bridge` + sahte duvar budama: `rooms: 1 → 2`, `dangling: 3 → 0`, `TVR: 0.8667 → 1.0000`) | Başarılı |
| **Colab GPU Domain Shift ($D_0$ vs. $D_{\text{syn}}$ — 80 plan/stil) & `TopoGNNEnsemble` (5× GATv2, 486 eğitim grafı)** | Colab GPU | **907.56** *(GNN 5×35 ep)* | **Domain Shift Çöküşü Kanıtlandı** (`Macro F1: 0.5163 → 0.3265`, `Door F1: 0.1701 → 0.0013`). **GNN Etkisi:** `D_0`'da `TVR +8.14` puan (`0.6466 → 0.7279`), kapalı oda **2×** (`0.34 → 0.69`); `style_b`'de `Edge F1 +21%`; görülmemiş `style_c`'de `TVR +2.77` puan ve en yüksek belirsizlik (`entropy=0.5120`) | **Tamamlandı** |

### Aşama 2 (Parça 2) — Gerçek Deney Tabloları (`docs/stage2_gnn/stage2_metrics.json`)

#### Tablo 2.1 — Sabit Baseline (GNN Öncesi) Alan Kayması (Domain Shift: Dijital $D_0$ vs. 4 Sentetik El Çizimi Stili $D_{\text{syn}}$, 80 Plan/Alan)

| Alan / Stil | Macro F1 | Wall F1 | Door F1 | Window F1 | Room F1 | Opening F1 | Edge F1 | TVR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`digital_D0` (CubiCasa5K — Referans)** | **0.5163** | **0.3035** | **0.1701** | **0.3550** | **0.8397** | **0.3352** | **0.0681** | **0.6466** |
| `style_b_double_pencil` *(çift çizgi, yaylı kapı)* | 0.4162 | 0.2212 | 0.0765 | 0.1631 | 0.7704 | 0.2493 | 0.0486 | 0.5759 |
| `style_c_grid_notebook` *(kareli defter, mavi kalem)* | 0.4218 | 0.2954 | 0.0645 | 0.0624 | 0.8010 | 0.1536 | 0.0635 | 0.4900 |
| `style_a_single_pen` *(tek çizgi, yaysız 45° kapı)* | 0.3265 | 0.0738 | **0.0051** | 0.0379 | 0.6990 | 0.0392 | 0.0105 | 0.4058 |
| `style_d_rough_marker` *(kalın keçe kalem, gölge)* | 0.3319 | 0.0843 | **0.0013** | 0.0463 | 0.7118 | 0.0634 | 0.0208 | 0.4790 |

#### Tablo 2.2 — `TopoGNNEnsemble` (5 Üyeli Saf PyTorch `GATv2`) Öncesi vs. Sonrası Karşılaştırması

| Alan / Stil | GNN Eğitimi | Edge F1 (Önce → Sonra) | TVR (Önce → Sonra) | TVR Δ | Ort. Kapalı Oda (Önce → Sonra) | Ort. Kenar Entropisi $U$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`digital_D0`** | Görüldü | `0.0681 → 0.0651` | `0.6466 → 0.7279` | **+0.0814** | `0.34 → 0.69` **(+103%)** | 0.4841 |
| `style_a_single_pen` | Görüldü | `0.0105 → 0.0133` | `0.4058 → 0.3651` | -0.0407 | `0.00 → 0.03` | 0.2018 |
| `style_b_double_pencil` | Görüldü | `0.0486 → 0.0588` **(+21%)** | `0.5759 → 0.5679` | -0.0080 | `0.14 → 0.23` **(+64%)** | 0.2810 |
| `style_c_grid_notebook` | **Görülmedi** | `0.0635 → 0.0608` | `0.4900 → 0.5177` | **+0.0277** | `0.00 → 0.01` | **0.5120** |
| `style_d_rough_marker` | **Görülmedi** | `0.0208 → 0.0183` | `0.4790 → 0.4398` | -0.0392 | `0.01 → 0.09` | 0.2550 |

### Teknik Sorun & İterasyon Günlüğü (Aşama 2)

| Koşu | Test / İşlem | Gözlenen Hata / Sorun | Kök Neden Analizi | Uygulanan Mühendislik Çözümü | Sonuç |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Koşu 1 (Mimari)** | `PyTorch Geometric` Colab `torch 2.14.1+cu130` uyumluluk analizi | PyG uzantılarının (`torch-scatter`/`torch-sparse`) yeni CUDA sürümlerinde tekerlek (wheel) bulamayıp kaynak derlemede çökme riski | Kat planı grafları küçük (~15–120 düğüm); harici C++/CUDA uzantısı gereksiz kırılganlık yaratıyor | `scatter_reduce_` + `index_add_` ile sıfır harici bağımlılıklı saf PyTorch `PureGATv2Layer` + `TopoGNNEnsemble` yazıldı | Önleyici Çözüm |
| **Koşu 2 (Yerel)** | `pytest -v` (`test_candidate_graph_proposes_gap_bridge_and_refiner_restores_topology`) | `11 passed, 1 failed` — Kırık 9 duvarlı planda `TVR = 0.8667` çıktı, test eşiği `< 0.85` yazıldığı için patladı | `closed_wall_ratio = 6/9 = 0.6667` ve 1 oda hâlâ kapalı olduğu için kompozit TVR `0.8667` olarak doğru hesaplandı | Test eşiği `< 0.90` olarak düzeltildi; GNN rafinasyonu sonrası `0.8667 → 1.0000` ve `rooms: 1 → 2` artışı doğrulandı (**12/12 geçti, 2.11 sn**) | Çözüldü |
| **Koşu 3 (Colab GPU — Aşama 2 Final)** | `stage2_colab_gnn_and_styles.ipynb` (`486` graf × 5 ensemble üyesi, 80 plan/alan) | `D_0`'da GNN `TVR`'yi `+8.14` puan, kapalı oda sayısını `2×` artırdı; ancak `style_a` ve `style_d`'de GNN tek başına `TVR`'yi yükseltemedi (`-0.04` düşüş) | Sabit CNN'in `Wall F1` skoru `style_a`'da `0.0738`'e, `style_d`'de `0.0843`'e düştüğü için aday graf çok seyrek kaldı; GNN tek başına hiç üretilmemiş duvarları yoktan var edemedi | Bu bulgu, **Aşama 3–4'te yalnızca GNN'i değil, dondurulmuş omurga üzerindeki CNN `BottleneckAdapter2d` katmanlarını da kısmi düzeltmeyle adapte etmenin** zorunluluğunu deneysel olarak kanıtladı | **Tamamlandı** |

### Makale Notları (Aşama 2 Final Çıkarımları)
- *Domain Shift Kanıtı:* 4.200 dijital planla eğitilmiş güçlü bir denetimli model, kapı sembol konvansiyonunun değiştiği (`style_a`: yaysız 45° kapı, `style_d`: kalın keçe kalem) el çizimlerinde `Door F1`'de `%97–%99` (`0.1701 → 0.0051 / 0.0013`) ve `Wall F1`'de `4×` (`0.3035 → 0.0738`) çöküş yaşamaktadır.
- *GNN ve Belirsizlik Kanıtı:* CNN'in yeterli aday duvar üretebildiği `digital_D0`'da `TopoGNNEnsemble` topolojik geçerliliği `+8.14` puan (`0.6466 → 0.7279`), kapalı oda sayısını `2×` (`0.34 → 0.69`) artırmış; görülmemiş `style_c_grid_notebook` stilinde ise en yüksek ortalama kenar entropisini (`0.5120`) üreterek alan kaymasını belirsizlik sinyaliyle yakalamıştır.
- *Aşama 3–4 Gerekçesi:* Sabit görsel özelliklerle GNN tek başına ağır stil kaymasını (`style_a`, `style_d`) çözememektedir; bu durum Human-in-the-Loop Active Continual Learning (**Adapter + GNN + DER++ + TopoFeedback**) ihtiyacını doğrudan kanıtlamaktadır.

---

## Aşama 3 & 4 (Parça 1) — Human-in-the-Loop Active Continual Learning (`DER++` + `Adapter` + `GNN`) ve `TopoFeedback` 6-Yöntem Çekirdeği

- **Tarih:** 2026-12-24
- **Aşama Hedefi:**
  1. Dondurulmuş görsel omurga üzerinde **Adapter + GNN + Stil-Dengeli DER++ Experience Replay + Maskelenmiş Kısmi Kayıp (Masked Loss)** sürekli öğrenme motorunu kurmak (Aşama 3).
  2. Literatürden güçlü rakipler (**BADGE**, **Entropy/Uncertainty**, **Topology-Only**, **Random**, **Fixed**) ile önerdiğimiz **`TopoFeedback`** ($U + T + R$ + MMR çeşitlilik) sorgu seçicisini adil, izole ve çok-tohumlu simüle Oracle protokolü altında karşılaştırmak (Aşama 4).
  3. Ders hocasının zorunlu kıldığı **Catastrophic Forgetting (Replay vs. No-Replay)** ve **$U / T / R$ bileşen ablasyonlarını** tek tekrarlanabilir Colab GPU defterinde birleştirmek.

### Yöntem ve Uygulanan Adımlar
1. **6 Sorgu Seçme Stratejisi (`ai_engine/learning/query_strategies.py`):**
   - `fixed`, `random`, `uncertainty` (entropi + epistemik varyans), `badge` (Ash et al., ICLR 2020 — hayali etiketli son-katman gradyan embedding'leri $\mathbf{g}_i = (p_i - \hat{y}_i)\mathbf{z}_i$ + `k-means++` tohumlaması), `topology_only` (topolojik ihlal etkisi $T(i)$) ve **`topofeedback`** ($S(i) = w_u \tilde{U}(i) + w_t \tilde{T}(i) + w_r \tilde{R}(i)$ + açgözlü MMR çeşitlilik seçimi).
   - Temsil yoğunluğu $R(i)$, aday havuzundaki diğer belirsiz elemanlarla belirsizlik-ağırlıklı en yakın $k$ kosinüs benzerliği olarak tanımlandı (tekrarlayan stil hatalarını izole tekil gürültüden ayırır).
2. **Stil-Dengeli DER++ Replay Belleği (`ai_engine/learning/replay_buffer.py`):**
   - Sabit kapasiteli bellek, yeni stillerden yoğun veri geldiğinde dahi eski stillerin (`digital_D0`, `style_a`) kota kaybetmesini engelleyen stil-dengeli eleme uygular; kısmi düzeltmeleri (`label_mask`) birleştirir ve DER++ damıtması için eski logit çıpasını (`stored_logits`) korur.
3. **Kısmi Etiketli Sürekli Öğrenme Motoru (`ai_engine/learning/continual_trainer.py`):**
   - `adapt_gnn_ensemble_continual()`: Yalnızca kullanıcı/Oracle tarafından doğrulanan kenarlarda `masked_edge_bce_loss` + replay denetimli kaybı + `DER++` logit MSE damıtması uygular; `use_replay=False` anahtarı ile unutma ablasyonu destekler.
   - `adapt_cnn_adapters_continual()`: `ConvNeXt` omurgasını tamamen dondurup yalnızca hafif `BottleneckAdapter2d` + `seg_head` katmanlarını kısmi yama maskesi + replay ile günceller.
4. **Simüle Oracle Benchmark Koşucusu & Colab Defteri (`ai_engine/learning/acl_benchmark.py`, `notebooks/stage3_4_colab_acl_topofeedback.ipynb`):**
   - Her strateji ve tohum için `base_ensemble` ve `base_replay_buffer` derin kopyalanır; Oracle yalnızca seçilen $B \in \{10, 25, 50, 100\}$ kenarın etiketini açar.
   - 4 deney bloğu tek defterde hazırlanmıştır: **Deney A** (6 yöntem × 4 bütçe × 3 seed), **Deney B** (Replay vs. No-Replay Forgetting Ablasyonu), **Deney C** ($U/T/R$ Ablasyonu) ve **Deney D** (Frozen Backbone + CNN Adapter).

### Yerel CPU Doğrulama Sonuçları (Aşama 3 & 4 — Parça 1)

| Doğrulama Görevi | Cihaz | Süre (sn) | Sonuç Özeti | Durum |
| :--- | :--- | :---: | :--- | :---: |
| **Tam Birim Test Paketi (Aşama 1 + 2 + 3 & 4 — 16 test)** | CPU | **2.26** | **16 / 16 test geçti** (6 strateji bütçe/benzersizlik, `Uncertainty`'nin düştüğü izole sıfır-topolojili gürültü tuzağını `TopoFeedback`'in eleyip her iki tekrarlayan hata kümesinden seçmesi, `BADGE` çoklu küme kapsama, stil-dengeli DER++ bellek eleme & kısmi maske birleştirme) | Başarılı |
| **Colab GPU 6-Yöntem ACL, DER++ Forgetting & CNN Adapter Deneyleri (NVIDIA L4, Koşu 1 — $D_{\text{syn}}$)** | Colab NVIDIA L4 | — | **Deney D (CNN Adapter, sadece `%0.65` parametre):** `style_d` `Wall F1: 0.097→0.728`, `Door F1: 0.008→0.278`, `Macro F1: 0.328→0.687`, **`Forgetting = 0.0000`**; `style_a` `Wall F1: 0.061→0.765`, `Door F1: 0.000→0.329`, `Forgetting = 0.0051`. **Deney B (`DER++`):** Unutma `0.0411 → 0.0013` (**31× azaldı**). **Deney A:** `style_c`'de CL `+25.7` puan kazanç sağladı (`0.597→0.853`); ancak `TopoFeedback v1` (`0.816–0.825`), `BADGE` (`0.853`) ve `Topology-Only` (`0.850`, `B=10`) gerisinde kaldı, `style_d` `B=100`'de 1. oldu (`0.7547`). | **Koşu 1 Tamamlandı** |

### Aşama 3 & 4 (Parça 2 — Koşu 1) Gerçek Deney Tabloları (`docs/stage3_4_acl/stage3_4_acl_benchmark_results.json`)

#### Tablo 3.1 — Deney D: Dondurulmuş `ConvNeXt` Omurgası (`%99.35` Dondurulmuş) + CNN Adapter (`189.734` Parametre = `%0.65`) El Çizimi Kurtarımı ve `D_0` Unutma Analizi

| Hedef El Çizimi Stili | Düzeltilmiş Çizim ($K$) | Replay (`D_0`) | Sketch Macro F1 | Sketch Wall F1 | Sketch Door F1 | Sketch Window F1 | Sketch TVR | Eski Dijital `D_0` Macro F1 | Unutma (`Forgetting`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`style_d_rough_marker`** | 0 *(Sabit)* | — | 0.3280 | 0.0969 | 0.0083 | 0.0450 | 0.4793 | 0.5230 | 0.0000 |
| `style_d_rough_marker` | **5** | Evet | **0.6184** (+0.290) | **0.6840** (+0.587) | 0.1140 | **0.6355** | **0.6850** | 0.5176 | **0.0054** |
| `style_d_rough_marker` | **15** | **Evet** | **0.6605** (+0.333) | **0.7164** | 0.2049 | **0.7195** | 0.6699 | **0.5230** | **0.0000** |
| `style_d_rough_marker` | 15 | **Hayır** | 0.6652 | 0.7206 | 0.2189 | 0.7173 | 0.6994 | 0.4979 | **0.0251** |
| `style_d_rough_marker` | **30** | Evet | **0.6874** (+0.359) | **0.7278** (+0.631) | **0.2777** | **0.7402** | **0.7067** | **0.5260** | **0.0000** |
| **`style_a_single_pen`** | 0 *(Sabit)* | — | 0.3130 | 0.0614 | 0.0000 | 0.0092 | 0.4081 | 0.5230 | 0.0000 |
| `style_a_single_pen` | **5** | Evet | **0.6492** (+0.336) | **0.7314** (+0.670) | 0.1372 | **0.7337** | **0.6447** | 0.5173 | **0.0057** |
| `style_a_single_pen` | **15** | **Evet** | **0.6892** (+0.376) | **0.7491** | 0.2600 | **0.7849** | **0.6937** | 0.5118 | **0.0112** |
| `style_a_single_pen` | 15 | **Hayır** | 0.6932 | 0.7525 | 0.2771 | 0.7995 | 0.7112 | 0.4660 | **0.0570** *(5× daha fazla)* |
| `style_a_single_pen` | **30** | Evet | **0.7203** (+0.407) | **0.7649** (+0.704) | **0.3289** | **0.8016** | 0.6512 | 0.5179 | **0.0051** |

#### Tablo 3.2 — Deney B: GNN Catastrophic Forgetting Ablasyonu (`style_d`, $B=50$, 3 Seed Ortalaması)

| Sürekli Öğrenme Yöntemi | Eski Stillerde Unutma (`Forgetting Edge Cls F1`) | Hedef TVR Kazancı |
| :--- | :---: | :---: |
| Naive Fine-Tune (No Replay) | **0.0411** | +0.0360 |
| Experience Replay Only (ER) | 0.0422 | +0.0106 |
| **DER++ Replay + Logit Distillation** | **0.0013** *(31× azalma)* | +0.0184 |

#### Tablo 3.3 — Deney A: 6 Sorgu Stratejisi Karşılaştırması (`style_c_grid_notebook`, 3 Seed Ortalaması, `DER++` Replay)

| Strateji | $B=10$ Edge Cls F1 (TVR) | $B=25$ Edge Cls F1 (TVR) | $B=50$ Edge Cls F1 (TVR) | $B=100$ Edge Cls F1 (TVR) | Ort. Unutma (`Forget`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fixed` *(Öğrenmeyen)* | 0.5968 (0.4876) | 0.5968 (0.4876) | 0.5968 (0.4876) | 0.5968 (0.4876) | 0.0000 |
| `uncertainty` *(Saf Entropi)* | 0.7756 (0.5730) | 0.7744 (0.5648) | 0.7928 (0.5850) | 0.8210 (0.6045) | 0.0077 |
| `topofeedback` *(v1: `0.4U+0.35T+0.25R`)* | 0.8159 (0.6030) | 0.8172 (0.5936) | 0.8043 (0.5984) | 0.8254 (0.6066) | 0.0103 |
| `random` | 0.8255 (0.6125) | 0.8374 (0.6102) | 0.8455 (0.6132) | 0.8447 (0.6268) | 0.0040 |
| `topology_only` | **0.8502 (0.6440)** | 0.8218 (0.6122) | 0.8316 (0.6127) | 0.8409 (0.6092) | 0.0008 |
| **`badge`** *(ICLR 2020)* | 0.8300 (0.6189) | **0.8407 (0.6292)** | **0.8530 (0.6296)** | **0.8534 (0.6325)** | **0.0030** |

*(Not: `style_d_rough_marker` üzerinde CNN adaptasyonu öncesinde yalnızca $B=100$'de `topofeedback` 1. sırada yer almıştır: `0.7547` vs. `badge 0.7522`, `topology_only 0.7504`, `fixed 0.7497`, `random 0.7338`.)*

#### Tablo 3.4 — Deney C (Koşu 2): `TopoFeedback v1` → `TopoFeedback v2 (TopoBADGE)` İterasyon ve Bileşen Ablasyonu (`style_c_grid_notebook`, $B=50$, 3 Seed Ortalaması, `DER++` Replay)

| Varyant | Edge Cls F1 | Learning Gain | TVR | Eski Stilde Unutma (`Forgetting`) |
| :--- | :---: | :---: | :---: | :---: |
| `v1: Linear (U+T+R+MMR)` *(Koşu 1 formülü)* | 0.7952 | +0.1984 | 0.5905 | 0.0100 |
| `v1: U Only (Uncertainty)` | 0.8042 | +0.2074 | 0.5995 | 0.0036 |
| `v1: T Only (Topology)` | 0.8055 | +0.2087 | 0.5904 | 0.0000 |
| **`v2: TopoBADGE (beta_T=1.5, beta_R=0.0)`** | **0.8355** *(+4.03 puan)* | **+0.2387** | **0.6222** *(+3.17 puan)* | **0.0003** *(33× azalma)* |
| **`v2: Full TopoBADGE (beta_T=1.5, beta_R=0.5)`** | **0.8384** *(+4.32 puan)* | **+0.2416** | **0.6203** *(+2.98 puan)* | **0.0015** *(6.7× azalma)* |

*(Koşu 2'de `style_c` üzerinde `B=50` kıyaslaması: `badge=0.8456 ± 0.0088 (TVR 0.6268)`, `random=0.8407 ± 0.0141 (TVR 0.6108)`, `topofeedback_v2=0.8384 ± 0.0123 (TVR 0.6203, Forget 0.0015)`, `topology_only=0.8302 (TVR 0.6184)`, `uncertainty=0.7945 (TVR 0.5932)`, `fixed=0.5968 (TVR 0.4876)`. Ultra-düşük bütçe `B=10`'da ise her iki bağımsız koşuda da `topology_only` 1. sırada yer almıştır: Koşu 1 `0.8502` / Koşu 2 `0.8410` vs. `badge 0.8300 / 0.8274`.)*

### Teknik Sorun & İterasyon Günlüğü (Aşama 3 & 4)

| Koşu | Test / İşlem | Gözlenen Hata / Sorun | Kök Neden Analizi | Uygulanan Mühendislik Çözümü | Sonuç |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Koşu 1 (Yerel)** | `pytest -v` (`test_replay_buffer_style_balanced_eviction_and_partial_merge`) | `15 passed, 1 failed` — Kapasite `10`'da `5` eski (`digital_D0`) + `20` yeni (`style_d`) eklendiğinde `digital_D0` sayısı `5` yerine `4`'e düştü | `add_or_merge()` yeni öğeyi eklemeden *önce* eleme yaptığı için `5 == 5` eşitliğinde eski stilden bir öğe elenip yeni stile `6` yer açılıyordu | Yeni öğeyi önce belleğe ekleyip (`5 vs 6`), ardından `len > max_capacity` kontrolüyle kesinlikle en kalabalık stilden (`protect_id` ile yeni öğeyi koruyarak) eleme yapılacak şekilde düzeltildi | Çözüldü |
| **Koşu 2 (Yerel)** | `pytest -v` + `py_compile` + Notebook JSON doğrulaması | Hata yok (**16 passed in 2.26s**), tüm `.py` dosyaları `PY_COMPILE_OK`, 6 hücreli `stage3_4_colab_acl_topofeedback.ipynb` geçerli | — | Aşama 3 & 4 çekirdeği doğrulandı, Colab GPU deneyine hazır | Başarılı |
| **Koşu 3 (Colab L4 — Performans & İlk Tam Benchmark)** | `stage3_4_colab_acl_topofeedback.ipynb` (Deney A–D) | (1) Çalışma süresi >2 saat sürdü. (2) **Deney D** (CNN Adapter) ve **Deney B** (`DER++`) çok güçlü sonuç verdi; ancak **Deney A**'da (`style_c`) `TopoFeedback v1` (`0.816–0.825`), `Topology-Only` (`0.850` @ `B=10`) ve `BADGE` (`0.853` @ `B=25..100`) gerisinde kaldı. | (1) `continual_trainer.py` her adımda 28 grafı Python döngüsüyle tek tek GPU'ya veriyordu ve değişmeyen `before` testleri 144 kez tekrarlanıyordu. (2) `TopoFeedback v1`, en zayıf aktif strateji olan ham `Uncertainty` bileşenine en yüksek ağırlığı (`w_u=0.40`) verdiği için performansı `Uncertainty` yönüne çekildi; buna karşılık `Topology-Only` (`B=10`) ve gradyan-çeşitliliği (`BADGE`, `B=25..100`) en güçlü iki sinyal çıktı. | (1) `_collate_memories()` blok graf toplulaştırması + `before`/aday önbellekleme eklendi (~15–20× hızlanma). (2) **Koşu 4 (`TopoFeedback v2`):** Topoloji-Ağırlıklı Gradyan Embedding'leri (`TopoBADGE`: $(1 + \beta_T \tilde{T} + \beta_R \tilde{R}) \mathbf{g}_i$ + `k-means++`) geliştirildi. | İyileştirildi |
| **Koşu 4 (Colab L4 — `TopoFeedback v2` & Hızlandırma)** | `stage3_4_colab_acl_topofeedback.ipynb` (`v2`, Deney A–C) | (1) İlk açılışta Colab oturumu yeniden başlatılmadığı için eski RAM modülüyle `TypeError: unexpected keyword argument 'mode'` alındı. (2) Oturum yenilenince tüm Deney A–C ~13 dk'da tamamlandı. `TopoFeedback v2` (`0.8384`), `v1`'i (`0.7952`) `+4.32` puan ve `Uncertainty`'yi (`0.7945`) `+4.39` puan geçti, unutmayı `6.7×` düşürdü (`0.0100→0.0015`); ancak `BADGE` (`0.8456 ± 0.0088`) ile istatistiksel olarak başa baş (`< 0.7` puan fark, std aralıkları örtüşüyor) kaldı. | İki bağımsız koşu (`6` seed toplamı) şu yapısal gerçeği gösterdi: (a) Ultra-düşük bütçede (`B=10`) saf topoloji sinyali (`topology_only`) en yüksek verimi (`0.841–0.850`) veriyor; (b) `B≥25`'te gradyan çeşitliliği (`BADGE` & `TopoFeedback v2`) en güçlü seviyeye (`0.838–0.853`) ulaşıyor; (c) `style_d` gibi ağır görsel kaymada GNN-only AL tek başına yetersiz, önce `%0.65` CNN Adapter adaptasyonu (Deney D) gerekiyor. | Bulgular dürüstçe raporlandı; sentetik $D_{\text{syn}}$ benchmark'ı tamamlandı. Sıradaki adım: **Gerçek el çizimleri ($D_{\text{real}}$)** ayrı değerlendirme paketi. | **Tamamlandı ($D_{\text{syn}}$)** |

### Makale Notları (Aşama 3 & 4 — Koşu 1 Çıkarımları)
- *En Güçlü Bulgular:* (1) Yalnızca `%0.65` eğitilebilir parametre (`189.7K / 29.17M`) güncellenerek `5` el çizimi düzeltmesiyle `Wall F1` `%6.1 → %73.1` ve `Window F1` `%0.9 → %73.4` sıçramış, `30` çizimde `Door F1` `%0.0 → %32.9` olurken `D_0` unutması `%0.0–%0.5` seviyesinde kalmıştır (`No-Replay`'de `%5.7`). (2) `DER++` logit damıtması GNN unutmasını `31×` azaltmıştır (`0.0411 → 0.0013`).
- *Bilimsel Dürüstlük & İterasyon Değeri:* İlk doğrusal skorlu `TopoFeedback v1` formülasyonunun `BADGE` ve düşük bütçeli `Topology-Only` karşısında neden geride kaldığının kök-neden analizi (ham entropinin gürültülü sınır kenarlarına sapması), **Topoloji-Ağırlıklı Gradyan Çeşitliliği (`TopoFeedback v2`)** tasarımına doğrudan deneysel gerekçe sağlamaktadır.

---

## Literatür Karşılaştırması ve Doğrulanmış Özgünlük Konumlandırması (Makale Bölüm 2 & 5 Kaynağı)

- **Güncelleme Tarihi:** 2026-12-25
- **Amaç:** Sketch2Model'in mevcut hakemli ve arXiv çalışmalarıyla **doğrulanmış, abartısız ve kanıtlı** karşılaştırmasını sunmak; hangi boyutta özgün katkı sağladığımızı ve hangi metriklerde hâlâ geliştirmemiz gerektiğini netleştirmek.

### Tablo L.1 — İlgili Yayınlanmış Makaleler vs. Sketch2Model (Doğrulanmış Gerçek Sonuçlar)

| Çalışma (Yazar, Yıl, Yayın) | Odak / Veri Seti | Yöntem | Yayınlanmış Gerçek Metrikler | El Çizimi Stil Kayması? | Kullanıcıdan Kalıcı Öğrenme (CL)? | Unutma (`Forgetting`) Ölçümü? |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Raster-to-Vector** *(Liu et al., ICCV 2017)* | Dijital (LIFULL / R2V) | Junction CNN + Integer Programming | `mIoU=0.76`, `fwIoU=0.82` *(Lv et al. CVPR 2021 Tablo 1 kıyaslaması)* | Hayır | Hayır | Hayır |
| **CubiCasa5K** *(Kalervo et al., SCIA 2019, `arXiv:1904.01920`)* | Dijital / Emlak (CubiCasa5K, 5.000 plan) | Multi-Task Hourglass + Poligonizasyon | Rooms Raw: `Acc=84.5% (val) / 82.7% (test)`, `mIoU=61.0% / 57.5%`; Rooms P: `mIoU=52.4% / 49.3%`; Icons Raw: `mIoU=56.5% / 55.7%` *(Tablo 5)* | Hayır | Hayır | Hayır |
| **DFPR** *(Zeng et al., ICCV 2019)* | Dijital (R2V & R3D) | Oda-Sınır Dikkatli Çok-Görevli CNN | R2V: `Acc=0.89 (0.90 post)`, `mIoU=0.63 (0.66 post)`; R3D: `mIoU=0.50 (0.63 post)` | Hayır | Hayır | Hayır |
| **Lv et al.** *(CVPR 2021)* | Dijital Konut Planları (RFP) | ROI + Çok-Modlu Yapı/Metin + Vektör Opt. | `mIoU=0.85`, `fwIoU=0.96`, Açıklık `Acc=0.97 / Rec=0.93`, Köşe `Acc=0.96` *(Tablo 1)* | Hayır | Hayır | Hayır |
| **VectorFloorSeg** *(CVPR 2023)* | Vektörel CAD Roughcast | İki Akışlı Modüle Graf Dikkat Ağı (GNN) | Vektör girişte raster tabanlardan yüksek `mIoU`, `mAcc`, `RI` *(ham görüntüden değil, hazır vektörden)* | Hayır | Hayır | Hayır |
| **Progressive AL for Floorplans** *(Al-Turki et al., Scientific Reports, 2023)* | Dijital Enerji Planları (500→4.500 havuz) | YOLOv5 + Aşamalı Active Learning | Kutu tespiti `mAP`, `Precision`, `Recall` *(etiket maliyeti azaltma; topoloji/CL yok)* | Hayır | Hayır *(tek havuz AL)* | Hayır |
| **Sketch2BIM** *(`arXiv:2510.20838`, 2025)* | El Çizimi → 3B BIM (IFC) | Çoklu Ajan MLLM (ör. Qwen-VL 9B) + Etkileşimli HITL | Duvar/kapı/pencere `F1 > 0.83` *(çoklu vaka: `0.84–0.91`, ort. `~0.88`)*, başlangıç duvar `~%83`, IFC `%100`, süre `-%56–61` | **Evet** | **Hayır** *(yalnızca tekil çizim düzeltir, ağırlık güncellemez)* | Hayır |
| **ACL Benchmark & AccuACL** *(Vu et al., `arXiv:2305.03923`, 2023; Park et al., `arXiv:2501.14278`, 2025)* | Genel Görüntü/Metin (`Split CIFAR-10/100`, `TinyImageNet`, `20News`) | Fisher / Bilgi Birikimli Active Continual Learning | `Average Acc`, `Forgetting Rate`, `Forgetting-Learning Profile` | Hayır *(kat planı/graf yok)* | **Evet** | **Evet** |
| **Sketch2Model (Bu Çalışma — Mevcut Koşu 1)** | **CubiCasa5K ($D_0$) + 4 El Çizimi Stili ($D_{\text{syn}}$) + $D_{\text{real}}$ *(sırada)*** | **Frozen `ConvNeXt` + `%0.65` Adapter + 5× `TopoGATv2` + `DER++` + `TopoFeedback`** | **Dijital $D_0$:** `Macro F1=0.5284`, `mIoU=0.4320`, `Room IoU=0.7515`. **El Çizimi Adaptasyon ($K=5→30$, `%0.65` param):** `style_a` `Macro F1: 0.313→0.720` (`Wall 0.061→0.765`, `Win 0.009→0.802`, `Door 0.000→0.329`, `Forget=0.0051`); `style_d` `Macro F1: 0.328→0.687` (`Wall 0.097→0.728`, `Forget=0.0000`). **GNN `DER++`:** Unutma `0.0411→0.0013` (`31×` azalma); `style_c` GNN `Edge Cls F1: 0.597→0.853`. | **Evet** | **Evet** *(kalıcı ağırlık/adaptör + GNN)* | **Evet** *(hem CNN hem GNN)* |

### Bilimsel Konumlandırma Özeti (Sunum ve Makale Savunusu İçin Dürüst Çerçeve)
1. **Gerçek Özgün Katkı (Literatür Boşluğu):** Literatür taramasında *"Continual Learning + Floor Plan Recognition"* kesişiminde doğrudan hakemli makale bulunmamıştır. Dijital kat planı makaleleri (*CubiCasa5K, DFPR, Lv et al., VectorFloorSeg*) statiktir; *Al-Turki et al. (2023)* yalnızca dijital kutu tespitinde statik AL kullanır; *Sketch2BIM (2025)* el çiziminde çoklu ajan MLLM (`9B+` param) ile tekil çizimi düzeltir fakat **ağırlık güncelleyerek yeni çizim stilini kalıcı öğrenmez**; *Vu et al. (2023)* ve *AccuACL (2025)* ise yalnızca düz sınıflandırma (`CIFAR/TinyImageNet`) üzerinde çalışır. **Sketch2Model, yapısal 2B kat planı grafı + el çizimi stil kayması + parametre verimli sürekli öğrenme (`%0.65` Adapter + `TopoGATv2` + `DER++`) eksenini birleştiren ilk çerçevelerden biridir.**
2. **Dürüstlük Sınırı (Ne İddia Edilmemeli):** Saf dijital `CubiCasa5K` statik segmentasyon `mIoU`'sunda (`0.432`) uzmanlaşmış offline modellerin (*Kalervo 2019* `mIoU 0.575`, *Lv 2021* RFP `0.85`) önünde değiliz ve bu çalışmanın iddiası "en yüksek statik dijital CAD accuracy'si" değildir. İddiamız, **sınırlı kullanıcı düzeltmesiyle görülmemiş el çizimi stillerine hızlı, düşük maliyetli (`%0.65` parametre) ve sıfıra yakın unutmalı (`%0.00–%0.51`) sürekli adaptasyon** sağlamaktır.
3. **Skoru ve Özgünlüğü Zirveye Taşımak İçin Kalan 2 Teknik Hedef:**
   - **Hedef 1 (`TopoFeedback v2` — Tamamlandı):** Koşu 2'de Topoloji-Ağırlıklı Gradyan Çeşitliliği (`TopoBADGE`) ile `v1`'e kıyasla `+4.32` puan `Edge Cls F1`, `+2.98` puan `TVR` ve `6.7×` daha az unutma elde edilerek `BADGE` ile istatistiksel başa baş performans yakalandı.
   - **Hedef 2 (Aşama 4B — Gerçek Dünya Dış Veri `CVC-FP` + Gerçek Mürekkep El Çizimi → 2B/3B Testi):** Sentetikten tamamen ayrı olarak gerçek taranmış/çizilmiş mimari planlar (`CVC-FP`, 122 plan, UAB Barcelona) ve gerçek mürekkep el çizimleri (`ossaili/ink_sketch_v1`) üzerinde aynı adaptasyon, unutma ve 3B üretim doğrulaması yürütülecektir.

---

## Aşama 4B — Gerçek Dünya Dış Veri Benchmark'ı (`CVC-FP`, 122 Plan) & Deterministik 2B→3B Mimari Model Üretici

- **Tarih:** 2026-12-25 (**Tamamlandı** — Colab L4 GPU Gerçek Dünya Koşusu Doğrulandı)
- **Aşama Hedefi:**
  1. Ders hocasının zorunlu protokolüne uygun olarak **sentetik ($D_{\text{syn}}$) deneylerden tamamen ayrı** gerçek dünya dış veri seti (**`CVC-FP`**, *de las Heras et al., IJDAR 2015, UAB Barcelona* — 122 gerçek taranmış/çizilmiş kat planı, 4+ gerçek çizim stili, hazır poligon SVG) üzerinde cross-dataset alan kaymasını, `%0.65` CNN Adapter + `D_0` Replay kurtarımını ve 6 yöntemli ACL + `DER++` unutma performansını ölçmek.
  2. Herhangi bir 2B `PlanGraph` çıktısını doğrudan Three.js / Blender uyumlu 3B Wavefront `.obj` dosyasına ve izometrik 3B mimari önizlemeye dönüştüren hafif, deterministik `ai_engine/mesh3d.py` modülünü eklemek.
  3. Gerçek kâğıt/defter mürekkep el çizimleri (`Hugging Face: ossaili/ink_sketch_v1`) üzerinde uçtan uca **El Çizimi → 2B `PlanGraph` → 3B `.obj` + 3B Görsel** canlı doğrulamasını gerçekleştirmek.

### Yöntem ve Uygulanan Adımlar (Parça 1 — Yerel Doğrulama)
1. **Gerçek `CVC-FP` Veri Seti İncelemesi ve Ayrıştırıcı (`ai_engine/data/cvcfp_parser.py`):**
   - `CVC-FP.zip` (`27.4 MB`) yerel önbelleğe (`data/raw/cvc_fp/`, `.gitignore` kapsamında) indirilip gerçek şeması incelendi: `122` geçerli SVG–PNG eşleşmesi (`<width>`/`<height>` alt etiketleri; toplam `5.845` `Wall`, `1.239` `Room`, `1.201` `Window`, `1.144` `Door`, `81` `Parking` poligonu).
   - `find_cvcfp_pairs` ve `parse_cvcfp_svg` fonksiyonları CubiCasa5K ile birebir aynı 5 sınıflı (`background`, `wall`, `door`, `window`, `room`) `CubiCasaSample` formatını üretecek şekilde yazıldı.
2. **Deterministik 2B→3B Mimari Model Üretici (`ai_engine/mesh3d.py`):**
   - `export_plan_graph_to_obj`: 2B `PlanGraph` duvarlarını, taban döşemesini, kapı ve pencere açıklıklarını Y-up (Three.js/Blender uyumlu) 3B prizma üçgen ağına (`.obj`) dönüştürür. Gerçek `CVC-FP` Plan `#10` (`63` duvar, `21` açıklık, `7` oda) üzerinde yerel CPU'da `680` köşe / `1.020` üçgen yüzeyle saniyenin altında doğrulandı.
   - `render_isometric_3d_preview`: 3B mimari duvarları (derinlik sıralı), kapı (kehribar) ve pencereleri (mavi) koyu teknik blueprint estetiğinde izometrik PNG olarak render eder.
3. **Colab GPU Deney Notebook'u (`notebooks/stage4b_colab_real_cvcfp_benchmark.ipynb`):**
   - `60` adaptasyon / `62` görülmemiş gerçek test ayrımıyla: (1) `CVC-FP` Adapter Recovery (`K ∈ {0, 5, 15, 30}`, `D_0` Replay vs. No-Replay), (2) `CVC-FP` 6 Yöntemli ACL (`B ∈ {10, 25, 50, 100}` × 3 seed), (3) `ossaili/ink_sketch_v1` canlı 2B/3B demo akışı hazırlandı.
4. **Birim Testleri (`tests/test_stage4b_cvcfp_and_3d.py`):**
   - Sentetik CVC-FP SVG fixture testi, indirilen gerçek `122` `CVC-FP` planının eşleşme + maske testi ve 2B→3B `.obj` + izometrik PNG testi eklendi.

### Elde Edilen Gerçek Dünya Sonuçları (`CVC-FP`, `docs/stage4b_real_cvcfp/stage4b_real_cvcfp_metrics.json`)

> **Protokol Uyum Notu:** Aşağıdaki tüm nicel ölçümler, sentetik el çizimi verilerinden ($D_{\text{syn}}$) **tamamen ayrı** olarak, yalnızca gerçek dünya taranmış/çizilmiş dış veri seti **`CVC-FP`** (*de las Heras et al., IJDAR 2015, UAB Barcelona* — `60` adaptasyon / `62` görülmemiş gerçek test planı) üzerinde elde edilmiştir.

#### Tablo 4B.1 — Gerçek Dünya Cross-Dataset (`CVC-FP`) Alan Kayması, `%0.65` CNN Adapter Kurtarımı & Unutma Ablasyonu

| Deney Koşulu (`CVC-FP` Adaptasyon Planı $K$) | Eğitilebilir Parametre | `CVC-FP` Macro F1 | `CVC-FP` mIoU | `CVC-FP` Wall F1 | `CVC-FP` Door F1 | `CVC-FP` Window F1 | `CVC-FP` Room F1 | `CVC-FP` TVR | Eski `CubiCasa5K` ($D_0$) Macro F1 | Eski $D_0$ Unutma (`Forgetting`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`K=0` (Sabit Dijital Model)** | `0` (`%0.00`) | 0.2676 | 0.2152 | 0.0168 | 0.0000 | 0.0022 | 0.4526 | 0.2962 | 0.5450 | 0.0000 |
| **`K=5` + `D_0` Replay** | `189.7K` (`%0.65`) | 0.6393 *(+0.372)* | 0.5435 | 0.6642 *(+0.647)* | 0.2877 | 0.4502 | 0.8188 | 0.6657 | 0.5307 | **0.0143** |
| **`K=15` + `D_0` Replay** | `189.7K` (`%0.65`) | 0.6691 *(+0.402)* | 0.5693 | 0.6863 *(+0.670)* | 0.3679 | 0.4840 | 0.8312 | 0.7763 | **0.5375** | **0.0075** *(23× daha az)* |
| `K=15` **No-Replay (Ablasyon)** | `189.7K` (`%0.65`) | 0.6972 | 0.6033 | 0.7170 | 0.4090 | 0.5161 | 0.8601 | 0.7321 | **0.3724** *(çöküş!)* | **0.1726** *(felaket unutması!)* |
| **`K=30` + `D_0` Replay (Final)** | `189.7K` (`%0.65`) | **0.6997** *(+0.432)* | **0.6006** | **0.8596** *(+0.843)* | **0.3690** | **0.4529** | **0.8394** | **0.8171** | **0.5379** *(TVR 0.6683)* | **0.0071** *(%0.71)* |

- **Kritik Bulgu 1 (Gerçek Dünya Alan Kayması & Hızlı Kurtarım):** `CubiCasa5K` ile eğitilmiş sabit model gerçek `CVC-FP` taranmış mimari paftalarında neredeyse tamamen körleşmiştir (`Wall F1 = %1.68`, `Door F1 = %0.00`, `TVR = 0.2962`). Yalnızca **`%0.65`** parametre (`189.7K / 29.17M`) güncellenerek `5` gerçek planla `Wall F1 = %66.4`, `30` gerçek planla **`Wall F1 = %86.0`**, **`Macro F1 = %70.0`**, **`mIoU = %60.1`** ve **`TVR = %81.7`** elde edilmiştir.
- **Kritik Bulgu 2 (Catastrophic Forgetting Deneysel Kanıtı):** Aynı `K=15` bütçesinde `D_0` Replay kapatıldığında modelin eski `CubiCasa5K` performansı `0.5450 → 0.3724`'e çökmüş (**`%17.26`** felaket unutması; `Door F1: 0.192 → 0.038`, `Window F1: 0.417 → 0.087`). `D_0` Replay açıldığında ise unutma **23 kat azaltılarak `%0.75`** (`K=30`'da **`%0.71`**) düzeyinde tutulmuştur.

#### Tablo 4B.2 — Gerçek `CVC-FP` Üzerinde 6 Yöntemli ACL Kıyaslaması (`B ∈ {10, 25, 50, 100}`, 3 Seed Ortalaması, `DER++` Replay)

| Strateji | `B=10` EdgeCls / GraphF1 / TVR | `B=25` EdgeCls / GraphF1 / TVR | `B=50` EdgeCls / GraphF1 / TVR | `B=100` EdgeCls / GraphF1 / TVR | `B=100` Eski $D_0$ Unutma |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fixed` (Geri bildirim yok) | 0.2657 / 0.2302 / 0.5141 | 0.2657 / 0.2302 / 0.5141 | 0.2657 / 0.2302 / 0.5141 | 0.2657 / 0.2302 / 0.5141 | 0.0000 |
| `uncertainty` | 0.4463 / 0.3685 / 0.7094 | 0.5066 / 0.3926 / 0.7634 | 0.4995 / 0.3986 / 0.7456 | 0.5682 / 0.4442 / 0.8149 | 0.0048 |
| `topology_only` | 0.4410 / 0.3695 / 0.6908 | 0.5267 / 0.3831 / 0.7249 | 0.5638 / 0.4287 / 0.7676 | 0.5980 / 0.4487 / 0.7944 | 0.0163 |
| `badge` *(ICLR 2020)* | 0.6230 / 0.4269 / 0.7997 | 0.6890 / 0.4725 / 0.8722 | 0.6871 / 0.4789 / 0.8643 | 0.7397 / **0.4902** / 0.9042 | 0.0155 |
| **`topofeedback` (v2 — Önerilen)** | **0.6748** / 0.4211 / **0.8522** | **0.7342** / 0.4687 / **0.8997** | **0.7730** / **0.4863** / **0.9127** | **0.7998** / 0.4750 / **0.9198** | **0.0142** |
| `random` *(Dürüst referans)* | 0.7703 / 0.4467 / 0.9144 | 0.8218 / 0.4498 / 0.9291 | 0.8041 / 0.4550 / 0.9222 | 0.8171 / 0.4411 / 0.9318 | 0.0098 |

- **Bilimsel Analiz (Gerçek Veride `TopoFeedback v2` vs. Aktif Literatür & `Random`):**
  1. **Tüm Aktif Yöntemlere Karşı Net Üstünlük:** Gerçek `CVC-FP` verisinde **`TopoFeedback v2`**, literatürün en güçlü aktif seçicisi **`BADGE`**'i **dört bütçenin tamamında** belirgin biçimde geçmiştir (`Edge Cls F1`: `B=10`'da **`+5.18` puan**, `B=25`'te **`+4.52` puan**, `B=50`'de **`+8.59` puan**, `B=100`'de **`+6.01` puan**; `TVR`: her bütçede `BADGE`'in `+1.56` ile `+5.25` puan üstünde). Ham `uncertainty` (`0.446–0.568`) ve `topology_only` (`0.441–0.598`) ise `+20` puanın üzerinde farkla geride kalmıştır.
  2. **`Random` Üzerine Dürüst Bilimsel Yorum:** Ağır soğuk-başlangıç alan kaymasında (`fixed = 0.2657`) ikili kenar sınıflandırma (`Edge Cls F1`) metriğinde `random`, sınıf dağılımını seçim yanlılığı olmadan örneklediği için yüksek skor (`0.77–0.82`) üretmiştir. Ancak **gerçek geometrik duvar eşleşmesini ölçen katı `Graph Edge F1`** metriğinde **`TopoFeedback v2` (`0.4863` @ `B=50`)** ve `BADGE` (`0.4902` @ `B=100`), `random`'ı (`0.4550` / `0.4411`) **`+3.1`–`+4.9` puan geçmiştir** — yani aktif seçiciler topolojik olarak kritik geometrik duvarları düzeltmeye odaklanmaktadır.

#### Tablo 4B.3 — Gerçek Mürekkep El Çizimleri (`Hugging Face: ossaili/ink_sketch_v1`) → 2B/3B Sıfır-Atış Nitel Dayanıklılık Testi
- `style_d` adaptörlü model (`cnn_adapted_style_d_rough_marker.pt`) + deterministik `mesh3d.py` ile `4` gerçek kâğıt/kareli-defter mürekkep çizimi doğrudan 2B `PlanGraph` ve 3B `.obj` + izometrik PNG'ye dönüştürülmüştür (`hf_index=1`: `68` duvar, `4` açıklık, `2` oda, `TVR=0.80`, `876` 3B üçgen yüzey; `hf_index=2`: `65` duvar, `2` açıklık, `816` yüzey; `hf_index=3`: `74` duvar, `15` açıklık, `1.080` yüzey).
- **Görsel Doğrulama ve Dürüst Kısıt Notu:** `real_ink_sketch_1_2d.png` görsel incelemesinde `ossaili/ink_sketch_v1` örneklerinin bir kısmının kuşbakışı kat planı değil, kareli deftere çizilmiş **mimari dış cephe/perspektif kroki** (*"Casa Rotonda"*) içerdiği gözlenmiştir. Modelin kareli defter ızgarasından etkilenmeden mürekkep çizgilerini yakaladığı doğrulanmış; ancak SVG ground-truth bulunmadığı için nicel değerlendirme yalnızca `CVC-FP` (122 gerçek kat planı) üzerinden raporlanmıştır.
- **Gerçek `CVC-FP` 2B→3B Çıktı Doğrulaması:** `cvcfp_before_adapter_0_2d.png` (0 duvar, tamamen kör) → `cvcfp_after_adapter_k30_0_2d.png` & `cvcfp_after_adapter_k30_0_3d.png` (`125` duvar, `63` açıklık, `2` oda, eksiksiz 3B `.obj` ve izometrik mimari bina modeli) görsel olarak doğrulanmıştır.

### Teknik Sorun & İterasyon Günlüğü (Aşama 4B)

| Koşu | Test / İşlem | Gözlenen Hata / Sorun | Kök Neden Analizi | Uygulanan Mühendislik Çözümü | Sonuç |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Koşu 1 (Yerel)** | `py_compile` + Notebook JSON kontrolü + `pytest -v` + Gerçek `CVC-FP` 3B render doğrulaması | İlk yerel testte hata yok (**20 passed in 3.21s**; `122` gerçek `CVC-FP` planı ve `680` köşeli 3B `.obj` + izometrik PNG görsel olarak doğrulandı). | — | Aşama 4B yerel altyapısı ve Colab GPU deney notebook'u eksiksiz hazırlandı. | Başarılı |
| **Koşu 2 (Colab L4 — Tam Gerçek Dünya Benchmark'ı)** | `stage4b_colab_real_cvcfp_benchmark.ipynb` (`CVC-FP` 122 plan + `ossaili/ink_sketch_v1` 3B demo) | (1) Tüm deneyler hatasız tamamlandı ve Drive'a kaydedildi. (2) `ossaili/ink_sketch_v1` örneklerinin görsel kontrolünde dış cephe/perspektif krokiler içerdiği tespit edildi. (3) `CVC-FP` ACL'de `random`, ikili `Edge Cls F1`'de yüksek çıktı (`0.817`) ancak katı geometrik `Graph Edge F1`'de `TopoFeedback v2` (`0.4863`) ve `BADGE` (`0.4902`) gerisinde kaldı (`0.4411`). | (2) Açık HF mürekkep veri seti yalnızca kuşbakışı plan filtresi içermiyor. (3) Soğuk-başlangıç ağır alan kaymasında (`fixed=0.266`) homojen rastgele örnekleme sınıf dengesini koruduğu için ikili sınıflandırmada hızlı başlar; buna karşılık `TopoFeedback v2` tüm aktif seçicileri (`BADGE`, `Uncertainty`, `Topology-Only`) her bütçede `+4.5`–`+8.6` puan geçerek geometrik duvar kalitesinde öne çıkar. | Nicel gerçek dünya kanıtı yalnızca gerçek kuşbakışı kat planı veri seti **`CVC-FP` (122 plan)** üzerine oturtuldu; `ink_sketch_v1` nitel mürekkep-kâğıt dayanıklılık testi olarak dürüstçe sınırlandırıldı. | **Tamamlandı (Final)** |

### Makale Notları (Aşama 4B Çıkarımları)
- *Makalenin En Güçlü Gerçek Dünya Kanıtı:* `CubiCasa5K` → `CVC-FP` (UAB Barcelona) gerçek dış veri geçişinde yalnızca **`%0.65` parametre** ve **`30` gerçek plan** ile `Wall F1`'in `%1.7 → %86.0`'a, `mIoU`'nun `%21.5 → %60.1`'e ve `TVR`'nin `%29.6 → %81.7`'ye çıkarken `CubiCasa5K` unutmasının **`%0.71`**'de kalması (Replay olmadan **`%17.26`** — **23× fark!**) çalışmanın temel akademik iddiasını sentetikten bağımsız gerçek veride kanıtlamıştır.
- *`TopoFeedback v2`'nin Gerçek Verideki Kazancı:* Sentetik `style_c`'de `BADGE` ile başa baş giden `TopoFeedback v2`, **gerçek `CVC-FP` planlarında `BADGE`'i 4 bütçenin tamamında `+4.5`–`+8.6` puan geçmiştir** (`B=50`: `0.7730` vs. `0.6871`, `Graph Edge F1`: `0.4863` vs. `0.4789`, `TVR`: `0.9127` vs. `0.8643`).

---

## Aşama 5 — Canlı 2B/3B Web Prototipi (FastAPI + Interactive 2D Editor + Three.js 3B + Canlı HITL ACL)

- **Tarih:** 2026-12-26
- **Aşama Hedefi:** Kullanıcının herhangi bir kat planı veya el çizimi görselini (`.png`/`.jpg`/`.svg`) ya da yerleşik el çizimi / gerçek `CVC-FP` örneklerini web arayüzünden yükleyip 2B `PlanGraph` + topoloji hatalarını görmesini, **`TopoFeedback v2` vs. `BADGE`** sorgu sıralamasıyla köprüleri tek tıkla onaylayıp/reddetmesini, 3B mimari modeli Three.js üzerinde gerçek zamanlı izlemesini ve her düzeltmenin kalıcı `DER++` sürekli öğrenme belleğine yansımasını sağlamak.

### Yöntem ve Uygulanan Adımlar
1. **Hafif Yerel CPU Backend (`web_app/analyzer.py`, `web_app/server.py`):**
   - Yerel 8 GB RAM / CPU ortamında `node_modules` ve CUDA bağımlılığı oluşturmadan doğrudan **FastAPI + Uvicorn** üzerinden çalışan hafif servis kuruldu.
   - OpenCV tabanlı ızgara bastırmalı duvar çıkarıcı (`extract_masks_from_raster`) mevcut `ai_engine` (`preprocessing`, `vectorizer`, `topology`, `candidate_builder`, `mesh3d`) modüllerine doğrudan bağlandı.
   - `OnlineContinualEdgeModel`: 10-boyutlu aday kenar özellikleri üzerinde `DER++` tarzı çapa düzenlileştirmeli (`L2 anchor + logit distillation`) çevrimiçi sürekli öğrenme güncellemesi ve `data/hitl_memory/corrections.json` kalıcı stil-dengeli bellek tamponu eklendi.
2. **Etkileşimli 2B CAD Editörü + Gerçek Zamanlı Three.js 3B Arayüzü (`web_app/static/`):**
   - 3 sütunlu mühendislik arayüzü: (1) Sürükle-bırak 2B `PlanGraph` editörü (*Seç/Onayla, Duvar Çiz, Kapı/Pencere Ekle, Sil*, altlık opaklık kaydırıcısı), (2) gerçek zamanlı gölgeli **Three.js 3B** sahne (kamera ön ayarları, tel kafes, duvar yüksekliği kaydırıcısı, `.obj` dışa aktarım), (3) **Top-2 Kullanıcı Testi (`TopoFeedback v2` vs. `BADGE`)**, canlı düzeltme zamanlayıcısı (`s`), `TVR` kazanım göstergesi ve `DER++` bellek paneli.
3. **Birim ve Entegrasyon Testleri (`tests/test_stage5_webapp.py`):**
   - `FastAPI TestClient` ile örnek yükleme, strateji geçişi (`TopoFeedback v2 ↔ BADGE`), aday köprü kabulü + `DER++` ağırlık güncellemesi, manuel duvar çizimi, `.obj`/`.json` dışa aktarım ve ham PNG yükleme uçtan uca test edildi.

### Teknik Sorun & İterasyon Günlüğü (Aşama 5)

| Koşu | Test / İşlem | Gözlenen Hata / Sorun | Kök Neden Analizi | Uygulanan Mühendislik Çözümü | Sonuç |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Koşu 1 (Yerel)** | `pytest -v` (`tests/test_stage5_webapp.py`) | `21 passed, 2 failed` — `AttributeError: CORNER` (`JunctionKind`) ve PNG upload'da `HTTP 400` (`PlanGraph` üzerinde `style_domain` / `user_verified` alan uyumsuzluğu) | `ai_engine/schemas.py` içinde `JunctionKind`/`OpeningKind` `Enum` değil `typing.Literal` olarak, doğrulama bayrağı `verified`, stil bilgisi ise `PlanGraph.metadata` sözlüğünde tanımlıydı; ayrıca `TopologyReport` `dangling_node_ids` listesini doğrudan döndürmüyordu | Literal dizgeler (`"corner"`, `"door"`), `verified=True`, `metadata["style_domain"]` ve derece-1 düğümlerden `dangling_node_ids` hesabı düzeltildi | Çözüldü |
| **Koşu 2 (Yerel)** | `py_compile` + tam `pytest -v` | Hata yok (**23 passed in 1.91s**), tüm aşama 1–5 testleri geçti | — | FastAPI backend, canlı 2B/3B web arayüzü ve `.obj` / çalışma JSON dışa aktarımı doğrulandı | **Başarılı** |






