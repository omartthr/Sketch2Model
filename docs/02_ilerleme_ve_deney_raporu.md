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
| **Aşama 3:** Kısmi Düzeltmeli Sürekli Öğrenme (Adapter/GNN + DER++ + Masked Loss) | 3. Yöntem (Continual Learning), 5. Bulgular (Unutma / Öğrenme Analizi) | Parça 1 Tamamlandı *(Parça 2 Colab GPU Sırada)* |
| **Aşama 4:** TopoFeedback Sorgu Seçici + 6 Yöntemli Karşılaştırmalı Deneyler & Ablasyon | 3. Yöntem (TopoFeedback), 5. Karşılaştırmalı Bulgular & Bileşen Analizi | Parça 1 Tamamlandı *(Parça 2 Colab GPU Sırada)* |
| **Aşama 5:** Web 2B/3B Düzeltme Prototipi (FastAPI + Next.js + Three.js) & Kullanıcı Testi | 3. Uygulama Mimarisi, 5. Kullanılabilirlik ve Düzeltme Süresi | Bekliyor |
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
| **Colab GPU 6-Yöntem ACL & Forgetting Deneyleri ($D_{\text{syn}}$)** | Colab T4/L4 | — | *Aşama 2 tamamlanıp `stage2_gnn_ensemble.pt` üretildikten sonra `stage3_4_colab_acl_topofeedback.ipynb` koşulunca gerçek sayılar buraya işlenecektir.* | Bekliyor |

### Teknik Sorun & İterasyon Günlüğü (Aşama 3 & 4 — Parça 1)

| Koşu | Test / İşlem | Gözlenen Hata / Sorun | Kök Neden Analizi | Uygulanan Mühendislik Çözümü | Sonuç |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Koşu 1 (Yerel)** | `pytest -v` (`test_replay_buffer_style_balanced_eviction_and_partial_merge`) | `15 passed, 1 failed` — Kapasite `10`'da `5` eski (`digital_D0`) + `20` yeni (`style_d`) eklendiğinde `digital_D0` sayısı `5` yerine `4`'e düştü | `add_or_merge()` yeni öğeyi eklemeden *önce* eleme yaptığı için `5 == 5` eşitliğinde eski stilden bir öğe elenip yeni stile `6` yer açılıyordu | Yeni öğeyi önce belleğe ekleyip (`5 vs 6`), ardından `len > max_capacity` kontrolüyle kesinlikle en kalabalık stilden (`protect_id` ile yeni öğeyi koruyarak) eleme yapılacak şekilde düzeltildi | Çözüldü |
| **Koşu 2 (Final — Yerel)** | `pytest -v` + `py_compile` + Notebook JSON doğrulaması | Hata yok (**16 passed in 2.26s**), tüm `.py` dosyaları `PY_COMPILE_OK`, 6 hücreli `stage3_4_colab_acl_topofeedback.ipynb` geçerli | — | Aşama 3 & 4 çekirdeği doğrulandı, Colab GPU deneyine hazır | Başarılı |

### Makale Notları (Aşama 3 & 4 — Parça 1 Çıkarımları)
- *Yöntem Tasarımı Doğrulaması:* Sentetik kümeli testte saf `Uncertainty` yöntemi en yüksek entropiye (`0.99`) sahip ancak topolojik etkisi `0.0` olan izole tekil gürültüyü 1. sırada seçerken, `TopoFeedback` ($U+T+R$+MMR) izole gürültüyü dışlayıp her iki tekrarlayan topolojik hata kümesinden dengeli örnek seçmiştir. Gerçek görülmemiş el çizimi stillerindeki nihai üstünlük iddiası yalnızca Colab GPU deney sonuçlarına göre değerlendirilecektir.



