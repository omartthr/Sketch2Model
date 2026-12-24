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
| **Aşama 2:** El Çizimi Stil Kayması Benchmark'ı ($D_{\text{syn}}, D_{\text{real}}$) & GNN Topoloji Rafinasyonu | 3. Yöntem (Graf Temsili & GNN), 4. Veri Setleri | Parça 1 Tamamlandı *(Parça 2 Colab GPU Sırada)* |
| **Aşama 3:** Kısmi Düzeltmeli Sürekli Öğrenme (Adapter/GNN + DER++ + Masked Loss) | 3. Yöntem (Continual Learning), 5. Bulgular (Unutma / Öğrenme Analizi) | Bekliyor |
| **Aşama 4:** TopoFeedback Sorgu Seçici + 6 Yöntemli Karşılaştırmalı Deneyler & Ablasyon | 3. Yöntem (TopoFeedback), 5. Karşılaştırmalı Bulgular & Bileşen Analizi | Bekliyor |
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
| **Colab GPU Domain Shift ($D_0$ vs. $D_{\text{syn}}$) & GNN Öncesi/Sonrası Deneyi** | Colab T4/L4 | — | *Aşama 1 Koşu 2 tamamlandıktan sonra `stage2_colab_gnn_and_styles.ipynb` koşulunca gerçek sayılar buraya işlenecektir.* | Bekliyor |

### Teknik Sorun & İterasyon Günlüğü (Aşama 2 — Parça 1)

| Koşu | Test / İşlem | Gözlenen Hata / Sorun | Kök Neden Analizi | Uygulanan Mühendislik Çözümü | Sonuç |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Koşu 1 (Mimari)** | `PyTorch Geometric` Colab `torch 2.14.1+cu130` uyumluluk analizi | PyG uzantılarının (`torch-scatter`/`torch-sparse`) yeni CUDA sürümlerinde tekerlek (wheel) bulamayıp kaynak derlemede çökme riski | Kat planı grafları küçük (~15–120 düğüm); harici C++/CUDA uzantısı gereksiz kırılganlık yaratıyor | `scatter_reduce_` + `index_add_` ile sıfır harici bağımlılıklı saf PyTorch `PureGATv2Layer` + `TopoGNNEnsemble` yazıldı | Önleyici Çözüm |
| **Koşu 2 (Yerel)** | `pytest -v` (`test_candidate_graph_proposes_gap_bridge_and_refiner_restores_topology`) | `11 passed, 1 failed` — Kırık 9 duvarlı planda `TVR = 0.8667` çıktı, test eşiği `< 0.85` yazıldığı için patladı | `closed_wall_ratio = 6/9 = 0.6667` ve 1 oda hâlâ kapalı olduğu için kompozit TVR `0.8667` olarak doğru hesaplandı | Test eşiği `< 0.90` olarak düzeltildi; GNN rafinasyonu sonrası `0.8667 → 1.0000` ve `rooms: 1 → 2` artışı doğrulandı (**12/12 geçti, 2.11 sn**) | Çözüldü |

### Makale Notları (Aşama 2 — Parça 1 Çıkarımları)
- *Veri Tasarımı Bölümü için:* `sketch_styles.py` ile üretilen 4 sentetik stil yalnızca düşük seviyeli gürültü değil, mimari sembol konvansiyonu kayması (yaylı vs. yaysız kapı, tek vs. çift çizgi duvar, kareli defter) oluşturarak Aşama 3–4'teki *Style-Incremental Active Continual Learning* deneylerine kontrollü bir zemin sağlar; ancak ders hocasının yönlendirmesi doğrultusunda $D_{\text{real}}$ gerçek el çizimlerinden ayrı raporlanacaktır.


