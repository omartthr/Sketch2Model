# Sketch2Model — Akademik Sunum ve Makale Savunma Özeti

- **Hazırlayan:** Omar Taher
- **Tarih:** 2026-12-25
- **Dayanak:** Tüm sayılar ve görseller doğrulanmış gerçek deney çıktılarıdır ([`02_ilerleme_ve_deney_raporu.md`](02_ilerleme_ve_deney_raporu.md)).

---

## 1. Tek Paragraflık Çalışma Özeti (Makale *Abstract* Taslağı)

Mimari kat planı tanıma modelleri çoğunlukla dijital veri setleri (*CubiCasa5K* vb.) üzerinde statik olarak eğitilmekte ve çizgi kalınlığı, tarama veya sembol konvansiyonu değişen el çizimi ya da gerçek dünya taranmış planlarda ciddi performans çöküşü (*domain shift*) yaşamaktadır. Bu çalışmada, 2B mimari kat planlarını düzenlenebilir topoloji grafına (`PlanGraph`) ve 3B mimari modele (`.obj`) dönüştürürken sınırlı kullanıcı düzeltmelerinden **eski bilgilerini unutmadan** öğrenebilen **Sketch2Model** çerçevesi önerilmiştir. Sistem; `BatchNorm`'suz `ConvNeXt-Tiny` + yüksek çözünürlüklü detay skip mimarisi üzerinde omurganın `%99.35`'ini dondurarak yalnızca `%0.65` (`189.7K`) adaptör parametresini günceller, topoloji onarımını 5 üyeli saf PyTorch `TopoGATv2` ensemble ağıyla yapar ve eski stilleri `DER++` logit damıtmalı *Experience Replay* ile korur. Sorgu seçimi için topoloji ihlal etkisi ve temsiliyetle ağırlıklandırılmış gradyan çeşitliliği (**`TopoFeedback v2 / TopoBADGE`**) geliştirilmiştir. Sentetik 4 stilli el çizimi ($D_{\text{syn}}$) ve bundan tamamen ayrı gerçek dünya dış veri seti **`CVC-FP` (122 plan, UAB Barcelona)** üzerinde yapılan deneylerde: (1) yalnızca `30` gerçek plan ve `%0.65` parametreyle `CVC-FP` duvar `F1`'i `%1.7 → %86.0`'a, `mIoU` `%21.5 → %60.1`'e ve topolojik geçerlilik (`TVR`) `%29.6 → %81.7`'ye yükselirken `CubiCasa5K` unutması `%0.71` düzeyinde kalmıştır (`No-Replay` ablasyonunda `%17.26` — **23× azalma**); (2) `DER++` logit damıtması GNN unutmasını **31×** (`0.0411 → 0.0013`) düşürmüştür; (3) gerçek `CVC-FP` verisinde **`TopoFeedback v2`**, literatürün en güçlü aktif seçicisi **`BADGE`**'i dört bütçenin tamamında (`B ∈ {10, 25, 50, 100}`) `+4.5` ile `+8.6` puan geçmiştir.

---

## 2. Hocanın 3 Zorunlu Yönlendirmesine Birebir Uyum Tablosu

| Hocanın Talebi (21 Aralık 2026) | Uygulanan Deneysel Protokol | Doğrulanmış Kanıt |
| :--- | :--- | :--- |
| **1. Sentetik ve gerçek el çizimi verilerini ayrı ayrı değerlendir.** | Sentetik 4 stil ($D_{\text{syn}}$) ve gerçek dünya dış veri **`CVC-FP`** (`122` gerçek plan, `60` adapt / `62` test) tamamen ayrı tablolarda ve ayrı koşularda ölçüldü. | $D_{\text{syn}}$: Tablo 2.1, 3.1–3.4; Gerçek `CVC-FP`: Tablo 4B.1–4B.2 ([`stage4b_real_cvcfp_metrics.json`](stage4b_real_cvcfp/stage4b_real_cvcfp_metrics.json)). |
| **2. Ana deneyleri Oracle ile yap, en iyi iki yöntemi gerçek kullanıcılarla test et.** | 6 strateji × 4 bütçe × 3 seed ana deneyleri deterministik Oracle ile hem $D_{\text{syn}}$ hem `CVC-FP`'de tamamlandı. | Gerçek kullanıcı testi (Aşama 5 Web 2B/3B prototipi) için en güçlü aktif iki yöntem netleşti: **`TopoFeedback v2`** vs. **`BADGE`**. |
| **3. Backbone'u dondur + Adapter + GNN + Experience Replay kullan; unutmayı (`catastrophic forgetting`) deneysel ölç.** | `ConvNeXt` omurgası (`%99.35`) donduruldu; `%0.65` adaptör + 5× `TopoGATv2` + `DER++` Replay kullanıldı; hem CNN hem GNN tarafında `Replay vs. No-Replay` ablasyonu yapıldı. | **CNN (`CVC-FP` $K=15$):** `No-Replay` unutma **`%17.26`** → `Replay` **`%0.75`** (**23× azalma**). **GNN ($D_{\text{syn}}$):** `Naive` unutma **`0.0411`** → `DER++` **`0.0013`** (**31× azalma**). |

---

## 3. Sunumda Gösterilecek 5 Temel Kanıt Kartı (Slayt Akışı)

1. **Slayt 1 — Problem & Literatür Boşluğu:**
   - Dijital plan modelleri (*CubiCasa5K* SCIA'19, *DFPR* ICCV'19, *Lv et al.* CVPR'21, *VectorFloorSeg* CVPR'23) statiktir; *Al-Turki (2023)* yalnızca dijital kutu tespitinde statik AL yapar; *Sketch2BIM (2025)* el çizimini `9B+` MLLM ile tekil olarak düzeltir ama **ağırlık güncelleyip yeni stili kalıcı öğrenmez**; *Vu et al. (2023)* ve *AccuACL (2025)* yalnızca düz sınıflandırmada (`CIFAR`/`TinyImageNet`) çalışır.
   - **Bizim özgün katkımız:** *Mimari 2B/3B Kat Planı Topolojisi + El Çizimi/Dış Veri Stil Kayması + `%0.65` Parametre Verimli Active Continual Learning (`TopoFeedback v2` + `DER++`)*.

2. **Slayt 2 — Gerçek Dünya Çöküşü ve `%0.65` Adapter Kurtarımı (`CVC-FP`):**
   - Görsel göster: [`cvcfp_before_adapter_0_2d.png`](stage4b_real_cvcfp/cvcfp_before_adapter_0_2d.png) (0 duvar, tamamen kör) → [`cvcfp_after_adapter_k30_0_2d.png`](stage4b_real_cvcfp/cvcfp_after_adapter_k30_0_2d.png) → [`cvcfp_after_adapter_k30_0_3d.png`](stage4b_real_cvcfp/cvcfp_after_adapter_k30_0_3d.png) (`125` duvar, `63` açıklık, 3B model).
   - Rakamlar: Sadece `5` gerçek planla `Wall F1`: `%1.7 → %66.4`; `30` planla **`%86.0`**, `mIoU`: `%21.5 → %60.1`, `TVR`: `%29.6 → %81.7`.

3. **Slayt 3 — Catastrophic Forgetting Kanıtı (`Replay` vs. `No-Replay` & `DER++`):**
   - Gerçek `CVC-FP` (`K=15`): `Replay` kapalıyken eski `CubiCasa5K` `%17.26` çöktü (`Door: %19.2 → %3.8`); `Replay` açıkken unutma **`%0.75`** (`23×` daha az).
   - GNN tarafı: `Naive Fine-Tune` (`0.0411`) vs. `ER Only` (`0.0422`) vs. **`DER++` (`0.0013` — `31×` daha az)**.

4. **Slayt 4 — `TopoFeedback v1 → v2` Bilimsel İterasyonu ve Gerçek Veride `BADGE` Zaferi:**
   - Dürüst hikâye: İlk doğrusal formül (`v1`) ham belirsizliğe fazla ağırlık (`w_u=0.40`) verdiği için `BADGE`'in gerisinde kaldı. Kök-neden analizinden **Topoloji-Ağırlıklı Gradyan Çeşitliliği (`v2 / TopoBADGE`)** doğdu:
     - Sentetik `style_c`'de `v1 → v2`: `+4.32` puan `Edge Cls F1`, `6.7×` daha az unutma (`BADGE` ile başa baş).
     - **Gerçek `CVC-FP`'de `TopoFeedback v2`, `BADGE`'i 4 bütçenin tamamında net geçti:** `B=10` (`+5.2p`), `B=25` (`+4.5p`), `B=50` (`+8.6p`, `Graph Edge F1=0.4863`, `TVR=0.9127`), `B=100` (`+6.0p`, `TVR=0.9198`).
   - Görsel göster: [`cvcfp_real_benchmark_curves.png`](stage4b_real_cvcfp/cvcfp_real_benchmark_curves.png).

5. **Slayt 5 — Sıradaki Adım (Aşama 5–6):**
   - Canlı Web 2B Düzeltme + Three.js 3B Uygulaması ve en iyi 2 aktif stratejiyle (`TopoFeedback v2` vs. `BADGE`) gerçek kullanıcı düzeltme süresi ölçümü.

---

## 4. Hocanın Sorabileceği Zor Sorulara Dürüst ve Hazır Yanıtlar

- **Soru 1: *"Statik dijital CubiCasa5K `mIoU` skorunuz (`0.432`) neden Kalervo (2019)'un (`0.575`) altında?"***
  - **Dürüst Yanıt:** *"Haklısınız Hocam, bu çalışmanın iddiası statik dijital CAD segmentasyonunda yeni SOTA kırmak değil. Omurgamız sürekli öğrenmede çökmemesi için `BatchNorm`'suz (`LayerNorm`/`GroupNorm`) ve hafif tutuldu. Asıl bulgumuz, sabit modelin yeni bir veri setinde (`CVC-FP`) `%1.7` duvar F1'e çökerken yalnızca `%0.65` parametre ve `30` planla **`%86.0` duvar F1 ve `%60.1` mIoU**'ya ulaşması ve eskiyi `%0.71` gibi ihmal edilebilir bir kayıpla korumasıdır."*

- **Soru 2: *"Gerçek `CVC-FP` grafiğinde `Random` neden `Edge Cls F1`'de yüksek görünüyor?"***
  - **Dürüst Yanıt:** *"Çok önemli bir gözlem Hocam: Sabit GNN yeni veri setinde çok soğuk başladığı için (`0.266`) rastgele örnekleme yeni dağılımın sınıf oranını yanlılıksız verip ikili kenar sınıflandırmasında hızlı yükseliyor. Ancak **katı geometrik duvar eşleşmesini ölçen `Graph Edge F1`** metriğinde **`TopoFeedback v2` (`0.4863` @ `B=50`)** ve `BADGE` (`0.4902` @ `B=100`), `Random`'ı (`0.4550` / `0.4411`) `+3.1`–`+4.9` puan geçiyor. Yani aktif yöntemler kolay duvarları değil, plan geometrisini gerçekten düzelten kritik duvarları seçiyor; ayrıca `TopoFeedback v2` tüm aktif literatür rakiplerini her bütçede `+4.5`–`+8.6` puan geçiyor."*

- **Soru 3: *"`ossaili/ink_sketch_v1` sonuçlarını neden ana tabloya koymadınız?"***
  - **Dürüst Yanıt:** *"Görsel incelemede bu açık veri setindeki çizimlerin bir kısmının kuşbakışı kat planı değil, dış cephe mimari kroki olduğunu ve SVG ground-truth içermediğini tespit ettik. Bilimsel doğruluğu korumak için nicel gerçek dünya metriklerini tamamen gerçek kuşbakışı kat planı ve SVG içeren **`CVC-FP` (122 plan)** üzerinden raporladık; `ink_sketch_v1`'i yalnızca kareli defter mürekkep dayanıklılığı nitel testi olarak ayrı tuttuk."*

---

## 5. Doğrulanmış Referans Makaleler ve İndirme Linkleri

### A. Özgün Katkımızı ve Farkımızı Kanıtladığımız Doğrudan Rakip Makaleler
1. **BADGE (Ash et al., ICLR 2020)** — *Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds*
   - PDF: https://arxiv.org/pdf/1906.03671.pdf
   - *Sunumda ne diyeceksin:* "Literatürün en güçlü aktif öğrenme algoritması. Gerçek `CVC-FP` verisinde bizim önerdiğimiz **`TopoFeedback v2`**, `BADGE`'i dört bütçenin tamamında (`B=10, 25, 50, 100`) **`+4.5` ile `+8.6` puan** geçti."
2. **Sketch2BIM (2025, `arXiv:2510.20838`)** — *A Multi-Agent Human-AI Collaborative Pipeline to Convert Hand-Drawn Floor Plans to 3D BIM*
   - PDF: https://arxiv.org/pdf/2510.20838
   - *Sunumda ne diyeceksin:* "El çiziminden 3B'ye en yakın güncel çalışma; ama `9B+` parametreli devasa MLLM ajanları kullanıp yalnızca o anki tek çizimi düzeltiyor, **ağırlık güncelleyip yeni stili kalıcı öğrenmiyor**. Biz sadece `%0.65` (`189.7K`) parametre güncelleyerek yeni stili kalıcı öğreniyoruz ve eskiyi unutmuyoruz."
3. **Al-Turki et al. (Nature Scientific Reports, 2023)** — *The power of progressive active learning in floorplan images for energy assessment*
   - Açık Erişim Makale & PDF: https://www.nature.com/articles/s41598-023-42276-x (DOI: https://doi.org/10.1038/s41598-023-42276-x)
   - *Sunumda ne diyeceksin:* "Kat planında Active Learning kullanan tek doğrudan çalışma; ama sadece dijital planda YOLOv5 kutu tespiti yapıyor. Topoloji grafı, el çizimi alan kayması, sürekli öğrenme ve unutma ölçümü yok."
4. **Vu et al. (2023, `arXiv:2305.03923`)** — *Active Continual Learning: On Balancing Knowledge Retention and Learnability*
   - PDF: https://arxiv.org/pdf/2305.03923
   - *Sunumda ne diyeceksin:* "Active Continual Learning'i tanımlayan referans benchmark; ancak sadece düz sınıflandırma (`CIFAR`/`20News`) üzerinde. Yapısal 2B kat planı grafına ve mimari topolojiye ilk taşıyanlardan biriyiz."
5. **AccuACL (Park et al., 2025, `arXiv:2501.14278`)** — *Active Learning for Continual Learning: Keeping the Past Alive in the Present*
   - PDF: https://arxiv.org/pdf/2501.14278
   - *Sunumda ne diyeceksin:* "En güncel ACL çalışması, Fisher tabanlı seçim yapıyor; yine yalnızca düz görüntü sınıflandırmasında (`CIFAR/TinyImageNet`) test edilmiş, mimari graf/segmentasyon yok."

### B. İlk Başta Referans Aldığımız Temel Veri Seti ve Kat Planı Makaleleri
6. **CubiCasa5K (Kalervo et al., SCIA 2019)** — *CubiCasa5K: A Dataset and an Improved Multi-Task Model for Floorplan Image Analysis*
   - PDF: https://arxiv.org/pdf/1904.01920
   - *Rolü:* Ana dijital ön eğitim veri setimiz ($D_0$, 4.200/400) ve çok-görevli segmentasyon çıkış noktamız.
7. **CVC-FP (de las Heras et al., IJDAR 2015)** — *CVC-FP and SGT: a new database for structural floor plan analysis and its groundtruthing tool*
   - Makale (Springer DOI): https://doi.org/10.1007/s10032-014-0236-5 | Veri Seti Sayfası: https://dag.cvc.uab.es/dataset/cvc-fp-database-for-structural-floor-plan-analysis/
   - *Rolü:* Gerçek dünya dış veri benchmark'ımız (122 taranmış/çizilmiş gerçek plan, 4+ gerçek stil).
8. **Raster-to-Vector (Liu et al., ICCV 2017)** — *Raster-to-Vector: Revisiting Floorplan Transformation*
   - PDF: https://openaccess.thecvf.com/content_ICCV_2017/papers/Liu_Raster-To-Vector_Revisiting_ICCV_2017_paper.pdf
   - *Rolü:* Köşe/kavşak (*junction*) tespiti + vektörel 2B/3B dönüşüm fikrinin temel klasiği (statik dijital).
9. **DFPR (Zeng et al., ICCV 2019)** — *Deep Floor Plan Recognition Using a Multi-Task Network with Room-Boundary-Guided Attention*
   - PDF: https://openaccess.thecvf.com/content_ICCV_2019/papers/Zeng_Deep_Floor_Plan_Recognition_Using_A_Multi-Task_Network_With_ICCV_2019_paper.pdf (arXiv: https://arxiv.org/abs/1908.11025)
   - *Rolü:* Oda + duvar sınırını birlikte öğrenen çok-görevli mimari referansı (statik dijital).
10. **Lv et al. (CVPR 2021)** — *Residential Floor Plan Recognition and Reconstruction*
    - CVF Sayfası & PDF: https://openaccess.thecvf.com/content/CVPR2021/html/Lv_Residential_Floor_Plan_Recognition_and_Reconstruction_CVPR_2021.html
    - *Rolü:* 2B plandan 3B rekonstrüksiyonun yüksek doğruluklu statik dijital referansı (el çizimi / CL yok).
11. **VectorFloorSeg (Yang et al., CVPR 2023)** — *VectorFloorSeg: Two-Stream Graph Attention Network for Vectorized Roughcast Floorplan Segmentation*
    - PDF: https://openaccess.thecvf.com/content/CVPR2023/papers/Yang_VectorFloorSeg_Two-Stream_Graph_Attention_Network_for_Vectorized_Roughcast_Floorplan_Segmentation_CVPR_2023_paper.pdf
    - *Rolü:* Kat planında Graph Attention (GNN) kullanımının güçlü referansı; ancak hazır vektör CAD ister, ham el çiziminden öğrenmez.

### C. Kendi ML Mimarimizi Kurarken Referans Aldığımız 3 Çekirdek Yöntem Makalesi
12. **ConvNeXt (Liu et al., CVPR 2022)** — *A ConvNet for the 2020s* (`LayerNorm`'lu BatchNorm'suz görsel omurgamız)
    - PDF: https://arxiv.org/pdf/2201.03545.pdf
13. **GATv2 (Brody et al., ICLR 2022)** — *How Attentive are Graph Attention Networks?* (5 üyeli saf PyTorch `TopoGATv2` topoloji ağımız)
    - PDF: https://arxiv.org/pdf/2105.14491
14. **DER++ (Buzzega et al., NeurIPS 2020)** — *Dark Experience for General Continual Learning: a Strong, Simple Baseline* (GNN unutmasını `31×` azaltan logit damıtmalı replay mekanizmamız)
    - PDF: https://arxiv.org/pdf/2004.07211

