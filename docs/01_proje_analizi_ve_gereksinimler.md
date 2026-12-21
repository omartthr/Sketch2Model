# Proje Analizi ve Gereksinim Dokümanı — Sketch2Model

## 1. Proje Kimliği ve Kapsamı

| Özellik | Açıklama |
| :--- | :--- |
| **Proje Adı** | **Sketch2Model** |
| **Araştırma Alanı** | Bilgisayarlı Görü (2B/3B Mimari Plan Analizi), Graf Sinir Ağları (GNN), Active Learning & Continual Learning (Active Continual Learning) |
| **Bağlam ve Hedef** | Machine Learning dersi araştırma projesi + deneysel sonuçlarla doğrulanması hâlinde akademik makale ve çalışan Web/Mobil 2B-3B prototip |
| **Temel Araştırma Sorusu** | *"Bir makine öğrenmesi modeli, kullanıcıdan aldığı sınırlı sayıdaki kısmi düzeltmeyi kullanarak daha önce karşılaşmadığı el çizimi mimari plan tarzlarına uyum sağlayabilir mi ve bunu yaparken önceki öğrendiklerini koruyabilir mi?"* |
| **Önerilen Yöntem (Hipotez)** | **TopoFeedback:** Mimari topoloji ihlallerini, model belirsizliğini ve stil/temsil yoğunluğunu birleştiren sorgu seçimi + kısmi etiketli Sürekli Öğrenme *(henüz deneysel olarak doğrulanmamıştır)* |

---

## 2. Projenin İki Temel Amacı

### A. Akademik / Bilimsel Amaç (Öncelikli Çekirdek)
Kullanıcının mevcut kat planını düzeltmesi (*tekil düzeltme*) ile modelin bu düzeltmeden öğrenerek **gelecekteki görülmemiş el çizimlerinde performansını artırması** (*sürekli öğrenme*) birbirinden ayrı süreçlerdir. Bu çalışmanın temel bilimsel odağı ikinci süreci ölçmek ve geliştirmektir:

1. **Verimli Sorgu Seçimi (Active Learning):** Kullanıcıya rastgele veya yalnızca piksel belirsizliğine göre değil; **topolojik etki** (kapanmayan oda, kopuk duvar ucu, duvarsız kapı) ve **temsil yoğunluğu** dikkate alınarak en yüksek öğrenme getirili bölgelerin sorulması.
2. **Unutmadan ve Kısmi Düzeltmeyle Öğrenme (Continual Learning):** Kullanıcının yalnızca birkaç kapı/duvarı düzelttiği *kısmi etiketli (partial feedback)* güncellemelerde, modelin yeni çizim stillerine adapte olurken eski stilleri unutmaması (*catastrophic forgetting* önleme) ve dokunulmayan bölgelerdeki hataları pekiştirmemesi (*confirmation bias* önleme).

### B. Mühendislik / Uygulama Amaçları (Aşamalı Ürünleştirme)
1. **Öncelik 1 — Web Uygulaması (ML Çekirdeği Doğrulandıktan Sonra):** El çizimi yükleme, 2B vektör kat planı düzenleme, belirsiz/topolojik hatalı bölgeleri görsel olarak vurgulama, kullanıcı düzeltmelerini öğrenme belleğine kaydetme ve 2B plandan anlık **Three.js 3B mimari model** üretme.
2. **Öncelik 2 — Mobil Uygulama (Flutter — Son Aşama):** Aynı FastAPI backend servisine bağlanarak telefon kamerasıyla çizim tarama, geri bildirim verme ve 2B/3B önizleme.

> [!IMPORTANT]
> **Kapsam Koruma Kuralı:** Öncelik, çalışan ve istatistiksel olarak ölçülebilir ML çekirdeğindedir. Mobil uygulama ve kapsamlı ürün özellikleri, ML karşılaştırma deneyleri tamamlanmadan geliştirme odağını bölmeyecek şekilde son faza yerleştirilmiştir.

---

## 3. Literatür Çerçevesi ve Özgünlük Konumlandırması

Aşağıdaki tablo, **literatürde kanıtlanmış mevcut çalışmalar** ile **bu projenin test edilecek hipotezlerini** net biçimde ayırır:

| Alan | Doğrulanmış Mevcut Çalışmalar | Bu Projedeki Rolü / Özgünlük Sınırı |
| :--- | :--- | :--- |
| **Kat Planı Tanıma & Vektörleştirme** | *Raster-to-Vector* (Liu et al., ICCV 2017); *CubiCasa5K* (Kalervo et al., SCIA 2019, `arXiv:1904.01920`); *FloorPlanCAD* (Fan et al., ICCV 2021, `arXiv:2111.15438`); *MSD* (van Engelenburg et al., ECCV 2024, `arXiv:2407.17475`) | Dijital planlarda köşe (junction) + segmentasyon + vektör/graf çıkarımı kanıtlanmıştır. Biz bu temeli el çizimi stil kayması ve topolojik rafinasyon için temel motor olarak kullanacağız. |
| **El Çizimi → 3B BIM / HITL** | *Sketch2BIM* (`arXiv:2510.20838`) MLLM + çoklu ajan ile el çiziminden 3B BIM üretiminde HITL kullanmaktadır. | "El çiziminden HITL ile 3B üretim" tek başına özgün değildir. Bizim odağımız MLLM promptlama değil, **ağırlık/adaptör güncelleyerek yeni çizim stillerini kalıcı öğrenen hafif ML çekirdeğidir**. |
| **Active Learning (Belirsizlik + Çeşitlilik / Fayda)** | *BADGE* (Ash et al., ICLR 2020), *Expected Error Reduction (EER)*, *Expected Model Change (EMC)* | "Sadece entropi değil, çeşitlilik ve öğrenme faydası" fikri literatürde mevcuttur. Bu nedenle **BADGE** zorunlu güçlü karşılaştırma yöntemi (baseline) olarak deneylere eklenmiştir. |
| **Active Continual Learning (ACL)** | Vu et al. (2023, `arXiv:2305.03923`), *AccuACL* (Park et al., 2025, `arXiv:2501.14278`) | AL + CL birleşimi yerleşik bir alt alandır. **Test edilecek özgünlük hipotezimiz:** Mimari kat planlarına özgü *topolojik geçerlilik kısıtlarının* hem sorgu seçimine (**TopoFeedback**) hem de *kısmi etiketli* sürekli öğrenmeye doğrudan entegre edilmesinin standart ACL/AL yöntemlerine kıyasla daha yüksek düzeltme verimliliği sağlayıp sağlamadığıdır. |

---

## 4. Sistem ve ML Mimarisi Kararları

### 4.1. Temel Mimari Sadeleştirmeleri (Teknik Risk Azaltma)
Başlangıçtaki kavramsal tasarımdaki riskli noktalar aşağıdaki mühendislik kararlarıyla sadeleştirilmiştir:

1. **U-Net + YOLO İkilisinin Yerine Tek Birleşik Çok-Görevli (Multi-Task) Omurga:**
   - İki ayrı görsel ağı ayrı eğitip birleştirmek ve her ikisini birden Continual Learning ile güncellemek yüksek hata yayılımı ve senkronizasyon riski taşır.
   - Bunun yerine `LayerNorm` / `GroupNorm` tabanlı tek bir görsel omurga (küçük batch'li CL güncellemelerinde `BatchNorm` çökmesini önlemek için) + hafif başlıklar (duvar/oda segmentasyonu, köşe/kavşak heatmap'i, kapı/pencere sembol tahmini) kullanılacaktır.
2. **GNN'in Doğru Rolü (Aday Graf Rafinasyonu):**
   - GNN yoktan duvar üretemez. İlk aşamada köşe ve segment adaylarından *fazlasıyla aday içeren (over-complete)* bir 2B graf oluşturulacak; GNN (`GATv2` / `GINE`) kopuk duvar uçlarını birleştirme (*link prediction*) ve aday sembol/kenar doğrulama (*node/edge classification*) görevini üstlenecektir.
3. **Parametre Verimli Sürekli Öğrenme (Frozen Backbone + Adapter/GNN + DER++):**
   - 5–20 kısmi kullanıcı düzeltmesiyle tüm görsel omurgayı güncellemek overfitting ve felaket unutma (*catastrophic forgetting*) doğurur.
   - Görsel omurga dondurulup yalnızca hafif **Adapter/LoRA + GNN/Sınıflandırıcı kafaları**, **Experience Replay / DER++** belleği ve yalnızca düzeltilmiş bölgelere uygulanan **Maskelenmiş Kayıp (Masked Loss)** ile güncellenecektir.
4. **3B Model Üretimi (Deterministik Geometrik Ekstrüzyon):**
   - Temizlenmiş 2B vektör ve topoloji JSON'u doğrudan **Trimesh / Three.js** ile 3B duvar/kapı/pencere geometrisine yükseltilerek (`.glb` / canlı sahne) milisaniyeler içinde %100 düzenlenebilir 3B model üretilecektir.

### 4.2. Uçtan Uca Veri Akışı

```mermaid
flowchart TD
    Input["El Çizimi / Fotoğraf Girdisi"] --> Pre["OpenCV Ön İşleme (Perspektif & Kontrast)"]
    Pre --> Vision["Birleşik 2B Görsel Omurga (Dondurulmuş + Adapter)"]
    Vision --> Cand["Aday Köşe / Duvar / Sembol Vektörleştirici"]
    Cand --> GNN["Topolojik GNN Rafinasyonu (GATv2 + Belirsizlik Ensemble)"]
    GNN --> Topo["Topolojik Kısıt & Geçerlilik Analizi"]
    Topo --> Query["TopoFeedback Sorgu Seçici (U + T + R Skoru)"]
    Query --> HITL["Kullanıcı / Simüle Oracle Kısmi Düzeltmesi"]
    HITL --> Replay["Öğrenme Belleği (Experience Replay Buffer)"]
    Replay --> CL["Masked Loss + DER++ Güncellemesi (Adapter & GNN)"]
    CL -.-> Vision
    CL -.-> GNN
    Topo --> Out2D["Düzenlenebilir 2B Vektör Plan (JSON)"]
    Out2D --> Out3D["Deterministik 3B Mimari Model (Three.js / GLB)"]
```

---

## 5. Veri Setleri ve Stil Kayması (Domain Shift) Stratejisi

| Veri Katmanı | Kaynak | Kullanım Amacı |
| :--- | :--- | :--- |
| **$D_0$ (Temel Ön Eğitim)** | **CubiCasa5K** *(5.000 etiketli SVG kat planı)* | Temel duvar, oda, kapı, pencere ve köşe temsillerinin öğrenilmesi |
| **$D_{\text{syn}}$ (Kontrollü Stil Kayması)** | CubiCasa5K vektörlerinden üretilen 4–5 farklı sentetik el çizimi stili *(tek çizgi, çift çizgi, kurşun kalem dokusu, kesikli/yay kapı konvansiyonları, el titremesi, kâğıt ızgarası & gölge)* | Tekrarlanabilir *Style-Incremental* deneyler ve bileşen analizi (*ablation*) |
| **$D_{\text{real}}$ (Gerçek El Çizimi Benchmark)** | Farklı kişilerden (hedef: 10–15 kişi) toplanıp etiketlenecek 50–150 gerçek kâğıt-kalem kat planı | Sentetik önyargıyı ortadan kaldırmak ve gerçek dünya genellemesini kanıtlamak |

---

## 6. Karşılaştırılacak Yöntemler ve Değerlendirme Metrikleri

### 6.1. Karşılaştırılacak 6 Yöntem (Aynı Düzeltme Bütçesi $B$ Altında)
1. **Fixed (Static Baseline):** Kullanıcı geri bildiriminden öğrenmeyen sabit model.
2. **Random Query + CL:** Rastgele seçilen bölgeler için kullanıcı düzeltmesi alıp öğrenen model.
3. **Uncertainty (Entropy / Ensemble Variance) + CL:** Yalnızca model belirsizliğine göre sorgu seçen klasik Active Learning.
4. **BADGE + CL:** Literatürden güçlü belirsizlik + gradyan çeşitliliği tabanlı Active Learning baseline'ı (Ash et al., ICLR 2020).
5. **Topology-Only + CL:** Yalnızca topolojik çelişkilere (açık duvar ucu, kapanmayan oda, duvarsız kapı) göre sorgu seçen model.
6. **TopoFeedback (Önerilen — Hipotez):** Belirsizlik $U(i)$, Topolojik Etki $T(i)$ ve Temsil Yoğunluğu/Çeşitliliği $R(i)$ bileşenlerini birleştiren sorgu seçimi + Masked CL.

### 6.2. Ölçülecek Nicel Metrikler
- **Tespit / Segmentasyon:** Precision, Recall, F1 Score, mIoU (Duvar, Kapı, Pencere, Oda).
- **Topoloji ve Graf:** `Graph Edge F1`, `Topological Validity Rate` (kapalı oda oranı, duvara bağlı açıklık oranı, serbest uç duvar ihlal oranı).
- **Sürekli Öğrenme & Verimlilik:** `Learning Gain` (yeni stillerdeki F1 / Edge F1 artışı), `Forgetting Rate` (eski stillerdeki performans kaybı), `Correction Efficiency` (birim düzeltme başına kazanç, bütçe eğrisi $B \in \{10, 25, 50, 100\}$).
- **Sistem & Kullanılabilirlik:** Çıkarım/güncelleme süresi (sn), RAM/VRAM (MB), ve (son faz kullanıcı çalışmasında) ortalama kullanıcı düzeltme süresi.

### 6.3. Deney Protokolü
- **Ana Kıyaslama:** Etiketli $D_{\text{syn}}$ ve $D_{\text{real}}$ üzerinde tekrarlanabilir **simüle edilmiş oracle (otomatik düzeltme)** döngüsü ile 6 yöntem $\times$ çoklu bütçe $\times$ en az 3 farklı rastgele tohum (*seed*).
- **Bileşen Analizi (Ablation):** TopoFeedback içindeki $U$, $T$, $R$ terimlerinin ve Masked Loss / Replay Buffer bileşenlerinin tek tek çıkarılarak etkisinin ölçülmesi.
- **Kullanıcı Testi (İkincil):** En iyi 2 yöntem arasında sınırlı katılımcı grubuyla düzeltme süresi ölçümü.

---

## 7. Donanım ve Hibrit Çalıştırma Stratejisi

| Ortam | Donanım Özellikleri | Sorumluluk |
| :--- | :--- | :--- |
| **Yerel Geliştirme PC** | Windows 11, Intel Core i5-1235U, 7.73 GB RAM, CUDA GPU yok, Python `3.11.9` | Kod geliştirme, OpenCV ön işleme, vektör/graf şemaları, topoloji kontrolü, birim testleri, FastAPI backend ve Web 2B/3B arayüz |
| **Google Colab / Bulut GPU** | NVIDIA T4 (15–16 GB VRAM) veya L4 | CubiCasa5K baseline eğitimi, GNN + Adapter Continual Learning deneyleri, 6 yöntemli çoklu seed benchmark koşuları |

---

## 8. Aşamalı Geliştirme Yol Haritası

| Aşama | Hedeflenen Problem | Temel Çıktılar | Geçiş / Başarı Testi |
| :--- | :--- | :--- | :--- |
| **Aşama 0** | Kapsam, mimari, literatür ve raporlama altyapısını netleştirme | `docs/01_...`, `docs/02_...`, proje iskeleti, bağımlılık dosyaları | Doküman ve şema tutarlılığı |
| **Aşama 1** | Görüntüden 2B plan ve topoloji grafı çıkaran ilk çalışan baseline motoru kurma | OpenCV ön işleme, CubiCasa5K yükleyici, temel 2B model, vektörleştirici (`plan_graph.json`), stres testi | Birim testleri + CubiCasa5K F1/IoU, `Graph Edge F1`, `Topological Validity Rate` |
| **Aşama 2** | El çizimi stil kayması benchmark'ı ve GNN topolojik rafinasyon katmanı | Sentetik el çizimi üreteci ($D_{\text{syn}}$), gerçek el çizimi test seti ($D_{\text{real}}$), `GATv2` rafinasyon modeli | GNN öncesi vs. sonrası `Graph Edge F1` ve `Topological Validity Rate` ölçümü |
| **Aşama 3** | Kısmi düzeltmeli Sürekli Öğrenme (Adapter/GNN + Replay + Masked Loss) | Continual Learning güncelleme motoru ve unutma/öğrenme ölçüm hattı | Yeni stilde `Learning Gain`, eski stilde düşük `Forgetting Rate` |
| **Aşama 4** | TopoFeedback sorgu seçici ve 6 yöntemli kapsamlı akademik benchmark + ablation | `TopoFeedback`, `BADGE`, `Entropy`, `Topology`, `Random` kıyaslama tabloları ve grafikleri | 3+ seed ile adil bütçe eğrileri ve istatistiksel karşılaştırma |
| **Aşama 5** | Çalışan Web + 2B Düzeltme + 3B Three.js Prototipi (FastAPI + Next.js) | Uçtan uca web demosu, 2B/3B görselleştirme, canlı düzeltme kaydı | Uçtan uca API/UI entegrasyon testleri + opsiyonel kullanıcı düzeltme süresi testi |
| **Aşama 6** | Mobil Uygulama (Flutter — Kamera + 2B/3B) ve Makale Derlemesi | Ortak FastAPI'ye bağlı Flutter istemcisi + tam makale taslağı | Uçtan uca demo ve makale bulgu bütünlüğü |
