# Sketch2Model

El çizimi mimari kat planlarını 2B vektör/topoloji grafına ve düzenlenebilir 3B mimari modellere dönüştüren; **Active Continual Learning** (kullanıcı düzeltmelerinden eski bilgilerini unutmadan öğrenme) ve **TopoFeedback** (topoloji farkındalıklı sorgu seçimi) yaklaşımlarını bilimsel deneylerle araştıran makine öğrenmesi projesi.

---

## Araştırma Odağı

- **Temel Soru:** Bir ML modeli, sınırlı sayıdaki kısmi kullanıcı düzeltmesini kullanarak görülmemiş el çizimi mimari plan stillerine uyum sağlayabilir mi ve eski öğrendiklerini koruyabilir mi?
- **Karşılaştırılacak 6 Yöntem:** `Fixed Baseline`, `Random + CL`, `Uncertainty (Entropy/Ensemble) + CL`, `BADGE + CL`, `Topology-Only + CL`, `TopoFeedback (Önerilen Hipotez)`.
- **Hibrit Donanım Düzeni:** Yerel PC (`CPU` — geliştirme, ön işleme, vektör/topoloji, birim testleri, Web/API) + **Google Colab GPU (`T4/L4`)** (PyTorch/GNN eğitimi ve çoklu seed benchmark deneyleri).

---

## Proje Dizin Yapısı (Planlanan)

```text
Sketch2Model/
├── AGENTS.md                       # Aşamalı geliştirme & akademik raporlama kuralları
├── ai_engine/                      # Ön işleme, 2B tanıma, vektörleştirme, GNN, ACL & TopoFeedback
├── docs/
│   ├── 01_proje_analizi_ve_gereksinimler.md
│   └── 02_ilerleme_ve_deney_raporu.md
├── notebooks/                      # Google Colab GPU eğitim ve deney defterleri
├── tests/                          # Yerel CPU birim ve şema testleri
├── requirements-local.txt          # Yerel CPU geliştirme bağımlılıkları
├── requirements-colab.txt          # Google Colab T4/L4 GPU bağımlılıkları
└── README.md
```

---

## Aşamalı Yol Haritası

| Aşama | Kapsam | Durum |
| :--- | :--- | :---: |
| **Aşama 0** | Proje Analizi, Literatür Çerçevesi, Mimari Kararlar & Raporlama Altyapısı | Tamamlandı |
| **Aşama 1** | OpenCV Ön İşleme + CubiCasa5K Baseline 2B Plan Tanıma & Vektörleştirme Motoru | Sırada |
| **Aşama 2** | El Çizimi Stil Kayması Benchmark'ı ($D_{\text{syn}}, D_{\text{real}}$) & GNN Topoloji Rafinasyonu | Bekliyor |
| **Aşama 3** | Kısmi Düzeltmeli Sürekli Öğrenme (Adapter/GNN + DER++ + Masked Loss) | Bekliyor |
| **Aşama 4** | TopoFeedback Sorgu Seçici + 6 Yöntemli Karşılaştırmalı Benchmark & Ablasyon | Bekliyor |
| **Aşama 5** | Web 2B Düzeltme + 3B Three.js Prototipi (`FastAPI` + `Next.js`) | Bekliyor |
| **Aşama 6** | Mobil Uygulama (`Flutter`) & Akademik Makale Derlemesi | Bekliyor |

---

## Dokümantasyon

- [Proje Analizi ve Gereksinim Dokümanı](docs/01_proje_analizi_ve_gereksinimler.md)
- [İlerleme, Deney ve Sonuç Raporu (Makale Taslak Kaynağı)](docs/02_ilerleme_ve_deney_raporu.md)
