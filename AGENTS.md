---
description: Sketch2Model aşamalı geliştirme, akademik ilerleme/deney raporlaması ve bilimsel çalışma kuralları.
---

# Sketch2Model — Çalışma ve Raporlama Kuralları

## 1. Aşamalı Geliştirme Prensibi
- Proje **aşama aşama** ilerler. Bir aşamaya başlarken:
  1. Hangi problemin çözüleceği,
  2. Hangi çıktıların üretileceği,
  3. Başarının nasıl ölçülüp test edileceği açıkça tanımlanır.
- Mevcut aşama test edilip raporlanmadan bir sonraki aşamaya geçilmez.
- Kapsamı gereksiz yere büyüten ekstra algoritma veya teknolojiler eklenmez; öncelik çalışan, ölçülebilir ve akademik olarak savunulabilir ML çekirdeğindedir.

## 2. Zorunlu Akademik Raporlama Düzeni
Proje boyunca `docs/` altında iki ana doküman güncel tutulur:

1. `docs/01_proje_analizi_ve_gereksinimler.md`: Proje kapsamı, mimari kararlar, veri setleri, karşılaştırılacak yöntemler, değerlendirme metrikleri ve aşamalı yol haritası.
2. `docs/02_ilerleme_ve_deney_raporu.md`: **Makale taslak kaynağı**. Her aşama tamamlandığında aşağıdaki yapıda güncellenir:
   - **Makale Bölüm Eşleştirme Haritası** (hangi aşamanın makalenin hangi bölümünü beslediği ve güncel durumu).
   - **Aşama Hedefi, Yöntem ve Uygulanan Adımlar** (hiperparametreler, donanım, kütüphane sürümleri dahil).
   - **Elde Edilen Sonuçlar ve Nicel Metrik Tabloları** (gerçek deney çıktılarıyla; tahmin veya uydurma sayı yazılmaz).
   - **Zorunlu Teknik Sorun & İterasyon Günlüğü:** Yalnızca başarılı final sonuçları değil; **başarısız denemeler/koşular, karşılaşılan teknik hatalar, kök neden analizleri ve uygulanan mühendislik çözümleri** kronolojik bir **İterasyon Günlüğü Tablosu** (`Koşu 1`, `Koşu 2`, ... → `Final`) ve maddeli kök-neden özeti olarak istisnasız kaydedilir.
   - **Makale Notları:** İlgili aşamanın makalenin *Yöntem / Bulgular / Tartışma ve Kısıtlar* bölümlerine katkısı.

## 3. Bilimsel ve Teknik Dürüstlük Kuralları
- Kullanıcının fikirlerini yalnızca onaylama; teknik olarak zayıf, riskli veya mantıksız noktaları açıkça belirt.
- Akademik özgünlük konusunda varsayımda bulunma; mevcut çalışmaları araştır ve doğrulanmış kaynaklarla göster.
- Literatürdeki kanıtlanmış sonuçlar ile bu projenin henüz test edilmemiş hedeflerini/hipotezlerini her zaman net biçimde ayır.
- Deney sonuçları elde edilmeden başarı veya üstünlük iddiasında bulunma.

## 4. Donanım ve Çalıştırma Farkındalığı
- Yerel geliştirme ortamı CPU ağırlıklı ve kısıtlı RAM'lidir; ağır PyTorch eğitimleri ve deney koşuları **Google Colab / Bulut GPU (T4/L4)** ile hibrit olarak planlanır.
- Yerel tarafta OOM veya uyumsuz paket riskine karşı hafif ön kontroller ve tekrarlanabilir CLI/notebook akışları tercih edilir.
