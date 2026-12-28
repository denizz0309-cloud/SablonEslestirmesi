
# Şablon Eşleştirme (Template Matching)

## Projenin Amacı

Bu proje, Görüntü İşleme dersi kapsamında C++ ve OpenCV kullanılarak geliştirilmiştir. Görüntülerde şablon eşleştirme, endüstriyel parça kontrolü, video üzerinden nesne sayımı ve eşik analizi gerçekleştirilmiştir.

## Kullanılan Teknolojiler

- C++17
- OpenCV 4.14.0
- Microsoft Visual Studio 2022
- Release / x64
- JSON, CSV, PNG ve MP4

## Gerçekleştirilen Görevler

### 1. Altı Farklı Şablon Eşleştirme Yöntemi

- TM_SQDIFF
- TM_SQDIFF_NORMED
- TM_CCORR
- TM_CCORR_NORMED
- TM_CCOEFF
- TM_CCOEFF_NORMED

Altı yöntemin tamamı doğru parçayı tespit etmiştir. Eşleştirme sonuçları ve skor haritaları kaydedilmiştir.

### 2. Fikstür Doluluk ve Kusur Kontrolü

TM_CCOEFF_NORMED ve NMSBoxes kullanılarak parçalar tespit edilmiştir. Ek yön ve delik kontrolleriyle doğru, boş, ters/eğik ve kusurlu cepler sınıflandırılmıştır.

Her iki fikstürde de 24/24 doğru sınıflandırma elde edilmiştir.

### 3. Manuel SSD ve NCC

SSD ve NCC algoritmaları C++ ile manuel olarak geliştirilmiş, OpenCV fonksiyonlarıyla karşılaştırılmıştır.

Çalışma süreleri, skor haritalarındaki farklar ve eşleştirme konumları incelenmiştir. Manuel yöntemler ve OpenCV aynı doğru eşleştirme konumlarını bulmuştur.

### 4. Videoda Parça Sayımı

Konveyör videolarındaki parçalar takip edilmiş ve x = 480 çizgisini soldan sağa geçen hedefler bir kez sayılmıştır.

| Video | Gerçek Sayı | Bulunan Sayı (0,8 eşik) |
|---|---:|---:|
| Kolay | 19 | 19 |
| Zor | 14 | 14 |

### 5. Eşik ve Şablon Analizi

Zor konveyör videosunda farklı eşik değerleri denenmiştir.

| Eşik | Sayılan | Doğru Hedef | Kaçan | Yanlış Sayım |
|---|---:|---:|---:|---:|
| 0,5 | 21 | 14 | 0 | 7 |
| 0,6 | 18 | 14 | 0 | 4 |
| 0,7 | 18 | 14 | 0 | 4 |
| 0,8 | 14 | 14 | 0 | 0 |
| 0,9 | 10 | 10 | 4 | 0 |

Deney sonucunda konveyör şablonu için en başarılı eşik değerinin 0,8 olduğu görülmüştür.

## Örnek Çıktılar

![Altı Şablon Eşleştirme Yöntemi](Ciktilar/1_Alti_Yontem.png)

![Skor Haritaları](Ciktilar/1_Skor_Haritalari.png)

## Proje Dosyaları

- `main.cpp` — C++ kaynak kodu
- `template_matching_veri_seti/` — Veri seti
- `Ciktilar/` — Görseller, videolar ve analiz sonuçları
- `SablonEslestirme_Rapor.docx` — Proje raporu
- `SablonEslestirmesi.sln` — Visual Studio çözüm dosyası

## Projeyi Çalıştırma

1. Projeyi bilgisayarınıza indirin.
2. Visual Studio ile çözüm dosyasını açın.
3. OpenCV kütüphane ayarlarını yapın.
4. main.cpp içerisindeki DATASET_PATH değişkenini kendi veri seti klasörünüze göre düzenleyin.
5. Release ve x64 yapılandırmasını seçerek programı çalıştırın.

Sonuçlar Ciktilar klasörüne otomatik olarak kaydedilecektir.

## Sonuç

Şablon eşleştirme yöntemleri başarıyla uygulanmış, manuel algoritmalar OpenCV ile karşılaştırılmış ve farklı koşullarda nesne tespiti gerçekleştirilmiştir.

## Geliştirici

Deniz - Bilgisayar Mühendisliği

Görüntü İşleme Dersi Projesi
