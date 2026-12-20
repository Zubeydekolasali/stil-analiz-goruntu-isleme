# YSA ile Vücut Tipi – Değerlendirme Raporu

Eğitim: 4000 örnek · Test: 1000 örnek (eğitimde hiç görülmemiş) · 400 epoch · öğrenme oranı 0,05.
Etiketler kural tabanlı sınıflandırıcıdan geldiği için bu sonuçlar YSA'nın kuralları ne kadar iyi öğrendiğini gösterir; gerçek insanlarda doğruluk ölçülmemiştir.

## Model sürümleri

| Sürüm | Doğruluk | Makro F1 | Son kayıp |
|---|---|---|---|
| v1: tek gizli katman (8) | %98.3 | 0.980 | 0.0412 |
| v2: iki gizli katman (16, 8) – Hafta 11 yapısı | %98.9 | 0.987 | 0.0163 |

Seçilen: **v2: iki gizli katman (16, 8) – Hafta 11 yapısı**

## Sınıf bazında (seçilen model)

| Sınıf | Kesinlik | Duyarlılık | F1 |
|---|---|---|---|
| Kum Saati | 0.984 | 0.992 | 0.988 |
| Armut (Üçgen) | 0.995 | 0.979 | 0.987 |
| Ters Üçgen | 0.994 | 0.997 | 0.996 |
| Dikdörtgen | 0.982 | 0.974 | 0.978 |
| Elma (Oval) | 0.983 | 0.991 | 0.987 |

## Karmaşıklık matrisi (satır: gerçek, sütun: tahmin)

| | Kum Saati | Armut (Üçgen) | Ters Üçgen | Dikdörtgen | Elma (Oval) |
|---|---|---|---|---|---|
| Kum Saati | 122 | 0 | 1 | 0 | 0 |
| Armut (Üçgen) | 1 | 184 | 0 | 0 | 3 |
| Ters Üçgen | 0 | 0 | 345 | 0 | 1 |
| Dikdörtgen | 1 | 1 | 1 | 112 | 0 |
| Elma (Oval) | 0 | 0 | 0 | 2 | 226 |

## Ölçüm gürültüsü (oranlara σ = 0,02 eklendi)

| Yöntem | Gürültüsüz etiketle uyum |
|---|---|
| Kural tabanlı | %90.9 |
| YSA | %91.4 |

YSA'nın yanlış tahminlerinde ortalama olasılık: 0.93; doğru tahminlerinde: 0.99. Fark küçük olduğu için YSA olasılığı tek başına güvenilir bir güven skoru sayılmaz; uygulamada kural sonucunun yanında ikinci görüş olarak gösterilir.
