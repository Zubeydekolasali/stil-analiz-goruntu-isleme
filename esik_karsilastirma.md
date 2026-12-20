# Sabit eşik ve Otsu eşikleme karşılaştırması

Her fotoğraf 9 koşulda analiz edildi (temel, karanlık, parlak, sarı/mavi ışık, ±7° eğim, uzak, bulanık).

| Yöntem | Ölçülebilen koşul | Vücut tipi tutarlılığı | omuz/kalça σ |
|---|---|---|---|
| sabit | 9.0/9 | %96 | 0.020 |
| otsu | 9.0/9 | %96 | 0.020 |

| Fotoğraf | Yöntem | Temel tip | Ölçülen | Tutarlılık | σ | CLAHE kullanılan koşul |
|---|---|---|---|---|---|---|
| vucut_1.jpg | sabit | Elma (Oval) | 9/9 | %100 | 0.013 | 8 |
| vucut_1.jpg | otsu | Elma (Oval) | 9/9 | %100 | 0.012 | 8 |
| vucut_2.jpg | sabit | Elma (Oval) | 9/9 | %100 | 0.014 | 1 |
| vucut_2.jpg | otsu | Elma (Oval) | 9/9 | %100 | 0.014 | 1 |
| vucut_3.jpg | sabit | Dikdörtgen | 9/9 | %100 | 0.023 | 2 |
| vucut_3.jpg | otsu | Dikdörtgen | 9/9 | %100 | 0.023 | 2 |
| vucut_4.jpg | sabit | Armut (Üçgen) | 9/9 | %100 | 0.009 | 9 |
| vucut_4.jpg | otsu | Armut (Üçgen) | 9/9 | %100 | 0.009 | 9 |
| vucut_5.jpg | sabit | Dikdörtgen | 9/9 | %78 | 0.039 | 1 |
| vucut_5.jpg | otsu | Dikdörtgen | 9/9 | %78 | 0.040 | 1 |
