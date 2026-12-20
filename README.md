# Stil Analiz – Görüntü İşleme Modülü

Fotoğraftan vücut tipini ve renk mevsimini bulan, sonuca göre kesim, renk ve kombin öneren Python + OpenCV projesi. Görüntü İşleme dersi için hazırlanmıştır.

Mobil uygulama (Mobil Programlama dersi) ayrı bir depodadır: [stil-analiz-mobil](https://github.com/Zubeydekolasali/stil-analiz-mobil). Mobil uygulama bu depodaki sunucuya REST API ile bağlanır.

## Teknolojiler

Python 3.11 (Anaconda), OpenCV, MediaPipe, NumPy, FastAPI, Pillow, Jupyter

## Proje yapısı

```
stil-analiz-goruntu-isleme/
├── main.py                       FastAPI sunucusu (mobil uygulama buna bağlanır)
├── preprocess.py                 Ön işleme: boyutlandırma, Gray World, Gauss, CLAHE
├── body.py                       Vücut analizi: siluet, Otsu eşikleme, morfoloji, oranlar
├── skin.py, renk.py              Ten, saç ve göz rengi; alt ton ve renk mevsimi
├── analiz_hatti.py               Kalite kontrolü ve güven skoru
├── ysa_vucut.py                  NumPy ile yazılmış yapay sinir ağı (vücut tipi için ikinci görüş)
├── oneri_motoru.py               Kural tabanlı öneri sistemi
├── oneriler.json                 Vücut tipleri, renk paletleri ve kombin şablonları
├── stil_laboratuvari.py          Masaüstü uygulaması (kamera, çoklu kişi, öneriler, PDF rapor)
├── canli_demo.py                 Kamerada görüntü işleme adımlarını canlı gösterir
├── goruntu_isleme_adimlari.ipynb Adım adım anlatım defteri (Hafta 3–11)
├── baslat.bat                    Sunucuyu başlatır
├── laboratuvar_ac.bat            Stil Laboratuvarı'nı açar
├── canli_demo_ac.bat             Canlı kamera gösterimini açar
├── jupyter_ac.bat                Anlatım defterini açar
├── models/                       MediaPipe model dosyaları
├── ornek_fotolar/                Deneme fotoğrafları (Unsplash)
├── kombin_fotolar/               Kombin önerilerindeki gerçek fotoğraflar (Unsplash)
├── testler/                      Birim, API, eşikleme ve tekrarlanabilirlik testleri
└── raporlar/                     Test, eşikleme ve YSA sonuç raporları
```

## Kullanılan görüntü işleme teknikleri

| Adım | Teknik |
|---|---|
| Ön işleme | Boyutlandırma, Gray World beyaz dengesi, Gauss bulanıklaştırma |
| Kontrast | Düşük kontrastlı fotoğrafta Lab L kanalına CLAHE |
| Vücut | MediaPipe poz noktaları, siluet maskesi, Otsu eşikleme, morfolojik açma/kapama, en büyük kontur, omuz/bel/kalça genişliği |
| Kişi bulma | MediaPipe poz ve yüz noktaları, OpenCV HOG insan bulucusu (birden fazla kişi için) |
| Cilt | YCrCb ten maskesi, CIELab dönüşümü, ITA açısı, alt ton (sıcak/soğuk/nötr) |
| Saç ve göz | K-means renk kümeleme, ΔE renk farkı, iris halka maskesi |
| Kalite | Laplacian varyansı ile netlik; en net kareyi seçme |
| YSA | NumPy ile sıfırdan yazılmış sinir ağı; doğruluk, F1 ve karmaşıklık matrisi |

## Kurulum

Anaconda Prompt'ta:

```
conda activate stilanaliz
pip install -r requirements.txt
```

## Çalıştırma

| Ne | Nasıl |
|---|---|
| Sunucu (mobil uygulama için) | `baslat.bat` ya da `uvicorn main:app --host 127.0.0.1 --port 8000` |
| Stil Laboratuvarı | `laboratuvar_ac.bat` ya da `python stil_laboratuvari.py` |
| Canlı kamera gösterimi | `canli_demo_ac.bat` ya da `python canli_demo.py` |
| Anlatım defteri | `jupyter_ac.bat` ya da `jupyter notebook goruntu_isleme_adimlari.ipynb` |
| Bütün testler | `testler\python_testleri.bat` (API testleri için sunucu açık olmalı) |

## API

| Uç nokta | Görevi |
|---|---|
| `GET /health` | Sunucu çalışıyor mu |
| `POST /analyze` | Fotoğraftan vücut ve/veya ten analizi |
| `POST /renk-analizi` | Yakın yüz fotoğrafından renk mevsimi |
| `POST /olcu` | Göğüs, bel ve kalça ölçüsünden vücut tipi |
| `POST /rapor` | Kullanıcı tercihleriyle stil raporu ve kombinler |
| `GET /rehber` | Vücut tipleri ve renk mevsimleri rehberi |

## Test sonuçları

- Birim testleri: 24/24, API testleri: 23/23
- Tekrarlanabilirlik (9 farklı ışık ve açı): vücut tipi %96, alt ton %88
- Ayrıntılar: `raporlar/test_raporu.md`, `raporlar/esik_karsilastirma.md`, `raporlar/ysa_raporu.md`

## Gizlilik

Sunucu fotoğrafları yalnızca bellekte işler, diske kaydetmez. Stil Laboratuvarı'nda kaydedilen sonuçlar yalnızca bu bilgisayardaki `canli_kayitlar/` klasöründe tutulur ve GitHub'a yüklenmez.
