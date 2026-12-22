# Vibe (Stil Analiz) – Görüntü İşleme Modülü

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
├── oneri_motoru.py               Kural tabanlı öneri sistemi (cinsiyet ve boya göre)
├── oneriler.json                 Vücut tipleri, renk paletleri ve kombin şablonları
├── oneriler_erkek.json           Erkek vücut tipi adları, önerileri, kombinleri; boy grupları
├── kesfet.py                     Keşfet: trend fotoğrafı analizi, mevsimine uyarla, haber başlıkları
├── trendler.json                 Sezon sezon trend arşivi (yeni trend buraya eklenir)
├── rehber_modulleri.json         Keşfet rehberleri: kategori, kısa özet ve kapak fotoğrafı
├── gorunumler.json               Mevsim + cinsiyet + durum (Günlük / Ofis / Gece) görünümleri ve detay notları
├── makyaj_taki.json              Mevsime ve kontrasta göre makyaj, takı ve erkek aksesuar önerileri
├── stil_laboratuvari.py          Masaüstü uygulaması (kamera, çoklu kişi, öneriler, PDF rapor)
├── canli_demo.py                 Kamerada görüntü işleme adımlarını canlı gösterir
├── goruntu_isleme_adimlari.ipynb Adım adım anlatım defteri (Hafta 3–11)
├── baslat.bat                    Sunucuyu başlatır (yanında baglanti_izle.bat'ı da açar)
├── baglanti_izle.bat             Takılı her cihazı (emülatör, tablet, telefon) adb reverse ile sunucuya bağlar
├── laboratuvar_ac.bat            Stil Laboratuvarı'nı açar
├── canli_demo_ac.bat             Canlı kamera gösterimini açar
├── jupyter_ac.bat                Anlatım defterini açar
├── models/                       MediaPipe model dosyaları
├── ornek_fotolar/                Deneme fotoğrafları (Unsplash)
├── kombin_fotolar/               Kombin önerilerindeki gerçek fotoğraflar, kadın ve erkek (Unsplash)
├── kesfet_fotolar/               Trend fotoğrafları: defile ve manken (Unsplash)
├── gorunum_fotolar/              Öneriler ekranındaki hazır görünüm fotoğrafları (Unsplash)
├── rehber_fotolar/               Keşfet rehber kartlarının kapak fotoğrafları (Unsplash)
│   ├── ornek/                    Öneri kartlarının örnek fotoğrafları ve alt ton kartelleri (kartel_*)
│   └── madde/                    Rehberdeki her maddenin kendi örnek görseli (61 adet)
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
| Işık rengi uyarısı | Gray World varsayımı + CIELab a*/b* ortalaması: sarı, mavi, pembe ya da yeşil ışık algılanırsa uyarı |
| Trend fotoğrafı analizi | Segmentasyon + Otsu ile silüet, kişinin kendi ten rengine ΔE ile ten çıkarma, K-means (Lab) ile baskın kıyafet renkleri, renk kontrastı, silüet genişliğinden kesim (V / A / düz hat), Laplacian varyansı ve top-hat dönüşümüyle kumaş dokusu ve parlaklık |
| Mevsimine uyarla | Trendin her baskın rengine kişinin paletinde CIELab uzayında en yakın rengi (ΔE, CIE76) bulma |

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
| `POST /olcu` | Göğüs, bel, kalça; isteğe bağlı cinsiyet ve boydan vücut tipi ve boy önerileri |
| `POST /rapor` | Tercihler, cinsiyet, boy ve kontrastla stil raporu: kombinler, makyaj-takı, Günlük/Ofis/Gece görünümleri ve uyum puanı |
| `GET /rehber` | Vücut tipleri ve renk mevsimleri rehberi |
| `GET /kesfet` | Trend arşivi ve her trend fotoğrafının görüntü işleme analizi |
| `GET /kesfet/uyarla/{trend}?mevsim=` | Trend renklerini kişinin paletine çevirir |
| `GET /kesfet/haberler` | Moda sitelerinden güncel haber başlıkları (yalnızca başlık ve bağlantı) |
| `GET /kesfet/rehber?cinsiyet=` | Rehber modülleri (seçilen cinsiyet + herkese uygun olanlar) |
| `GET /gorunum-foto/...`, `/rehber-foto/...`, `/kombin-foto/...`, `/kesfet-foto/...` | Fotoğraf dosyaları |

## Test sonuçları

- Birim testleri: 49/49, API testleri: 41/41
- Tekrarlanabilirlik (9 farklı ışık ve açı): vücut tipi %96, alt ton %88
- Ayrıntılar: `raporlar/test_raporu.md`, `raporlar/esik_karsilastirma.md`, `raporlar/ysa_raporu.md`

## Uyum puanı nasıl hesaplanır

Görünümdeki her rengin kişinin paletindeki en yakın renge Lab uzayındaki uzaklığı (ΔE, CIE76) bulunur. Bu uzaklıkların ortalaması alınır: puan = 100 − 0,6 × ortalama ΔE (50 ile 99 arasında tutulur). Renkler palete ne kadar yakınsa puan o kadar yüksektir.

## Ücretsiz ve Pro (sunucu tarafı)

`POST /rapor` isteğinde `premium: false` ise 1 örnek kombin döner, geri kalanların sayısı `kilitli_kombin_sayisi` alanında bildirilir. Ofis/Gece senaryoları ve rehberlerin tamamı mobil uygulamada Pro ya da deneme hakkıyla açılır.

## Görünüm fotoğrafları

Öneriler ekranında her kullanıcı için model üretilmez. Mevsim (4) × cinsiyet (2) × durum (Günlük / Ofis / Gece) için önceden seçilmiş gerçek fotoğraflar kullanılır; alt ton ve kontrast metinleri kişiye göre değişir.

## Yeni trend eklemek

`kesfet_fotolar/` klasörüne fotoğrafı koy, `trendler.json` dosyasında `trendler` listesine bir kayıt ve `arsiv` listesindeki sezona kaydın kimliğini ekle. Fotoğraf ilk istekte otomatik analiz edilir ve sonuç `kesfet_fotolar/analiz_onbellek.json` dosyasına yazılır.

## Gizlilik

Sunucu fotoğrafları yalnızca bellekte işler, diske kaydetmez. Kullanıcı fotoğrafları Keşfet ya da kombin klasörlerine hiçbir zaman yazılmaz. Stil Laboratuvarı'nda kaydedilen sonuçlar yalnızca bu bilgisayardaki `canli_kayitlar/` klasöründe tutulur ve GitHub'a yüklenmez.
