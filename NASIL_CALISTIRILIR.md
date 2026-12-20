# 👗 Stil Analiz – Nasıl Çalıştırılır? (Anaconda)

> Bu rehber, bilgisayarında **Anaconda zaten kurulu** olduğu varsayılarak hazırlanmıştır.
> Bütün komutlar **Anaconda Prompt**'a yazılır: `Windows tuşu → "Anaconda Prompt" → Enter`

---

## ⚡ En kolay yol: çift tıkla aç (komut yazmadan)

| Ne açmak istiyorsun? | Çift tıkla |
|---|---|
| 👗 Stil Laboratuvarı (ana uygulama) | `laboratuvar_ac.bat` |
| 📓 Adım adım anlatım defteri (Jupyter) | `jupyter_ac.bat` |
| 🎥 Canlı kamera gösterimi | `canli_demo_ac.bat` |
| 🖥️ Masaüstü uygulaması | `uygulama_baslat.bat` |
| 🌐 Mobil uygulamanın sunucusu | `baslat.bat` |

> Komut yazacaksan **her satırı ayrı ayrı** yaz ve her satırdan sonra **Enter**'a bas. İki komutu aynı satıra yapıştırma.

## 🧩 "İkisi birden" analizi nasıl çalışır?

Uzaktan çekilen tam boy fotoğrafta yüz çok küçük kalır. Bu durumda:
1. MediaPipe poz noktalarından (burun, kulaklar, omuzlar) başın yeri bulunur.
2. Baş bölgesi kırpılır ve `cv2.INTER_CUBIC` ile 4 kata kadar büyütülür.
3. Ten analizi bu büyütülmüş yüzde yapılır. Haar yüzü yine bulamazsa yüzün yeri poz noktalarından hesaplanır.
4. İstenirse ayrıca **yakın yüz fotoğrafı** da gönderilebilir; o zaman ten rengi o fotoğraftan ölçülür.

## 👗 Kombin fotoğrafları

Her kombin için gerçek bir insanın giydiği örnek fotoğraf `kombin_fotolar/` klasöründedir (Unsplash, ücretsiz lisans, kaynaklar `KAYNAK.txt`).

---

## 🧭 Projede neler var?

| Bölüm | Dosya | Ne işe yarar? |
|---|---|---|
| 🖥️ **Masaüstü uygulaması** | `stil_analiz_app.py` | Mobil uygulamanın bilgisayar sürümü: vücut, renk, rapor, kombin, rehber, premium |
| 🎥 **Canlı kamera gösterimi** | `canli_demo.py` | Görüntü işleme adımlarını kamerada gerçek zamanlı gösterir |
| 📓 **Adım adım anlatım** | `goruntu_isleme_adimlari.ipynb` | Her tekniği ara görüntüleriyle anlatan Jupyter defteri |
| 🌐 **Mobil sunucu** | `main.py` | Android uygulamasının bağlandığı API |
| 🔬 **Görüntü işleme modülleri** | `preprocess.py` · `body.py` · `skin.py` · `renk.py` | Ön işleme, vücut, cilt ve renk analizi |
| 💡 **Öneri sistemi** | `oneri_motoru.py` · `oneriler.json` | Vücut tipi + renk mevsimine göre kombin önerileri |

---

## 1️⃣ İlk kurulum (yalnızca bir kere)

```
conda create -n stilanaliz python=3.11 -y
conda activate stilanaliz
cd %USERPROFILE%\stil-analiz-goruntu-isleme
pip install -r requirements.txt
```

✅ Satırın başında **`(stilanaliz)`** yazıyorsa ortam hazırdır.

---

## 2️⃣ Her açılışta yazılacak iki satır

```
cd %USERPROFILE%\stil-analiz-goruntu-isleme
conda activate stilanaliz
```

---

## 3️⃣ 🖥️ Masaüstü uygulaması (mobil uygulamanın bilgisayar sürümü)

**Kolay yol:** `uygulama_baslat.bat` dosyasına çift tıkla.
**Komutla:**
```
streamlit run stil_analiz_app.py
```
Tarayıcıda **http://localhost:8501** adresinde açılır.

| Mobil uygulamadaki | Masaüstü uygulamasındaki karşılığı |
|---|---|
| Ana sayfa, profil, Premium kartı | 🏠 **Ana Sayfa** |
| Fotoğrafla / Ölçülerimle vücut analizi | ◎ **Vücut Analizi** (kamera, dosya veya örnek fotoğraf) |
| Renk analizi, sanal drapaj | ◐ **Renk Analizi** |
| Sonuç ekranı, palet, kombin çizimleri | ✦ **Stil raporun** (her analizden sonra) |
| Rehber (vücut · renk · kombin) | ❖ **Rehber** |
| Premium (demo ödeme) | ✦ **Premium** |
| — | 🔬 **Görüntü işleme adımları**: her analizde ara görüntüler |

---

## 4️⃣ 🎥 Canlı kamera gösterimi

> ⚠️ Android emülatörü açıksa kamerayı o kullanıyor olabilir, önce kapat.

Masaüstündeki **Canli Kamera Demo** dosyasına çift tıkla. Sağdaki paneldeki **adımlara ve butonlara fareyle tıkla**
(klavye kısayolları yalnızca pencere seçiliyken çalışır: 1–6, S, K, Q).

| Adım | Ekranda görünen |
|:---:|---|
| **1** | Orijinal görüntü + ışık / netlik / arka plan kalite kontrolü |
| **2** | Ön işleme: Gray World + Gauss (önce / sonra) |
| **3** | Segmentasyon: olasılık → eşikleme → morfoloji → silüet |
| **4** | Vücut analizi: eğim düzeltme, 15 karelik ortalama, güven skoru *(2–3 m uzaklaş)* |
| **5** | Renk analizi: göz, kaş, dudak ve saç hariç maske, LAB + HSV alt ton, kontrast *(yaklaş)* |
| **6** | Kenar tespiti (Canny) |

**● Fotoğraf çek:** 3 saniye geri sayım → 5 tam çözünürlüklü kare → pencere donmadan arka planda analiz →
çoğunluk oyu ve güven skoru → `canli_kayitlar` klasörüne fotoğraflar, `_rapor.json` (gerekçeli kurallarla) ve `gecmis.json`.
**Kayıtlar** butonu klasörü açar.

### Tekrarlanabilirlik testi

`python tekrarlanabilirlik_testi.py` → her örnek fotoğrafı 9 koşulda (karanlık, parlak, sarı/mavi ışık, ±7° eğim,
uzak, bulanık) yeniden analiz eder; sonuç `test_raporu.md` dosyasına yazılır.

---

## 5️⃣ 📓 Jupyter defteri (adım adım anlatım)

```
jupyter notebook
```
Açılan sayfada **`goruntu_isleme_adimlari.ipynb`** → hücreleri **Shift + Enter** ile sırayla çalıştır.

| Bölüm | İçerik |
|---|---|
| 1. Ön işleme | Boyutlandırma, Gray World ve histogram, Gauss filtresi |
| 2. Vücut analizi | Poz noktaları, segmentasyon, eşikleme, açma/kapama, kontur, ölçüm |
| 3. Renk analizi | Yüz noktaları, Laplacian, YCrCb, Lab ve ITA, saç / göz / kontrast |
| 4. Sanal drapaj | Elips maske ve alfa karıştırma |
| 5. Toplu test | Tüm örnek fotoğrafların sonuç tablosu |
| 6. Canlı kamera | `canli_demo.py` defterin içinden |

---

## 6️⃣ 📱 Android uygulaması için sunucu

| Yöntem | Ne yapar? |
|---|---|
| `kur.bat` (bir kere) | Bilgisayar açılınca sunucu ve emülatör bağlantısı **otomatik** başlar |
| `baslat.bat` | Sunucuyu elle başlatır |
| `kaldir.bat` | Otomatik başlatmayı kapatır |

🔎 API test sayfası: **http://localhost:8000/docs**

---

## 🛟 Sık karşılaşılan sorunlar

| Sorun | Çözüm |
|---|---|
| `No module named ...` | `conda activate stilanaliz` yazmayı unutma, gerekirse `pip install -r requirements.txt` |
| `'streamlit' is not recognized` | `pip install streamlit` |
| Kamera açılmıyor | Emülatörü ve kamerayı kullanan diğer uygulamaları kapat |
| "Yüz modeli bulunamadı" | `baslat.bat` dosyasını bir kere çalıştır, model otomatik iner |
| Tarayıcı açılmadı | Elle **http://localhost:8501** adresine git |

---

<sub>🔒 Gizlilik: Fotoğraflar yalnızca bilgisayarda, bellekte işlenir; hiçbir yere kaydedilmez. Örnek fotoğraflar Unsplash lisansıyla kullanılmıştır (`ornek_fotolar/KAYNAK.txt`).</sub>
