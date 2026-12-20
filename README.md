# 🔬 Stil Analiz – Görüntü İşleme Modülü

Fotoğraftan **vücut tipi** ve **ten rengi (mevsim)** analizi yapan, sonuca göre kıyafet ve renk öneren Python + OpenCV projesi.
Bu depo **Görüntü İşleme** dersi projesidir.

📱 Mobil uygulama deposu: https://github.com/Zubeydekolasali/stil-analiz-mobil

## 🛠️ Teknolojiler
Python 3.11 (Anaconda), OpenCV, MediaPipe, NumPy, FastAPI, Streamlit, Jupyter

## 🚀 Aşamalar
- [x] **Aşama 1:** OpenCV ön işleme (boyutlandırma, Gray World beyaz dengesi, Gauss filtresi) ve API
- [x] **Aşama 2:** Vücut tipi analizi ve gelişmiş renk analizi
- [x] **Aşama 3:** Stil öneri sistemi, masaüstü uygulaması, canlı kamera gösterimi ve adım adım anlatım defteri (Jupyter)

## 🧠 Kullanılan görüntü işleme teknikleri
| Adım | Teknik |
|---|---|
| Ön işleme | Boyutlandırma, Gray World beyaz dengesi, Gauss bulanıklaştırma |
| Vücut | MediaPipe poz noktaları, siluet maskesi, eşikleme, morfolojik açma/kapama, en büyük kontur, satır genişliği ile omuz/bel/kalça ölçümü |
| Cilt | YCrCb ten maskesi, CIELab dönüşümü, ITA açısı, alt ton (sıcak/soğuk/nötr) |
| Saç / göz | K-means renk kümeleme, ΔE renk farkı, iris halka maskesi |
| Kalite | Laplacian varyansı ile netlik kontrolü |
| Renk denemesi | Eliptik alfa maskesi ile yüz kesiti, alfa karıştırma |
| Uzak fotoğrafta ten | Poz noktalarıyla baş bölgesini bulma, kırpma ve INTER_CUBIC ile büyütme |
| Eşikleme (Hafta 10) | Silüet için Otsu; defterde sabit, Triangle, adaptif ortalama ve adaptif Gauss karşılaştırması |
| Kontrast (Hafta 10) | Karanlık / düşük kontrastlı fotoğrafta poz bulmadan önce Lab L kanalına CLAHE |
| YSA (Hafta 11) | NumPy ile sıfırdan yapay sinir ağı: vücut tipi için ikinci görüş, doğruluk / F1 / karmaşıklık matrisi |

## 📂 Dosyalar
| Dosya | Görevi |
|---|---|
| `main.py` | FastAPI sunucusu (mobil uygulama buna bağlanır) |
| `preprocess.py`, `body.py`, `skin.py`, `renk.py` | Görüntü işleme adımları |
| `oneri_motoru.py`, `oneriler.json` | Kural tabanlı stil öneri sistemi |
| `stil_laboratuvari.py` | **Stil Laboratuvarı** masaüstü uygulaması: giriş, analiz seçimi, kamera ve çekim (birden fazla kişi algılanırsa kimin analiz edileceği seçilir), kombinlerim (kaydetme ve PDF rapor) |
| `stil_analiz_app.py` | Streamlit masaüstü uygulaması (mobildeki bütün ekranlar) |
| `canli_demo.py` | Kamerayla canlı görüntü işleme gösterimi |
| `goruntu_isleme_adimlari.ipynb` | Adım adım anlatım defteri |
| `ornek_fotolar/` | Deneme fotoğrafları (Unsplash, ücretsiz lisans) |
| `kombin_fotolar/` | Her kombin için gerçek insanların giydiği örnek fotoğraflar (Unsplash) |
| `jupyter_ac.bat`, `canli_demo_ac.bat` | Komut yazmadan çift tıkla açma |
| `NASIL_CALISTIRILIR.md` | Ayrıntılı çalıştırma rehberi |
| `ysa_vucut.py`, `ysa_raporu.md` | Yapay sinir ağı ve değerlendirme raporu |
| `test_birim.py`, `api_testleri.py` | Birim testleri (21) ve API testleri (20, hatalı girişler dahil) |
| `tekrarlanabilirlik_testi.py`, `esik_karsilastirma.py` | 9 farklı ışık/açı koşulunda tutarlılık ve eşikleme karşılaştırması |

## ▶️ Çalıştırma
`conda activate stilanaliz`

`pip install -r requirements.txt`

- Sunucu: `uvicorn main:app --host 0.0.0.0 --port 8000` (ya da `baslat.bat`)
- Masaüstü uygulaması: `streamlit run stil_analiz_app.py` (ya da `uygulama_baslat.bat`)
- Canlı kamera: `python canli_demo.py`
- Anlatım defteri: `jupyter notebook goruntu_isleme_adimlari.ipynb`

🔒 Fotoğraflar yalnızca bellekte işlenir, sunucuya kaydedilmez.
