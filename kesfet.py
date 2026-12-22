# kesfet.py - Keşfet bölümü: trend arşivi, trend fotoğraflarının görüntü işleme analizi,
# "Bu görünümü kendi mevsimine uyarla", moda haber başlıkları ve rehber modülleri.
"""
Trend fotoğrafı analizi (her fotoğraf bir kez analiz edilir, sonuç önbelleğe yazılır):
  1) MediaPipe poz + segmentasyon maskesi, Otsu eşikleme ve morfoloji ile kişinin silüeti (body.py)
  2) Kıyafet pikselleri = silüet - baş bölgesi - kişinin kendi ten rengine yakın pikseller
     (ten rengi yüzden YCrCb ile ölçülür, kıyafetten ΔE uzaklığıyla ayrılır; böylece
     camel ya da somon gibi tene benzeyen kumaşlar yanlışlıkla silinmez)
  3) K-means (k=4) ile CIELab uzayında baskın kıyafet renkleri ve oranları
  4) Renk kontrastı: baskın renklerin L (açıklık) farkı -> Düşük / Orta / Yüksek
  5) Kesim oranı: silüetin omuz ve kalça hizasındaki genişliği -> V, A ya da düz hat
  6) Kumaş dokusu: kıyafet bölgesinde Laplacian varyansı (doku) ve top-hat dönüşümüyle
     bulunan parlak yansıma noktalarının oranı (saten gibi parlak kumaşlar)

"Mevsimine uyarla": trendin her baskın rengine, kişinin mevsim paletinde CIELab uzayında
en yakın rengi (ΔE, CIE76) bulur.
"""
import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

KLASOR = Path(__file__).parent
FOTO_KLASORU = KLASOR / "kesfet_fotolar"
ONBELLEK = FOTO_KLASORU / "analiz_onbellek.json"
ANALIZ_SURUMU = 3
UYUMLU_DELTA_E = 12        # ΔE bu değerin altındaysa trend rengi paletteki renkle "aynı aile" sayılır          # analiz yöntemi değişince artırılır; önbellek kendiliğinden yenilenir
TRENDLER = json.loads((KLASOR / "trendler.json").read_text(encoding="utf-8"))
REHBER_MODULLERI = json.loads((KLASOR / "rehber_modulleri.json").read_text(encoding="utf-8"))

# Moda haber başlıkları (yalnızca başlık ve bağlantı alınır; haber metni kopyalanmaz)
HABER_KAYNAKLARI = [
    ("FashionUnited", "https://fashionunited.com/rss-news"),
    ("Who What Wear", "https://www.whowhatwear.com/rss"),
    ("Vogue", "https://www.vogue.com/feed/rss"),
]
_haber_onbellegi = {"zaman": 0.0, "haberler": [], "hata": None}


# ---------------------------------------------------------------- renk yardımcıları
def hex_bgr(h):
    return tuple(int(h[i:i + 2], 16) for i in (5, 3, 1))


def bgr_hex(bgr):
    b, g, r = (int(round(v)) for v in bgr)
    return f"#{r:02X}{g:02X}{b:02X}"


def bgr_lab(bgr):
    """Tek bir BGR rengini gerçek CIELab değerlerine çevirir (L 0-100, a/b -128..127)."""
    lab = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    return np.array([lab[0] * 100 / 255, lab[1] - 128, lab[2] - 128])


def delta_e(lab1, lab2):
    """CIE76 renk farkı: Lab uzayındaki Öklid uzaklığı. ~2 fark edilmez, >25 belirgin farklı renk."""
    return float(np.linalg.norm(np.asarray(lab1) - np.asarray(lab2)))


RENK_ADLARI = [  # (ad, BGR) - baskın renge okunabilir bir ad vermek için en yakın renk
    ("siyah", (20, 20, 20)), ("beyaz", (245, 245, 245)), ("gri", (128, 128, 128)), ("krem", (208, 230, 240)),
    ("bej", (160, 190, 210)), ("kahverengi", (40, 70, 110)), ("camel", (80, 140, 190)), ("kırmızı", (40, 30, 190)),
    ("bordo", (40, 30, 110)), ("pembe", (180, 150, 235)), ("turuncu", (30, 120, 230)), ("hardal", (40, 170, 210)),
    ("sarı", (60, 220, 240)), ("yeşil", (60, 140, 60)), ("haki", (70, 120, 110)), ("zeytin", (40, 110, 110)),
    ("mavi", (180, 110, 40)), ("lacivert", (90, 40, 20)), ("kobalt", (200, 70, 20)), ("açık mavi", (230, 190, 140)),
    ("mor", (130, 40, 110)), ("lila", (210, 160, 190)), ("petrol", (110, 100, 20)),
]


def renk_adi(bgr):
    lab = bgr_lab(bgr)
    return min(RENK_ADLARI, key=lambda x: delta_e(lab, bgr_lab(x[1])))[0]


# ---------------------------------------------------------------- trend fotoğrafı analizi
def trend_fotografi_analizi(goruntu, cizim_dondur=False):
    """Trend fotoğrafındaki kıyafetin renklerini, kontrastını, kesim oranını ve dokusunu ölçer."""
    import body
    import mediapipe as mp

    h, w = goruntu.shape[:2]
    rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)
    sonuc = body._poz_bulucu.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    siluet = None
    noktalar = sonuc.pose_landmarks[0] if sonuc.pose_landmarks else None
    if sonuc.segmentation_masks:
        siluet, _ = body._siluet_maskesi(sonuc.segmentation_masks[0].numpy_view())
    if siluet is None:                     # kişi bulunamazsa fotoğrafın ortası kullanılır
        siluet = np.zeros((h, w), np.uint8)
        cv2.rectangle(siluet, (w // 4, h // 8), (3 * w // 4, h - 1), 255, -1)

    # Baş bölgesini ayır: omuzların üstü (poz varsa), yoksa silüetin üst %15'i
    kiyafet = siluet.copy()
    bas = np.zeros_like(siluet)
    ys = np.where(siluet.any(axis=1))[0]
    ust, alt = (int(ys.min()), int(ys.max())) if len(ys) else (0, h - 1)
    sinir = (int(min(noktalar[11].y, noktalar[12].y) * h) - int(0.02 * h)) if noktalar is not None \
        else ust + int((alt - ust) * 0.15)
    sinir = max(sinir, 0)
    bas[:sinir] = siluet[:sinir]
    kiyafet[:sinir] = 0

    # Kişinin ten rengi: baş bölgesindeki YCrCb ten pikselleri (Cr 135-180, Cb 85-135)
    ycrcb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2YCrCb)
    ten_maskesi = cv2.inRange(ycrcb, (0, 135, 85), (255, 180, 135))
    yuz_teni = goruntu[(bas > 0) & (ten_maskesi > 0)]
    lab_tam = cv2.cvtColor(goruntu, cv2.COLOR_BGR2LAB).astype(np.float32)
    if len(yuz_teni) > 50:
        ten_lab = cv2.cvtColor(yuz_teni.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32).mean(axis=0)
        fark = np.linalg.norm((lab_tam - ten_lab) * np.array([100 / 255, 1, 1], np.float32), axis=2)
        kiyafet[(fark < 16) & (ten_maskesi > 0)] = 0      # yalnızca bu kişinin tenine yakın pikseller
    kiyafet = cv2.morphologyEx(kiyafet, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    pikseller = goruntu[kiyafet > 0]
    if len(pikseller) < 500:               # çok az piksel kaldıysa tüm silüeti kullan
        pikseller = goruntu[siluet > 0]

    # K-means (k=4) - CIELab uzayında kümeleme, insan gözüne daha yakın renk ayrımı
    lab = cv2.cvtColor(pikseller.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    if len(lab) > 20000:
        lab = lab[np.random.default_rng(0).choice(len(lab), 20000, replace=False)]
    k = 4
    kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, etiketler, merkezler = cv2.kmeans(lab, k, None, kriter, 3, cv2.KMEANS_PP_CENTERS)
    oranlar = np.bincount(etiketler.ravel(), minlength=k) / len(etiketler)
    renkler = []
    for i in np.argsort(-oranlar):
        if oranlar[i] < 0.06:
            continue
        bgr = cv2.cvtColor(np.uint8([[merkezler[i]]]), cv2.COLOR_LAB2BGR)[0, 0]
        ad = renk_adi(bgr)
        ayni = next((r for r in renkler if r["ad"] == ad), None)
        if ayni:                            # aynı ada düşen kümeler (ör. iki ton siyah) birleştirilir
            ayni["oran"] = round(ayni["oran"] + float(oranlar[i]), 2)
            continue
        renkler.append({"hex": bgr_hex(bgr), "ad": ad, "oran": round(float(oranlar[i]), 2),
                        "L": round(float(merkezler[i][0]) * 100 / 255, 1)})

    # Renk kontrastı: en açık ve en koyu baskın rengin açıklık farkı
    Ls = [r["L"] for r in renkler] or [50]
    fark = max(Ls) - min(Ls)
    kontrast = "Yüksek" if fark >= 45 else ("Orta" if fark >= 22 else "Düşük")

    # Kesim oranı: silüetin omuz ve kalça hizalarındaki genişliği
    def genislik(y):
        y = int(np.clip(y, 0, h - 1))
        sutun = np.where(siluet[y] > 0)[0]
        return int(sutun.max() - sutun.min()) if len(sutun) else 0
    if noktalar is not None:
        omuz = genislik((noktalar[11].y + noktalar[12].y) / 2 * h + 0.03 * h)
        kalca = genislik((noktalar[23].y + noktalar[24].y) / 2 * h)
        etek = genislik(min((noktalar[25].y + noktalar[26].y) / 2 * h, alt))
    else:
        boy = alt - ust
        omuz, kalca, etek = genislik(ust + boy * 0.22), genislik(ust + boy * 0.5), genislik(ust + boy * 0.72)
    oran = omuz / max(kalca, 1)
    if etek > kalca * 1.25:
        kesim = "A hat (alta doğru genişleyen)"
    elif oran > 1.15:
        kesim = "V hat (omuz vurgulu)"
    elif oran < 0.87:
        kesim = "Alt hacimli (kalça ve etek vurgulu)"
    else:
        kesim = "Düz hat (omuz ve kalça dengeli)"

    # Kumaş dokusu: gri tonda Laplacian varyansı ve parlak nokta oranı
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    maske = kiyafet > 0 if kiyafet.any() else siluet > 0
    lap = cv2.Laplacian(cv2.GaussianBlur(gri, (3, 3), 0), cv2.CV_64F)
    doku = float(lap[maske].var()) if maske.any() else 0.0
    # Parlak yansımalar: top-hat = görüntü - açma(görüntü); çevresinden belirgin parlak küçük
    # bölgeleri bulur. Beyaz kumaşın kendisi değil, ışığın yansıdığı noktalar ölçülür.
    parlaklik = cv2.cvtColor(goruntu, cv2.COLOR_BGR2HSV)[..., 2]
    tophat = cv2.morphologyEx(parlaklik, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    parlak = float(np.mean(tophat[maske] > 35)) if maske.any() else 0.0
    if parlak > 0.08:
        kumas = "Parlak, ışığı yansıtan yüzey (saten, deri, naylon gibi)"
    elif doku > 180:
        kumas = "Dokulu ya da desenli yüzey"
    else:
        kumas = "Düz, mat yüzey"

    sonuc_sozluk = {
        "renkler": renkler,
        "kontrast": kontrast,
        "kontrast_farki": round(fark, 1),
        "kesim": kesim,
        "omuz_kalca": round(oran, 2),
        "kumas_dokusu": kumas,
        "doku_degeri": round(doku, 1),
        "parlak_oran": round(parlak, 3),
        "kisi_bulundu": noktalar is not None,
    }
    if cizim_dondur:                       # analiz çizimi: kıyafet bölgesi renkli, dışı soluk
        cizim = (goruntu * 0.35 + 165).astype(np.uint8)
        cizim[kiyafet > 0] = goruntu[kiyafet > 0]
        konturlar, _ = cv2.findContours(kiyafet, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(cizim, konturlar, -1, (255, 255, 255), 2)
        x = 0
        for r in renkler:                  # altta baskın renk şeridi (oranlarıyla)
            gw = int(w * r["oran"] / max(sum(q["oran"] for q in renkler), 1e-6))
            cv2.rectangle(cizim, (x, h - int(h * 0.05)), (x + gw, h), hex_bgr(r["hex"]), -1)
            x += gw
        sonuc_sozluk["cizim"] = cizim
    return sonuc_sozluk


def _analizler():
    """Tüm trend fotoğraflarının analizini döndürür. Analiz bir kez yapılır, kesfet_fotolar/
    analiz_onbellek.json dosyasına yazılır; fotoğraf değişirse yeniden hesaplanır."""
    try:
        onbellek = json.loads(ONBELLEK.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        onbellek = {}
    degisti = False
    for t in TRENDLER["trendler"]:
        yol = FOTO_KLASORU / t["foto"]
        if not yol.exists():
            continue
        imza = f"v{ANALIZ_SURUMU}-{yol.stat().st_size}"
        if onbellek.get(t["kimlik"], {}).get("imza") != imza:
            goruntu = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)
            onbellek[t["kimlik"]] = {"imza": imza, **trend_fotografi_analizi(goruntu)}
            degisti = True
    if degisti:
        ONBELLEK.write_text(json.dumps(onbellek, ensure_ascii=False, indent=1), encoding="utf-8")
    return onbellek


# ---------------------------------------------------------------- trend listesi ve uyarlama
def _cinsiyete_uygun(t, cinsiyet):
    """Kadın seçilince yalnızca kadın, erkek seçilince yalnızca erkek trendleri gösterilir."""
    return not cinsiyet or cinsiyet == "hepsi" or t["cinsiyet"] == cinsiyet


def trendler(cinsiyet=None):
    """Keşfet ana sayfası: arşiv (sezonlar) ve her trendin analiz özeti."""
    analiz = _analizler()
    liste = []
    for t in TRENDLER["trendler"]:
        if not _cinsiyete_uygun(t, cinsiyet):
            continue
        a = analiz.get(t["kimlik"], {})
        liste.append({**t, "foto_url": f"kesfet-foto/{t['foto']}",
                      "analiz": {x: a.get(x) for x in ("renkler", "kontrast", "kesim", "kumas_dokusu")}})
    gorunen = {t["kimlik"] for t in liste}
    arsiv = [{**s, "trendler": [k for k in s["trendler"] if k in gorunen]} for s in TRENDLER["arsiv"]]
    return {"guncelleme": TRENDLER["guncelleme"], "arsiv": arsiv, "trendler": liste}


def mevsime_uyarla(kimlik, mevsim, VERI):
    """Trendin baskın renklerini kişinin mevsim paletindeki en yakın renklerle değiştirir."""
    t = next((x for x in TRENDLER["trendler"] if x["kimlik"] == kimlik), None)
    if t is None:
        raise KeyError("Böyle bir trend yok.")
    if mevsim not in VERI["mevsimler"]:
        raise ValueError("Geçersiz mevsim.")
    a = _analizler().get(kimlik, {})
    palet = VERI["mevsimler"][mevsim]["palet"]
    eslesmeler, uyumlu = [], 0.0
    for r in a.get("renkler", []):
        lab = bgr_lab(hex_bgr(r["hex"]))
        en_yakin = min(palet, key=lambda p: delta_e(lab, bgr_lab(hex_bgr(p["hex"]))))
        de = delta_e(lab, bgr_lab(hex_bgr(en_yakin["hex"])))
        if de < UYUMLU_DELTA_E:
            uyumlu += r["oran"]
        eslesmeler.append({"trend_renk": r, "senin_rengin": {"ad": en_yakin["ad"], "hex": en_yakin["hex"]},
                           "delta_e": round(de, 1), "zaten_uyumlu": de < UYUMLU_DELTA_E})
    toplam = sum(r["oran"] for r in a.get("renkler", [])) or 1
    uyum = int(round(100 * uyumlu / toplam))
    if uyum >= 70:
        yorum = "Bu görünüm renk olarak sana zaten uyuyor."
    elif uyum >= 35:
        yorum = "Bazı renkleri paletindeki tonlarla değiştirirsen sana daha çok yakışır."
    else:
        yorum = "Kesimi al, renkleri aşağıdaki tonlarla değiştir."
    return {"trend": t["baslik"], "mevsim": mevsim, "uyum": uyum, "yorum": yorum, "eslesmeler": eslesmeler}


# ---------------------------------------------------------------- haber başlıkları
def haber_basliklari(en_fazla=12, sure=3600):
    """Moda sitelerinin RSS akışından son başlıkları alır (1 saat önbellekte tutulur).
    İnternet yoksa boş liste ve açıklama döner; uygulama çalışmaya devam eder."""
    if time.time() - _haber_onbellegi["zaman"] < sure and _haber_onbellegi["haberler"]:
        return {"haberler": _haber_onbellegi["haberler"][:en_fazla], "hata": None}
    haberler, hatalar = [], []
    for kaynak, adres in HABER_KAYNAKLARI:
        try:
            istek = urllib.request.Request(adres, headers={"User-Agent": "StilAnaliz/1.0"})
            with urllib.request.urlopen(istek, timeout=6) as cevap:
                kok = ET.fromstring(cevap.read())
            for item in kok.iter("item"):
                baslik, link = item.findtext("title"), item.findtext("link")
                if baslik and link:
                    haberler.append({"kaynak": kaynak, "baslik": baslik.strip(), "link": link.strip(),
                                     "tarih": (item.findtext("pubDate") or "")[:16]})
                if sum(h["kaynak"] == kaynak for h in haberler) >= 6:
                    break
        except Exception as hata:          # bir kaynak çalışmazsa diğerleriyle devam
            hatalar.append(f"{kaynak}: {type(hata).__name__}")
    if haberler:
        _haber_onbellegi.update(zaman=time.time(), haberler=haberler, hata=None)
        return {"haberler": haberler[:en_fazla], "hata": None}
    return {"haberler": [], "hata": "Haber başlıkları alınamadı (internet bağlantısını kontrol et)."}


# ---------------------------------------------------------------- rehber modülleri
# Not: rehber_modulleri.json değişince sunucu kendini yeniler (baslat.bat: JSON dosyaları --reload-include ile tek tek yazılı)
def rehber_modulleri(cinsiyet=None):
    """Rehber modülleri. Kadın seçilince kadın modülleri, erkek seçilince erkek modülleri ve
    herkese uygun ortak modüller (gözlük, yaka, bakım...) gösterilir; karşı cinsinki gösterilmez."""
    moduller = REHBER_MODULLERI["moduller"]
    if cinsiyet in ("kadin", "erkek"):
        moduller = [m for m in moduller if m["cinsiyet"] == cinsiyet] + \
                   [m for m in moduller if m["cinsiyet"] == "hepsi"]
    return {"moduller": moduller, "not": REHBER_MODULLERI["not"]}
