# stil_laboratuvari.py - Stil Analiz: Görüntü İşleme ve Stil Laboratuvarı (masaüstü uygulaması)
"""
4 ekranlı masaüstü uygulaması:
  01 Giriş            : tanıtım ve kamera bağlantı durumu
  02 Analiz seçimi    : Vücut / Renk / Tam analiz
  03 Kamera ve çekim  : canlı önizleme, birden fazla kişi algılanırsa kimin analiz edileceğini seçme,
                        moda göre fotoğraf çekim alanları (geri sayım + en net kareyi seçme)
  04 Kombinlerim      : kişiye göre kombinler, giymek istediklerini işaretleme,
                        kombinleri kaydetme ve PDF rapor çıktısı

Çalıştırma: masaüstündeki "Stil Analiz Laboratuvari" dosyasına çift tıkla
           ya da Anaconda Prompt: conda activate stilanaliz  ->  python stil_laboratuvari.py
Test (kamerasız, ekran görüntüsü üretir): python stil_laboratuvari.py --test

Görüntü işleme adımları body.py, renk.py, analiz_hatti.py ve preprocess.py'den gelir;
bu dosya yalnızca arayüzü, kamera akışını ve çoklu kişi seçimini yönetir.
"""
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import analiz_hatti as AH
from oneri_motoru import VERI, gerekceli_kurallar, kombin_uret, kombin_fotosu

KLASOR = Path(__file__).parent
KAYIT = KLASOR / "canli_kayitlar"
W, H = 540, 780                     # uygulama ekranı
ONIZLEME = (500, 281)               # kamera önizleme kutusu (16:9)
PENCERE = "STIL ANALIZ - Goruntu Isleme ve Stil Laboratuvari"

# ---------------- Renkler (RGB) ----------------
ZEMIN = (247, 242, 234)
KART = (255, 253, 249)
CIZGI = (229, 217, 203)
KUM = (214, 201, 186)
BORDO = (110, 36, 32)
BORDO_ACIK = (150, 70, 60)
BORDO_TINT = (246, 233, 226)
METIN = (46, 26, 18)
YUMUSAK = (128, 108, 96)
YESIL = (64, 122, 82)
KARAMEL = (196, 128, 74)

EKRANLAR = [("giris", "Giriş"), ("secim", "Analiz Seçimi"), ("kamera", "Kamera ve Çekim"), ("sonuc", "Kombinlerim")]
MODLAR = {
    "vucut": ("Vücut Analizi", "Vücut hatları, silüet ve oransal hesaplama.", "Vücut Analizini Seç"),
    "renk": ("Renk Analizi", "Cilt alt tonu, mevsimsel palet ve renk kontrastı.", "Renk Analizini Seç"),
    "tam": ("Tam Analiz", "Vücut ve renk analizini tek seferde birlikte gerçekleştirin.", "Tam Analizi Seç"),
}


# =====================================================================
# Yazı tipleri ve çizim yardımcıları
# =====================================================================
def _font(adaylar, boyut):
    for ad in adaylar:
        for yol in (f"C:/Windows/Fonts/{ad}", f"/usr/share/fonts/truetype/dejavu/{ad}"):
            try:
                return ImageFont.truetype(yol, boyut)
            except OSError:
                continue
    return ImageFont.load_default()


SERIF = ["georgiab.ttf", "DejaVuSerif-Bold.ttf"]
DUZ = ["segoeui.ttf", "DejaVuSans.ttf"]
KALIN = ["seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"]
F = {
    "logo": _font(SERIF, 46), "baslik": _font(KALIN, 20), "alt": _font(DUZ, 14), "kucuk": _font(DUZ, 12),
    "mini": _font(DUZ, 11), "etiket": _font(KALIN, 11), "kart": _font(KALIN, 16), "govde": _font(DUZ, 13),
    "buton": _font(KALIN, 13), "sayi": _font(SERIF, 88), "kalin13": _font(KALIN, 13),
}


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def koyulastir(rgb, k=0.7):
    return tuple(int(v * k) for v in rgb)


def sar(c, metin, font, genislik):
    """Metni verilen genişliğe sığacak satırlara böler."""
    satirlar, satir = [], ""
    for kelime in str(metin).split():
        aday = (satir + " " + kelime).strip()
        if c.textlength(aday, font=font) <= genislik:
            satir = aday
        else:
            if satir:
                satirlar.append(satir)
            satir = kelime
    if satir:
        satirlar.append(satir)
    return satirlar


def tik(c, x, y, boy=10, renk=YESIL, kalinlik=2):
    """Onay işareti (yazı tipine bağlı kalmamak için çizilir)."""
    c.line((x, y + boy * 0.55, x + boy * 0.38, y + boy, x + boy, y), fill=renk, width=kalinlik, joint="curve")


# =====================================================================
# Çizimler: manken + renk çarkı, simgeler, kıyafet simgeleri
# =====================================================================
def manken_ciz(c, cx, ust, boy, renk=BORDO):
    """Terzi mankeni: omuz, göğüs, bel ve kalça genişlikleri kontrol noktalarından yumuşak
    bir eğriyle (np.interp + kayan ortalama) hesaplanır; ölçü çizgileri omuz/bel/kalçayı gösterir."""
    # t: gövde boyunca 0 (boyun dibi) -> 1 (gövde altı); g: yarı genişlik / boy
    t_k = [0.00, 0.04, 0.10, 0.28, 0.55, 0.80, 0.92, 1.00]
    g_k = [0.050, 0.150, 0.200, 0.180, 0.115, 0.190, 0.180, 0.140]
    ts = np.linspace(0, 1, 60)
    gs = np.interp(ts, t_k, g_k)
    gs = np.convolve(np.pad(gs, 3, mode="edge"), np.ones(7) / 7, mode="valid")   # köşeleri yumuşat
    govde_ust, govde_boy = ust + boy * 0.13, boy * 0.58
    sol = [(cx - g * boy, govde_ust + t * govde_boy) for t, g in zip(ts, gs)]
    sag = [(cx + g * boy, govde_ust + t * govde_boy) for t, g in zip(ts, gs)]
    c.line(sol, fill=renk, width=3, joint="curve")
    c.line(sag, fill=renk, width=3, joint="curve")
    alt_y = sol[-1][1]
    c.arc((sol[-1][0], alt_y - 12, sag[-1][0], alt_y + 12), 0, 180, fill=renk, width=3)       # gövde altı
    c.line((sol[0][0], sol[0][1], sag[0][0], sag[0][1]), fill=renk, width=3)
    c.rectangle((cx - boy * 0.035, ust + boy * 0.07, cx + boy * 0.035, govde_ust), outline=renk, width=3)  # boyun
    c.ellipse((cx - boy * 0.055, ust, cx + boy * 0.055, ust + boy * 0.075), outline=renk, width=3)          # başlık
    c.line((cx, alt_y + 12, cx, ust + boy * 0.95), fill=renk, width=3)                                      # ayak
    c.line((cx - boy * 0.14, ust + boy * 0.96, cx + boy * 0.14, ust + boy * 0.96), fill=renk, width=4)
    for t in (0.10, 0.55, 0.85):             # ölçü çizgileri: omuz, bel, kalça
        i = int(t * (len(ts) - 1))
        y, g = govde_ust + ts[i] * govde_boy, gs[i] * boy
        for dx in range(int(-g) + 4, int(g) - 4, 9):
            c.line((cx + dx, y, cx + dx + 4, y), fill=KARAMEL, width=2)


def renk_carki(c, cx, cy, r, renkler):
    n = len(renkler)
    for i, hx in enumerate(renkler):
        c.pieslice((cx - r, cy - r, cx + r, cy + r), i * 360 / n - 90, (i + 1) * 360 / n - 90, fill=hex_rgb(hx))
    c.ellipse((cx - r * 0.42, cy - r * 0.42, cx + r * 0.42, cy + r * 0.42), fill=ZEMIN)


def simge_vucut(c, x, y, boy=60):
    manken_ciz(c, x + boy / 2, y, boy, renk=BORDO_ACIK)


def simge_palet(c, x, y, boy=60):
    c.ellipse((x, y + 6, x + boy, y + boy - 6), outline=BORDO_ACIK, width=3)
    c.ellipse((x + boy * 0.55, y + boy * 0.55, x + boy * 0.75, y + boy * 0.75), fill=ZEMIN, outline=BORDO_ACIK, width=2)
    for i, hx in enumerate(["#B85C4A", "#D9A441", "#5F8A6B", "#4F6D9A", "#8E5A8A"]):
        a = np.radians(200 + i * 38)
        px, py = x + boy / 2 + np.cos(a) * boy * 0.3, y + boy / 2 + np.sin(a) * boy * 0.25
        c.ellipse((px - 6, py - 6, px + 6, py + 6), fill=hex_rgb(hx))


def simge_kamera_palet(c, x, y, boy=60):
    c.rounded_rectangle((x, y + 14, x + boy * 0.7, y + boy * 0.62), radius=6, outline=BORDO_ACIK, width=3)
    c.ellipse((x + boy * 0.2, y + boy * 0.28, x + boy * 0.5, y + boy * 0.58), outline=BORDO_ACIK, width=3)
    c.rectangle((x + boy * 0.1, y + 8, x + boy * 0.28, y + 14), fill=BORDO_ACIK)
    simge_palet(c, x + boy * 0.35, y + boy * 0.4, boy * 0.6)


def kiyafet_ciz(c, kutu, sekil, rgb):
    """Kıyafet simgesi (kombin kartları için). sekil: oneriler.json'daki parça şekli."""
    x1, y1, x2, y2 = kutu
    w, h = x2 - x1, y2 - y1
    kenar = koyulastir(rgb, 0.65)

    def P(*nokt):
        return [(x1 + a * w, y1 + b * h) for a, b in nokt]
    if sekil in ("bluz", "kazak", "ceket"):
        kol = 0.55 if sekil == "bluz" else 0.95
        govde = P((0.30, 0.08), (0.42, 0.04), (0.58, 0.04), (0.70, 0.08), (0.95, 0.25), (0.95, kol), (0.80, kol),
                  (0.76, 0.40), (0.76, 0.96), (0.24, 0.96), (0.24, 0.40), (0.20, kol), (0.05, kol), (0.05, 0.25))
        c.polygon(govde, fill=rgb, outline=kenar)
        if sekil == "ceket":
            c.line(P((0.42, 0.04), (0.50, 0.50), (0.58, 0.04)), fill=kenar, width=2)
            c.line(P((0.50, 0.50), (0.50, 0.96)), fill=kenar, width=1)
        else:
            c.arc((x1 + 0.42 * w, y1 - 0.02 * h, x1 + 0.58 * w, y1 + 0.14 * h), 0, 180, fill=kenar, width=2)
    elif sekil in ("pantolon", "genis_pantolon"):
        ac = 0.0 if sekil == "pantolon" else 0.10
        c.polygon(P((0.25, 0.04), (0.75, 0.04), (0.78 + ac, 0.98), (0.56, 0.98), (0.50, 0.30),
                    (0.44, 0.98), (0.22 - ac, 0.98)), fill=rgb, outline=kenar)
        c.line(P((0.25, 0.12), (0.75, 0.12)), fill=kenar, width=1)
    elif sekil in ("kalem_etek", "a_etek"):
        ac = 0.06 if sekil == "kalem_etek" else 0.22
        c.polygon(P((0.28, 0.12), (0.72, 0.12), (0.72 + ac, 0.86), (0.28 - ac, 0.86)), fill=rgb, outline=kenar)
        c.line(P((0.28, 0.20), (0.72, 0.20)), fill=kenar, width=1)
    else:   # ayakkabı
        c.polygon(P((0.10, 0.55), (0.45, 0.55), (0.55, 0.68), (0.92, 0.74), (0.92, 0.86), (0.10, 0.86)),
                  fill=rgb, outline=kenar)
        c.rectangle(P((0.12, 0.86), (0.24, 0.95)), fill=kenar)


# =====================================================================
# Çoklu kişi bulma (canlı önizleme ve çekilen fotoğrafta AYNI kural)
# =====================================================================
def kisileri_sirala(kutular, genislik):
    """Kutuları alana göre büyükten küçüğe sıralar: en büyük = kameraya en yakın = Kişi 1 (Ön).
    Diğerleri, Kişi 1'e göre sağda mı solda mı olduğuna göre adlandırılır."""
    kutular = sorted(kutular, key=lambda k: (k[2] - k[0]) * (k[3] - k[1]), reverse=True)
    kisiler = []
    for i, k in enumerate(kutular):
        if len(kutular) == 1:
            ad = "Kişi 1"
        elif i == 0:
            ad = "Kişi 1 (Ön)"
        else:
            on_x = (kutular[0][0] + kutular[0][2]) / 2
            ad = f"Kişi {i + 1} ({'Sağ' if (k[0] + k[2]) / 2 > on_x else 'Sol'})"
        kisiler.append({"kutu": tuple(int(v) for v in k), "ad": ad})
    return kisiler


def poz_kutusu(noktalar, w, h):
    """33 vücut noktasından kişinin kutusu (baş üstü ve kenar payıyla)."""
    xs = [n.x * w for n in noktalar if (n.visibility or 1) > 0.3]
    ys = [n.y * h for n in noktalar if (n.visibility or 1) > 0.3]
    if len(xs) < 5:
        return None
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    px, pt = (x2 - x1) * 0.18, (y2 - y1) * 0.12
    return (max(x1 - px, 0), max(y1 - pt, 0), min(x2 + px, w), min(y2 + pt * 0.5, h))


def yuz_kutusu(nk, w, h):
    x1, y1 = nk.min(axis=0)
    x2, y2 = nk.max(axis=0)
    return (max(x1, 0), max(y1, 0), min(x2, w), min(y2, h))


_HOG = cv2.HOGDescriptor()
_HOG.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def hog_kisileri(bgr, genislik=640, min_puan=0.8, min_boy=0.35):
    """OpenCV HOG + SVM ile ayakta duran insanları bulur (gradyan yönü histogramları).
    Yanlış tespitleri elemek için: SVM puanı >= 0,8 ve kişi boyu karenin en az %35'i."""
    h, w = bgr.shape[:2]
    olcek = genislik / w
    kucuk = cv2.resize(bgr, (genislik, int(h * olcek)))
    kutular, puanlar = _HOG.detectMultiScale(kucuk, winStride=(8, 8), padding=(8, 8), scale=1.05)
    sonuc = []
    for (x, y, kw, kh), p in zip(kutular, np.ravel(puanlar)):
        if p >= min_puan and kh >= min_boy * kucuk.shape[0]:
            sonuc.append((x / olcek, y / olcek, (x + kw) / olcek, (y + kh) / olcek))
    return sonuc


class Bulucu:
    """MediaPipe modelleri: canlı (VIDEO) ve çekilen fotoğraf (IMAGE) için ayrı nesneler."""

    def __init__(self, mod):
        import mediapipe as mp
        import body
        import renk as R
        self.mp = mp
        kosu = mp.tasks.vision.RunningMode.VIDEO if mod == "video" else mp.tasks.vision.RunningMode.IMAGE
        self.video = mod == "video"
        self.poz = mp.tasks.vision.PoseLandmarker.create_from_options(mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=body.MODEL_YOLU), running_mode=kosu, num_poses=3))
        self.yuz = mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=R.MODEL_YOLU), running_mode=kosu, num_faces=3))

    def _goruntu(self, bgr):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def kisiler(self, bgr, zaman_ms=0):
        """Kişileri üç yöntemle bulur, çünkü MediaPipe vücut modeli aynı karede ikinci kişiyi
        kaçırabilir: 1) MediaPipe poz noktaları, 2) OpenCV HOG insan bulucusu,
        3) hiçbir kutunun içinde olmayan yüzler (yüzün altından aşağı uzanan kutu).
        Her ek kişi bölgesi sonra ayrıca kırpılıp analiz edilir."""
        h, w = bgr.shape[:2]
        g = self._goruntu(bgr)
        s = self.poz.detect_for_video(g, zaman_ms) if self.video else self.poz.detect(g)
        kutular = [k for k in (poz_kutusu(n, w, h) for n in s.pose_landmarks) if k]
        for k in hog_kisileri(bgr):                       # 2) OpenCV HOG insan bulucusu
            kx, ky = (k[0] + k[2]) / 2, (k[1] + k[3]) / 2
            if not any(p[0] <= kx <= p[2] and p[1] <= ky <= p[3] for p in kutular):
                kutular.append(k)
        for y in self._yuz_kutulari(g, w, h, zaman_ms):    # 3) vücudu kaçırılan yüzler
            yx, yy = (y[0] + y[2]) / 2, (y[1] + y[3]) / 2
            if any(k[0] <= yx <= k[2] and k[1] <= yy <= k[3] for k in kutular):
                continue
            yw, yh = y[2] - y[0], y[3] - y[1]
            kutular.append((max(yx - yw * 2.2, 0), max(y[1] - yh * 0.4, 0), min(yx + yw * 2.2, w), h))
        return kisileri_sirala(kutular, w)

    def _yuz_kutulari(self, g, w, h, zaman_ms):
        s = self.yuz.detect_for_video(g, zaman_ms) if self.video else self.yuz.detect(g)
        return [yuz_kutusu(np.array([[p.x * w, p.y * h] for p in f]), w, h) for f in s.face_landmarks]

    def yuzler(self, bgr, zaman_ms=0):
        h, w = bgr.shape[:2]
        return kisileri_sirala(self._yuz_kutulari(self._goruntu(bgr), w, h, zaman_ms), w)


# =====================================================================
# Analiz (tam çözünürlük, arka planda)
# =====================================================================
def _kirp(bgr, kutu, sol=0.0, ust=0.0, sag=0.0, alt=0.0):
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = kutu
    kw, kh = x2 - x1, y2 - y1
    x1, x2 = int(max(x1 - kw * sol, 0)), int(min(x2 + kw * sag, w))
    y1, y2 = int(max(y1 - kh * ust, 0)), int(min(y2 + kh * alt, h))
    return bgr[y1:y2, x1:x2]


def vucut_guveni(v, kalite):
    bo = v["bel_px"] / max(v["omuz_px"], 1)
    pay = AH.karar_payi(v["omuz_kalca"], v["bel_kalca"], bo)
    return AH.guven_skoru(1.0, min(max(pay / 0.05, 0.2), 1.0), kalite=kalite)


def renk_guveni(r, kalite):
    aci = r["cilt"].get("renk_acisi")
    pay = min(abs(aci - 50), abs(aci - 58)) if aci is not None else 3
    return AH.guven_skoru(1.0, min(max(pay / 6, 0.2), 1.0), kalite=kalite)


def renk_uyumu(kombin, kontrast):
    """Kombinin açık-koyu farkının, kişinin saç-ten kontrastına yakınlığı (%50-%100).
    Yüksek kontrastlı kişiye net zıtlıklar, düşük kontrastlıya yumuşak geçişler yakışır."""
    Ls = []
    for p in kombin["parcalar"]:
        r, g, b = hex_rgb(p["hex"])
        lab = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2LAB)[0, 0]
        Ls.append(float(lab[0]) * 100 / 255)
    kombin_farki = max(Ls) - min(Ls)
    hedef = {"Düşük": 20, "Orta": 40, "Yüksek": 60}.get(kontrast, 40)
    return int(round(100 * (0.5 + 0.5 * (1 - min(abs(kombin_farki - hedef) / 50, 1)))))


NOTR_PALET = {"acik": ("Krem", "#EDE6DA"), "koyu": ("Lacivert", "#22304A"),
              "vurgu": ("Bordo", "#6B2420"), "notr": ("Gri", "#8C8C8C")}


def notr_kombinler(tip):
    """Renk analizi yokken kombin kesimlerini nötr renklerle gösterir."""
    import re
    sonuc = []
    for sira, sablon in enumerate(VERI["vucut_tipleri"][tip]["kombinler"]):
        parcalar = []
        for parca in ("ust", "alt", "ayakkabi"):
            metin = sablon[parca]
            rol = re.search(r"\{(\w+)\}", metin).group(1)
            ad, hx = NOTR_PALET[rol]
            parcalar.append({"tur": parca, "metin": metin.replace("{" + rol + "}", ad.lower()), "renk_adi": ad,
                             "hex": hx, "sekil": sablon["sekil"].get(parca, "ayakkabi")})
        sonuc.append({"baslik": sablon["baslik"], "parcalar": parcalar, "foto": kombin_fotosu(tip, sira)})
    return sonuc


def analiz_et(fotolar, mod, secim, ilerleme):
    """fotolar: {'vucut': bgr, 'yuz': bgr}; secim: 0, 1, ... ya da 'hepsi'.
    Her seçilen kişi için vücut ve/veya renk analizi yapar."""
    import body
    import renk as R
    from preprocess import boyutlandir, on_isle
    bulucu = Bulucu("image")
    sonuclar = []

    ilerleme["adim"] = "Kişiler bulunuyor"
    vucut_kisileri = bulucu.kisiler(boyutlandir(fotolar["vucut"], 1280)) if "vucut" in fotolar else []
    yuz_kisileri = bulucu.yuzler(boyutlandir(fotolar["yuz"], 1280)) if "yuz" in fotolar else []
    kisi_sayisi = max(len(vucut_kisileri), len(yuz_kisileri), 1)
    sirasi = list(range(kisi_sayisi)) if secim == "hepsi" else [min(secim, kisi_sayisi - 1)]

    for i in sirasi:
        kisi = {"ad": f"Kişi {i + 1}", "vucut": None, "renk": None, "hata": [], "foto": None}
        if "vucut" in fotolar:
            ilerleme["adim"] = f"{kisi['ad']}: vücut ölçülüyor"
            foto = boyutlandir(fotolar["vucut"], 1280)
            if i >= len(vucut_kisileri):
                kirpik = foto if (i == 0 and not vucut_kisileri) else None   # bulunmayan kişiye başkasının sonucu yazılmaz
            elif len(vucut_kisileri) == 1:
                kirpik = foto
            else:
                kirpik = _kirp(foto, vucut_kisileri[i]["kutu"], 0.10, 0.04, 0.10, 0.04)
            if kirpik is None:
                kisi["hata"].append("Bu kişi tam boy fotoğrafta bulunamadı.")
            else:
                islenmis = on_isle(kirpik)
                cizim = islenmis.copy()
                v = body.vucut_analizi(islenmis, cizim)
                if v.get("basarili"):
                    v["guven"] = vucut_guveni(v, AH.kalite_raporu(kirpik)["genel"])
                    kisi["vucut"], kisi["foto"], kisi["vucut_cizim"] = v, kirpik, cizim
                else:
                    kisi["hata"].append(v.get("hata", "Vücut analizi yapılamadı."))
        if "yuz" in fotolar:
            ilerleme["adim"] = f"{kisi['ad']}: renk analizi"
            foto = boyutlandir(fotolar["yuz"], 1280)
            if i < len(yuz_kisileri):
                kirpik = _kirp(foto, yuz_kisileri[i]["kutu"], 0.8, 1.0, 0.8, 0.5) if len(yuz_kisileri) > 1 else foto
                if min(kirpik.shape[:2]) < 480:      # küçük yüzü büyüt (Hafta 3: resize)
                    kat = 480 / min(kirpik.shape[:2])
                    kirpik = cv2.resize(kirpik, None, fx=kat, fy=kat, interpolation=cv2.INTER_CUBIC)
                r = R.renk_analizi(boyutlandir(kirpik))
                if r.get("basarili"):
                    r["guven"] = renk_guveni(r, AH.kalite_raporu(kirpik)["genel"])
                    kisi["renk"] = r
                    kisi["yuz_foto"] = kirpik
                    if kisi["foto"] is None:
                        kisi["foto"] = kirpik
                else:
                    kisi["hata"].append(r.get("hata", "Renk analizi yapılamadı."))
            else:
                kisi["hata"].append("Bu kişinin yüzü yüz fotoğrafında bulunamadı.")

        ilerleme["adim"] = f"{kisi['ad']}: kombinler hazırlanıyor"
        tip = kisi["vucut"]["tip"] if kisi["vucut"] else None
        mevsim = kisi["renk"]["mevsim"] if kisi["renk"] else None
        if tip and mevsim:
            kisi["kombinler"] = kombin_uret(tip, mevsim)
        elif tip:
            kisi["kombinler"] = notr_kombinler(tip)
        else:
            kisi["kombinler"] = []
        kontrast = kisi["renk"]["kontrast"] if kisi["renk"] else None
        for k in kisi["kombinler"]:
            k["renk_uyumu"] = renk_uyumu(k, kontrast) if kontrast else None
        v, r = kisi["vucut"], kisi["renk"]
        kisi["gerekceler"] = gerekceli_kurallar(
            tip, mevsim, v["omuz_kalca"] if v else None, v["bel_kalca"] if v else None,
            r["cilt"]["alt_ton"] if r else None, None)
        for ad, x in (("Vücut", v), ("Renk", r)):       # hangi ölçümün güveni düşükse onu söyle
            if x and x["guven"] < 0.55:
                kisi["gerekceler"].insert(0, f"Not: {ad} ölçümünün güveni düşük (%{x['guven'] * 100:.0f}); "
                                             "daha iyi ışıkta tekrar çekerek doğrula.")
        kisi["secili"] = set()
        sonuclar.append(kisi)
    ilerleme["adim"] = "Tamamlandı"
    return sonuclar


# =====================================================================
# Uygulama durumu ve ekran çizimi
# =====================================================================
class Uygulama:
    def __init__(self):
        self.ekran = "giris"
        self.mod = "tam"
        self.kamera_durumu = "Kamera kontrol ediliyor"
        self.kisiler = []           # canlı önizlemedeki kişiler
        self.secim = 0              # 0, 1, ... ya da "hepsi"
        self.fotolar = {}           # {'vucut': bgr, 'yuz': bgr}
        self.cekim = None           # (alan, bitiş zamanı)
        self.toplanan = []
        self.ilerleme = {"adim": ""}
        self.is_parcacigi = None
        self.sonuclar = []
        self.aktif = 0
        self.bildirim, self.bildirim_bitis = "", 0.0
        self.butonlar = []

    # ---------- ortak parçalar ----------
    def buton(self, c, kutu, yazi, eylem, tur="birincil", font=None):
        font = font or F["buton"]
        x1, y1, x2, y2 = kutu
        if tur == "birincil":
            c.rounded_rectangle(kutu, radius=8, fill=BORDO)
            renk = (255, 250, 245)
        elif tur == "pasif":
            c.rounded_rectangle(kutu, radius=8, fill=KUM)
            renk = (250, 246, 239)
        else:
            c.rounded_rectangle(kutu, radius=8, fill=KART, outline=BORDO_ACIK, width=1)
            renk = BORDO
        tw = c.textlength(yazi, font=font)
        c.text(((x1 + x2 - tw) / 2, (y1 + y2) / 2 - font.size * 0.62), yazi, font=font, fill=renk)
        if eylem and tur != "pasif":
            self.butonlar.append((kutu, eylem))

    def ust_bar(self, c, adim):
        c.rectangle((0, 0, W, 40), fill=KART)
        c.line((0, 40, W, 40), fill=CIZGI)
        c.rounded_rectangle((16, 13, 30, 27), radius=3, fill=BORDO)
        ad = dict(EKRANLAR)[adim]
        c.text((38, 12), f"STİL ANALİZ — {ad}", font=F["kalin13"], fill=METIN)
        for i, (anahtar, _) in enumerate(EKRANLAR):
            x = W - 16 - (4 - i) * 30
            aktif = anahtar == adim
            c.rounded_rectangle((x, 11, x + 24, 29), radius=5, fill=BORDO if aktif else ZEMIN,
                                outline=None if aktif else CIZGI)
            t = f"0{i + 1}"
            c.text((x + 12 - c.textlength(t, font=F["etiket"]) / 2, 13), t, font=F["etiket"],
                   fill=(255, 250, 245) if aktif else YUMUSAK)
        if adim != "giris":
            onceki = {"secim": "giris", "kamera": "secim", "sonuc": "kamera"}[adim]
            c.text((W - 16 - 4 * 30 - 46, 11), "‹ Geri", font=F["kalin13"], fill=BORDO)
            self.butonlar.append(((W - 16 - 4 * 30 - 52, 6, W - 16 - 4 * 30 - 4, 34), ("git", onceki)))

    def alt_bilgi(self, c, metin):
        c.line((20, H - 34, W - 20, H - 34), fill=CIZGI)
        tw = c.textlength(metin, font=F["mini"])
        c.text(((W - tw) / 2, H - 25), metin, font=F["mini"], fill=YUMUSAK)

    # ---------- 01 Giriş ----------
    def ciz_giris(self, c, pil):
        self.ust_bar(c, "giris")
        t = "STİL ANALİZ"
        c.text(((W - c.textlength(t, font=F["logo"])) / 2, 78), t, font=F["logo"], fill=BORDO)
        alt = "Görüntü İşleme ile Kişisel Stil ve Oran Analizi Laboratuvarı. Benzersiz özelliklerinizi ve ideal stilinizi keşfedin."
        for i, s in enumerate(sar(c, alt, F["alt"], 400)):
            c.text(((W - c.textlength(s, font=F["alt"])) / 2, 142 + i * 21), s, font=F["alt"], fill=METIN)
        manken_ciz(c, W / 2 - 40, 225, 300)
        palet = ["#E8B4B8", "#B5A1D6", "#7FA7C9", "#5F8A6B", "#D9A441", "#C9773C", "#8C3B2E", "#4A3A5E",
                 "#2F4858", "#9B6B43", "#D6CFC4", "#6B2420"]
        renk_carki(c, W / 2 + 85, 430, 62, palet)
        self.buton(c, (W / 2 - 110, 560, W / 2 + 110, 604), "Mod Seçimine Geç  →", ("git", "secim"))
        durum_renk = YESIL if "hazır" in self.kamera_durumu else KARAMEL
        metin = f"Görüntü İşleme Laboratuvarı v3.0  ·  {self.kamera_durumu}"
        tw = c.textlength(metin, font=F["mini"])
        c.line((20, H - 34, W - 20, H - 34), fill=CIZGI)
        c.ellipse(((W - tw) / 2 - 14, H - 22, (W - tw) / 2 - 6, H - 14), fill=durum_renk)
        c.text(((W - tw) / 2, H - 25), metin, font=F["mini"], fill=YUMUSAK)

    # ---------- 02 Analiz seçimi ----------
    def ciz_secim(self, c, pil):
        self.ust_bar(c, "secim")
        c.text((24, 60), "ANALİZ TÜRÜNÜ SEÇİN", font=F["baslik"], fill=METIN)
        c.text((24, 88), "Başlamak istediğiniz analiz modunu seçin", font=F["alt"], fill=YUMUSAK)
        simgeler = {"vucut": simge_vucut, "renk": simge_palet, "tam": simge_kamera_palet}
        y = 124
        for anahtar in ("vucut", "renk", "tam"):
            baslik, aciklama, dugme = MODLAR[anahtar]
            onerilen = anahtar == "tam"
            yuks = 176 if onerilen else 160
            c.rounded_rectangle((20, y, W - 20, y + yuks), radius=12, fill=BORDO_TINT if onerilen else KART,
                                outline=BORDO_ACIK if onerilen else CIZGI, width=2 if onerilen else 1)
            ic = y + 14
            if onerilen:
                etiket = "ÖNERİLEN · TAM ANALİZ"
                ew = c.textlength(etiket, font=F["etiket"]) + 30
                c.rounded_rectangle((130, ic, 130 + ew, ic + 20), radius=10, fill=KART, outline=BORDO_ACIK)
                tik(c, 140, ic + 6, 8, BORDO, 2)
                c.text((154, ic + 3), etiket, font=F["etiket"], fill=BORDO)
                ic += 28
            simgeler[anahtar](c, 40, ic + 2, 70)
            c.text((130, ic), baslik, font=F["kart"], fill=METIN)
            for i, s in enumerate(sar(c, aciklama, F["govde"], W - 170)):
                c.text((130, ic + 26 + i * 18), s, font=F["govde"], fill=YUMUSAK)
            self.buton(c, (130, y + yuks - 48, 130 + c.textlength(dugme, font=F["buton"]) + 36, y + yuks - 14),
                       dugme, ("mod", anahtar), tur="birincil" if onerilen else "ikincil")
            y += yuks + 14
        self.alt_bilgi(c, "Seçilen moda göre kamera ve çekim yönlendirmeleri etkinleşir.")

    # ---------- 03 Kamera ve çekim ----------
    def gerekli_alanlar(self):
        return {"vucut": ["vucut"], "renk": ["yuz"], "tam": ["vucut", "yuz"]}[self.mod]

    def ciz_kamera(self, c, pil, onizleme):
        self.ust_bar(c, "kamera")
        c.rounded_rectangle((14, 52, W - 14, 52 + 32 + ONIZLEME[1] + 14), radius=12, fill=KART, outline=CIZGI)
        c.text((28, 60), "Canlı Kamera Önizleme", font=F["kalin13"], fill=METIN)
        c.text((W - 28 - c.textlength(MODLAR[self.mod][0], font=F["kucuk"]), 61), MODLAR[self.mod][0],
               font=F["kucuk"], fill=YUMUSAK)
        ox, oy = 20, 84
        if onizleme is not None:
            pil.paste(Image.fromarray(cv2.cvtColor(onizleme, cv2.COLOR_BGR2RGB)), (ox, oy))
        else:
            c.rectangle((ox, oy, ox + ONIZLEME[0], oy + ONIZLEME[1]), fill=(60, 50, 46))
            m = "Kamera bulunamadı — Dosyadan fotoğraf yükleyebilirsin"
            c.text((ox + (ONIZLEME[0] - c.textlength(m, font=F["govde"])) / 2, oy + 130), m, font=F["govde"],
                   fill=(240, 232, 222))
        # Çoklu kişi seçimi
        n = len(self.kisiler)
        if n >= 2:
            by = oy + ONIZLEME[1] - 62
            c.rounded_rectangle((ox + 60, by, ox + ONIZLEME[0] - 60, by + 56), radius=10, fill=(255, 250, 245))
            mesaj = f"{n} kişi algılandı — Kimi analiz edelim?"
            c.text((ox + (ONIZLEME[0] - c.textlength(mesaj, font=F["kalin13"])) / 2, by + 5), mesaj,
                   font=F["kalin13"], fill=METIN)
            secenekler = [(i, k["ad"]) for i, k in enumerate(self.kisiler[:3])] + [("hepsi", "Hepsi" if n > 2 else "Her ikisi")]
            genislik = sum(c.textlength(a, font=F["etiket"]) + 20 for _, a in secenekler) + 6 * (len(secenekler) - 1)
            bx = ox + (ONIZLEME[0] - genislik) / 2
            for anahtar, ad in secenekler:
                bw = c.textlength(ad, font=F["etiket"]) + 20
                secili = self.secim == anahtar
                c.rounded_rectangle((bx, by + 28, bx + bw, by + 50), radius=6, fill=BORDO if secili else KART,
                                    outline=BORDO_ACIK)
                c.text((bx + 10, by + 31), ad, font=F["etiket"], fill=(255, 250, 245) if secili else BORDO)
                self.butonlar.append(((bx, by + 28, bx + bw, by + 50), ("kisi", anahtar)))
                bx += bw + 6
        elif onizleme is not None:
            m = "1 kişi algılandı" if n == 1 else ("Yüzünü kameraya yaklaştır" if self.mod == "renk" else "Kadraja gir, tam boy görün")
            mw = c.textlength(m, font=F["etiket"]) + 20
            c.rounded_rectangle((ox + 10, oy + ONIZLEME[1] - 32, ox + 10 + mw, oy + ONIZLEME[1] - 10), radius=11,
                                fill=(255, 250, 245))
            c.text((ox + 20, oy + ONIZLEME[1] - 29), m, font=F["etiket"], fill=METIN)

        # Fotoğraf çekim alanları
        y = 52 + 32 + ONIZLEME[1] + 26
        c.text((20, y), "FOTOĞRAF ÇEKİM ALANLARI", font=F["etiket"], fill=KARAMEL)
        y += 20
        alanlar = {"vucut": ("Vücut / Tam Boy Fotoğrafı", "2–3 m uzaklaş, önden ve tam boy görün."),
                   "yuz": ("Yüz / Renk Fotoğrafı", "Kameraya yaklaş, yüzün gün ışığında olsun.")}
        for no, alan in enumerate(self.gerekli_alanlar(), 1):
            baslik, ipucu = alanlar[alan]
            c.rounded_rectangle((20, y, W - 20, y + 96), radius=10, fill=KART, outline=CIZGI)
            c.text((34, y + 10), f"{no}. {baslik}", font=F["kalin13"], fill=METIN)
            c.text((34, y + 30), ipucu, font=F["kucuk"], fill=YUMUSAK)
            cekiliyor = self.cekim and self.cekim[0] == alan
            self.buton(c, (34, y + 52, 160, y + 82), "Çekiliyor…" if cekiliyor else "Fotoğraf Çek",
                       ("cek", alan), tur="pasif" if (cekiliyor or onizleme is None) else "birincil", font=F["etiket"])
            self.buton(c, (168, y + 52, 262, y + 82), "Dosyadan", ("dosya", alan), tur="ikincil", font=F["etiket"])
            if alan in self.fotolar:
                tik(c, 274, y + 62, 10, YESIL, 2)
                c.text((290, y + 59), "Tamamlandı", font=F["kucuk"], fill=YESIL)
                kucuk = self.fotolar[alan]
                kh = 80
                kw = int(kucuk.shape[1] * kh / kucuk.shape[0])
                kw = min(kw, 110)
                im = Image.fromarray(cv2.cvtColor(cv2.resize(kucuk, (kw, kh), interpolation=cv2.INTER_AREA),
                                                  cv2.COLOR_BGR2RGB))
                pil.paste(im, (W - 32 - kw, y + 8))
            else:
                c.text((274, y + 59), "Bekleniyor", font=F["kucuk"], fill=YUMUSAK)
            y += 106
        hazir = all(a in self.fotolar for a in self.gerekli_alanlar())
        calisiyor = self.is_parcacigi is not None and self.is_parcacigi.is_alive()
        self.buton(c, (20, H - 92, W - 20, H - 48), "ANALİZ EDİLİYOR…" if calisiyor else "ANALİZİ BAŞLAT",
                   ("analiz",), tur="birincil" if hazir and not calisiyor else "pasif")
        if calisiyor:
            m = self.ilerleme.get("adim", "")
            c.text(((W - c.textlength(m, font=F["kucuk"])) / 2, H - 30), m, font=F["kucuk"], fill=YUMUSAK)
        else:
            self.alt_bilgi(c, "Önizleme küçük karede, analiz tam çözünürlükteki en net karede yapılır.")

    # ---------- 04 Kombinlerim ----------
    def ciz_sonuc(self, c, pil):
        self.ust_bar(c, "sonuc")
        c.text((24, 54), "GİYMEK İSTEDİĞİM KOMBİNLER", font=F["baslik"], fill=METIN)
        c.text((24, 82), "Analiz sonuçlarınıza özel seçilen kombinler", font=F["alt"], fill=YUMUSAK)
        if not self.sonuclar:
            c.text((24, 130), "Henüz analiz yok.", font=F["alt"], fill=YUMUSAK)
            return
        y = 108
        if len(self.sonuclar) > 1:                      # kişi sekmeleri
            x = 24
            for i, k in enumerate(self.sonuclar):
                bw = c.textlength(k["ad"], font=F["etiket"]) + 24
                c.rounded_rectangle((x, y, x + bw, y + 24), radius=12, fill=BORDO if i == self.aktif else KART,
                                    outline=BORDO_ACIK)
                c.text((x + 12, y + 5), k["ad"], font=F["etiket"], fill=(255, 250, 245) if i == self.aktif else BORDO)
                self.butonlar.append(((x, y, x + bw, y + 24), ("aktif", i)))
                x += bw + 8
            y += 32
        kisi = self.sonuclar[self.aktif]
        v, r = kisi["vucut"], kisi["renk"]
        # Özet şeridi
        parcalar = []
        if v:
            parcalar.append(f"{v['tip']} · güven %{v['guven'] * 100:.0f}")
        if r:
            parcalar.append(f"{r['mevsim']} · {r['cilt']['alt_ton']} alt ton · güven %{r['guven'] * 100:.0f}")
        x = 24
        for p in parcalar:
            pw = c.textlength(p, font=F["etiket"]) + 20
            c.rounded_rectangle((x, y, x + pw, y + 22), radius=11, fill=BORDO_TINT)
            c.text((x + 10, y + 4), p, font=F["etiket"], fill=BORDO)
            x += pw + 8
        y += 30
        for h in kisi["hata"][:2]:
            c.text((24, y), h, font=F["kucuk"], fill=(160, 60, 40))
            y += 18

        kombinler = kisi["kombinler"]
        if not kombinler:
            self._renk_paleti_karti(c, y, r)
            y += 230
        for i, k in enumerate(kombinler[:4]):
            self._kombin_karti(c, pil, y, i, k, kisi, v is not None)
            y += 92
        if v:
            yak = VERI["vucut_tipleri"][v["tip"]]["yakisanlar"]
            kesim = ", ".join(yak.get("Üst", [])[:2] + yak.get("Alt", [])[:1])
            c.rounded_rectangle((20, y, W - 20, y + 58), radius=10, fill=ZEMIN, outline=CIZGI)
            c.text((32, y + 8), "Vücut Tipine Göre Önerilen Kesimler:", font=F["kalin13"], fill=METIN)
            satirlar = sar(c, kesim, F["kucuk"], W - 64)
            for j, s in enumerate(satirlar[:2]):
                c.text((32, y + 28 + j * 15), s, font=F["kucuk"], fill=YUMUSAK)
        self.buton(c, (20, H - 92, W / 2 - 6, H - 50), "Kombinleri Kaydet", ("kaydet",), tur="ikincil")
        self.buton(c, (W / 2 + 6, H - 92, W - 20, H - 50), "Rapor Çıktısı Al", ("rapor",), tur="ikincil")
        self.alt_bilgi(c, "Giymek istediğin kombinlerin kutusunu işaretle, sonra kaydet ya da rapor al.")

    def _kombin_karti(self, c, pil, y, i, k, kisi, vucuda_uygun):
        secili = i in kisi["secili"]
        c.rounded_rectangle((20, y, W - 20, y + 84), radius=10, fill=KART, outline=BORDO_ACIK if secili else CIZGI,
                            width=2 if secili else 1)
        c.rounded_rectangle((32, y + 10, 48, y + 26), radius=3, fill=BORDO if secili else KART, outline=BORDO_ACIK)
        if secili:
            tik(c, 35, y + 13, 10, (255, 250, 245), 2)
        self.butonlar.append(((20, y, W - 20, y + 84), ("isaret", i)))
        c.text((56, y + 9), f"Kombin {i + 1}: {k['baslik']}", font=F["kalin13"], fill=METIN)
        x = 34
        foto_yolu = KLASOR / k["foto"].replace("kombin-foto", "kombin_fotolar") if k.get("foto") else None
        if foto_yolu and foto_yolu.exists():
            im = Image.open(foto_yolu).convert("RGB")
            im.thumbnail((40, 52))
            pil.paste(im, (x, y + 30))
            x += 48
        for p in k["parcalar"]:
            kiyafet_ciz(c, (x, y + 30, x + 40, y + 80), p["sekil"], hex_rgb(p["hex"]))
            x += 44
        tx = x + 10
        if vucuda_uygun:
            tik(c, tx, y + 36, 9, YESIL, 2)
            c.text((tx + 14, y + 32), "Vücuda uygun", font=F["kucuk"], fill=YESIL)
        if k.get("renk_uyumu") is not None:
            c.text((tx, y + 50), f"%{k['renk_uyumu']} renk uyumu", font=F["kucuk"], fill=METIN)
        else:
            c.text((tx, y + 50), "Renk analizi yok", font=F["kucuk"], fill=YUMUSAK)
        aciklama = " · ".join(p["renk_adi"] for p in k["parcalar"])
        c.text((tx, y + 66), aciklama[:34], font=F["mini"], fill=YUMUSAK)

    def _renk_paleti_karti(self, c, y, r):
        c.rounded_rectangle((20, y, W - 20, y + 220), radius=10, fill=KART, outline=CIZGI)
        if not r:
            c.text((34, y + 14), "Sonuç bulunamadı.", font=F["kalin13"], fill=METIN)
            return
        m = VERI["mevsimler"][r["mevsim"]]
        c.text((34, y + 12), f"Renk paletin · {r['mevsim']}", font=F["kart"], fill=METIN)
        for j, s in enumerate(sar(c, m["tanim"], F["kucuk"], W - 80)[:2]):
            c.text((34, y + 38 + j * 16), s, font=F["kucuk"], fill=YUMUSAK)
        for j, rr in enumerate(m["palet"][:8]):
            cx = 34 + j * 58
            c.ellipse((cx, y + 80, cx + 40, y + 120), fill=hex_rgb(rr["hex"]), outline=CIZGI)
            c.text((cx, y + 124), rr["ad"][:9], font=F["mini"], fill=YUMUSAK)
        c.text((34, y + 150), "Metal: " + m["metal"], font=F["kucuk"], fill=METIN)
        c.text((34, y + 170), "Kaçın: " + ", ".join(x["ad"] for x in m["kacin"][:3]), font=F["kucuk"], fill=METIN)
        c.text((34, y + 192), "Kombinler için Tam Analiz yap.", font=F["kucuk"], fill=BORDO)

    # ---------- tüm ekran ----------
    def ciz(self, onizleme=None):
        self.butonlar = []
        pil = Image.new("RGB", (W, H), ZEMIN)
        c = ImageDraw.Draw(pil)
        {"giris": self.ciz_giris, "secim": self.ciz_secim, "sonuc": self.ciz_sonuc}.get(
            self.ekran, lambda c_, p_: self.ciz_kamera(c_, p_, onizleme))(c, pil)
        if time.time() < self.bildirim_bitis:
            tw = c.textlength(self.bildirim, font=F["kalin13"])
            c.rounded_rectangle(((W - tw) / 2 - 18, H - 140, (W + tw) / 2 + 18, H - 106), radius=17, fill=METIN)
            c.text(((W - tw) / 2, H - 132), self.bildirim, font=F["kalin13"], fill=(255, 250, 245))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    def bildir(self, metin, sure=4.0):
        self.bildirim, self.bildirim_bitis = metin, time.time() + sure

    def tikla(self, x, y):
        for (x1, y1, x2, y2), eylem in reversed(self.butonlar):
            if x1 <= x <= x2 and y1 <= y <= y2:
                return eylem
        return None


# =====================================================================
# Önizleme çizimi, kaydetme ve rapor
# =====================================================================
def onizleme_hazirla(kare, kisiler, secim, geri_sayim=None):
    """Kareyi önizleme kutusuna sığdırır, kişi kutularını ve geri sayımı çizer."""
    h, w = kare.shape[:2]
    olcek = min(ONIZLEME[0] / w, ONIZLEME[1] / h)
    k = cv2.resize(kare, (int(w * olcek), int(h * olcek)), interpolation=cv2.INTER_AREA)
    tuval = np.full((ONIZLEME[1], ONIZLEME[0], 3), (46, 50, 60), np.uint8)
    ox, oy = (ONIZLEME[0] - k.shape[1]) // 2, (ONIZLEME[1] - k.shape[0]) // 2
    tuval[oy:oy + k.shape[0], ox:ox + k.shape[1]] = k
    pil = Image.fromarray(cv2.cvtColor(tuval, cv2.COLOR_BGR2RGB))
    c = ImageDraw.Draw(pil)
    for i, kisi in enumerate(kisiler):
        x1, y1, x2, y2 = [int(v * olcek) for v in kisi["kutu"]]
        x1, x2, y1, y2 = x1 + ox, x2 + ox, y1 + oy, y2 + oy
        vurgulu = secim == "hepsi" or secim == i
        renk = (255, 250, 245) if vurgulu else (190, 180, 170)
        c.rectangle((x1, y1, x2, y2), outline=renk, width=3 if vurgulu else 1)
        tw = c.textlength(kisi["ad"], font=F["etiket"]) + 12
        c.rectangle((x1, y1, x1 + tw, y1 + 18), fill=BORDO if vurgulu else (90, 80, 76))
        c.text((x1 + 6, y1 + 2), kisi["ad"], font=F["etiket"], fill=(255, 250, 245))
    if geri_sayim is not None:
        cx, cy, r = ONIZLEME[0] // 2, ONIZLEME[1] // 2, 54
        c.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 250, 245), outline=BORDO, width=4)
        t = str(geri_sayim)
        c.text((cx - c.textlength(t, font=F["sayi"]) / 2, cy - 58), t, font=F["sayi"], fill=BORDO)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def kombinleri_kaydet(uyg):
    KAYIT.mkdir(exist_ok=True)
    yol = KAYIT / "kombinlerim.json"
    try:
        kayitlar = json.loads(yol.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        kayitlar = []
    adet = 0
    for kisi in uyg.sonuclar:
        secilenler = [kisi["kombinler"][i] for i in sorted(kisi["secili"]) if i < len(kisi["kombinler"])]
        if not secilenler:
            continue
        kayitlar.append({
            "zaman": datetime.now().strftime("%Y-%m-%d %H:%M"), "kisi": kisi["ad"],
            "vucut_tipi": kisi["vucut"]["tip"] if kisi["vucut"] else None,
            "mevsim": kisi["renk"]["mevsim"] if kisi["renk"] else None,
            "kombinler": [{"baslik": k["baslik"], "parcalar": [p["metin"] for p in k["parcalar"]],
                           "renk_uyumu": k.get("renk_uyumu")} for k in secilenler],
        })
        adet += len(secilenler)
    yol.write_text(json.dumps(kayitlar, ensure_ascii=False, indent=2), encoding="utf-8")
    return adet


def rapor_olustur(uyg, ac=True):
    """Her kişi için bir sayfa: fotoğraf, ölçümler, palet, gerekçeli kurallar, seçilen kombinler. PDF."""
    KAYIT.mkdir(exist_ok=True)
    sayfalar = []
    RW, RH = 1240, 1754
    fb = {"b": _font(SERIF, 54), "h": _font(KALIN, 30), "g": _font(DUZ, 24), "k": _font(DUZ, 20), "e": _font(KALIN, 22)}
    for kisi in uyg.sonuclar:
        s = Image.new("RGB", (RW, RH), (255, 253, 249))
        c = ImageDraw.Draw(s)
        c.rectangle((0, 0, RW, 150), fill=BORDO)
        c.text((70, 40), "Stil Analiz Raporu", font=fb["b"], fill=(255, 250, 245))
        c.text((RW - 520, 64), f"{kisi['ad']} · {datetime.now():%d.%m.%Y %H:%M}", font=fb["g"], fill=(240, 225, 215))
        y = 200
        if kisi.get("foto") is not None:
            f = kisi["foto"]
            fh = 460
            fw = min(int(f.shape[1] * fh / f.shape[0]), 380)
            im = Image.fromarray(cv2.cvtColor(cv2.resize(f, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            s.paste(im, (70, y))
        x = 500
        v, r = kisi["vucut"], kisi["renk"]
        if v:
            c.text((x, y), f"Vücut tipi: {v['tip']}", font=fb["h"], fill=METIN)
            c.text((x, y + 44), f"Omuz/kalça {v['omuz_kalca']:.2f} · Bel/kalça {v['bel_kalca']:.2f} · güven %{v['guven'] * 100:.0f}",
                   font=fb["k"], fill=YUMUSAK)
            if v.get("ysa"):
                c.text((x, y + 74), f"YSA ikinci görüşü: {v['ysa']['tip']} (%{v['ysa']['olasilik'] * 100:.0f})",
                       font=fb["k"], fill=YUMUSAK)
            y += 120
        if r:
            c.text((x, y), f"Renk mevsimi: {r['mevsim']}", font=fb["h"], fill=METIN)
            c.text((x, y + 44), f"{r['cilt']['ten_tonu']} ten · {r['cilt']['alt_ton']} alt ton · kontrast {r['kontrast'].lower()}",
                   font=fb["k"], fill=YUMUSAK)
            for j, rr in enumerate(VERI["mevsimler"][r["mevsim"]]["palet"][:8]):
                c.ellipse((x + j * 80, y + 84, x + j * 80 + 60, y + 144), fill=hex_rgb(rr["hex"]), outline=CIZGI)
            y += 170
        y = max(y, 700)
        c.text((70, y), "Neden bu öneriler?", font=fb["h"], fill=BORDO)
        y += 46
        for kural in kisi["gerekceler"]:
            for satir in sar(c, "•  " + kural, fb["k"], RW - 140):
                c.text((70, y), satir, font=fb["k"], fill=METIN)
                y += 28
            y += 6
        secilen = [kisi["kombinler"][i] for i in sorted(kisi["secili"])] or kisi["kombinler"][:2]
        y += 20
        c.text((70, y), "Seçtiğim kombinler" if kisi["secili"] else "Önerilen kombinler", font=fb["h"], fill=BORDO)
        y += 50
        for k in secilen:
            if y > RH - 220:
                break
            c.rounded_rectangle((70, y, RW - 70, y + 170), radius=16, outline=CIZGI, width=2)
            c.text((100, y + 18), k["baslik"], font=fb["e"], fill=METIN)
            kx = 100
            for p in k["parcalar"]:
                kiyafet_ciz(c, (kx, y + 56, kx + 80, y + 156), p["sekil"], hex_rgb(p["hex"]))
                kx += 96
            for j, p in enumerate(k["parcalar"]):
                c.text((kx + 30, y + 58 + j * 30), p["metin"], font=fb["k"], fill=METIN)
            y += 190
        c.text((70, RH - 80), "Stil Analiz · Görüntü işleme: OpenCV + MediaPipe · Fotoğraflar yalnızca bu bilgisayarda saklanır.",
               font=fb["k"], fill=YUMUSAK)
        sayfalar.append(s)
    if not sayfalar:
        return None
    yol = KAYIT / f"rapor_{datetime.now():%Y%m%d_%H%M%S}.pdf"
    sayfalar[0].save(str(yol), "PDF", resolution=150, save_all=True, append_images=sayfalar[1:])
    if ac:
        try:
            os.startfile(str(yol))
        except AttributeError:
            pass
    return yol


def dosyadan_sec():
    try:
        import tkinter as tk
        from tkinter import filedialog
        kok = tk.Tk()
        kok.withdraw()
        kok.attributes("-topmost", True)
        yol = filedialog.askopenfilename(initialdir=str(KLASOR / "ornek_fotolar"), title="Fotoğraf seç",
                                         filetypes=[("Fotoğraf", "*.jpg *.jpeg *.png"), ("Tümü", "*.*")])
        kok.destroy()
    except Exception:
        return None
    if not yol:
        return None
    return cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR)


def en_net(kareler):
    """Toplanan karelerden en net olanı (Laplacian varyansı en yüksek) seçer."""
    return max(kareler, key=lambda k: cv2.Laplacian(cv2.cvtColor(k, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def ekran_olcegi():
    try:
        import ctypes
        return min(1.0, ctypes.windll.user32.GetSystemMetrics(0) * 0.95 / W,
                   ctypes.windll.user32.GetSystemMetrics(1) * 0.88 / H)
    except (AttributeError, OSError):
        return 1.0


# =====================================================================
# Ana döngü
# =====================================================================
def main():
    uyg = Uygulama()
    kamera = {"nesne": None}

    def kamera_ac():
        k = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not k.isOpened():
            k = cv2.VideoCapture(0)
        if k.isOpened():
            k.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            k.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            kamera["nesne"] = k
            uyg.kamera_durumu = "Kamera bağlantısı hazır"
        else:
            uyg.kamera_durumu = "Kamera bulunamadı (dosyadan yükleyebilirsin)"

    threading.Thread(target=kamera_ac, daemon=True).start()
    canli = None                       # canlı önizleme için VIDEO modunda bulucu
    olcek = ekran_olcegi()
    cv2.namedWindow(PENCERE, cv2.WINDOW_AUTOSIZE)
    tiklama = {"xy": None}
    cv2.setMouseCallback(PENCERE, lambda o, x, y, f, p: tiklama.update(xy=(x / olcek, y / olcek))
                         if o == cv2.EVENT_LBUTTONDOWN else None)
    son_zaman = 0
    sonuc_kutusu = {}

    while True:
        ham, onizleme = None, None
        if kamera["nesne"] is not None and uyg.ekran == "kamera":
            ok, ham = kamera["nesne"].read()
            if ok:
                ham = cv2.flip(ham, 1)
                kucuk = cv2.resize(ham, (480, int(ham.shape[0] * 480 / ham.shape[1])))
                try:
                    if canli is None:
                        canli = Bulucu("video")
                    son_zaman = max(son_zaman + 1, int(time.monotonic() * 1000))
                    kisiler = canli.yuzler(kucuk, son_zaman) if uyg.mod == "renk" else canli.kisiler(kucuk, son_zaman)
                    oran = ham.shape[1] / 480
                    uyg.kisiler = [{"ad": k["ad"], "kutu": tuple(v * oran for v in k["kutu"])} for k in kisiler]
                except Exception as hata:
                    uyg.kisiler = []
                    print("Canlı tespit hatası:", hata)
                if uyg.secim != "hepsi" and uyg.secim >= max(len(uyg.kisiler), 1):
                    uyg.secim = 0
                sayac = None
                if uyg.cekim:
                    kalan = uyg.cekim[1] - time.time()
                    if kalan > 0:
                        sayac = int(kalan) + 1
                    else:
                        uyg.toplanan.append(ham.copy())
                        if len(uyg.toplanan) >= 5:
                            uyg.fotolar[uyg.cekim[0]] = en_net(uyg.toplanan)
                            uyg.bildir("Fotoğraf çekildi (en net kare seçildi)")
                            uyg.cekim, uyg.toplanan = None, []
                onizleme = onizleme_hazirla(ham, uyg.kisiler, uyg.secim, sayac)

        if uyg.is_parcacigi is not None and not uyg.is_parcacigi.is_alive():
            if "sonuc" in sonuc_kutusu:
                uyg.sonuclar, uyg.aktif = sonuc_kutusu.pop("sonuc"), 0
                uyg.ekran = "sonuc"
            else:
                uyg.bildir("Analiz hatası: " + str(sonuc_kutusu.pop("hata", ""))[:50], 6)
            uyg.is_parcacigi = None

        ekran = uyg.ciz(onizleme)
        if olcek < 1:
            ekran = cv2.resize(ekran, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
        cv2.imshow(PENCERE, ekran)
        tus = cv2.waitKey(15) & 0xFF
        if tus in (ord("q"), 27) or cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            break
        if tiklama["xy"] is None:
            continue
        eylem = uyg.tikla(*tiklama["xy"])
        tiklama["xy"] = None
        if not eylem:
            continue
        tur = eylem[0]
        if tur == "git":
            uyg.ekran = eylem[1]
        elif tur == "mod":
            uyg.mod, uyg.fotolar, uyg.ekran = eylem[1], {}, "kamera"
        elif tur == "kisi":
            uyg.secim = eylem[1]
        elif tur == "cek" and kamera["nesne"] is not None and uyg.cekim is None:
            uyg.cekim, uyg.toplanan = (eylem[1], time.time() + 3), []
        elif tur == "dosya":
            foto = dosyadan_sec()
            if foto is not None:
                uyg.fotolar[eylem[1]] = foto
        elif tur == "analiz" and all(a in uyg.fotolar for a in uyg.gerekli_alanlar()) and uyg.is_parcacigi is None:
            fotolar = {a: uyg.fotolar[a] for a in uyg.gerekli_alanlar()}

            def calis(fotolar=fotolar, mod=uyg.mod, secim=uyg.secim):
                try:
                    sonuc_kutusu["sonuc"] = analiz_et(fotolar, mod, secim, uyg.ilerleme)
                except Exception as hata:
                    import traceback
                    traceback.print_exc()
                    sonuc_kutusu["hata"] = hata

            uyg.is_parcacigi = threading.Thread(target=calis, daemon=True)
            uyg.is_parcacigi.start()
        elif tur == "aktif":
            uyg.aktif = eylem[1]
        elif tur == "isaret":
            s = uyg.sonuclar[uyg.aktif]["secili"]
            s.symmetric_difference_update({eylem[1]})
        elif tur == "kaydet":
            adet = kombinleri_kaydet(uyg)
            uyg.bildir(f"{adet} kombin kaydedildi (canli_kayitlar/kombinlerim.json)" if adet else "Önce kombin işaretle")
        elif tur == "rapor":
            yol = rapor_olustur(uyg)
            uyg.bildir(f"Rapor hazır: {yol.name}" if yol else "Rapor için sonuç yok")

    if kamera["nesne"] is not None:
        kamera["nesne"].release()
    cv2.destroyAllWindows()


# =====================================================================
# Test modu: kamera olmadan örnek fotoğraflarla tüm akışı çalıştırır
# =====================================================================
def test_modu():
    cikti = KLASOR / "laboratuvar_testi"
    cikti.mkdir(exist_ok=True)
    rapor = []

    def oku(ad):
        return cv2.imdecode(np.fromfile(str(KLASOR / "ornek_fotolar" / ad), np.uint8), cv2.IMREAD_COLOR)

    uyg = Uygulama()
    uyg.kamera_durumu = "Kamera bağlantısı hazır"
    for ekran in ("giris", "secim"):
        uyg.ekran = ekran
        cv2.imwrite(str(cikti / f"{ekran}.png"), uyg.ciz())

    # 1) Tek kişi, tam analiz
    uyg.ekran, uyg.mod = "kamera", "tam"
    uyg.fotolar = {"vucut": oku("vucut_3.jpg"), "yuz": oku("yuz_2.jpg")}
    bulucu = Bulucu("image")
    uyg.kisiler = bulucu.kisiler(uyg.fotolar["vucut"])
    cv2.imwrite(str(cikti / "kamera_tek.png"), uyg.ciz(onizleme_hazirla(uyg.fotolar["vucut"], uyg.kisiler, 0)))
    t = time.time()
    uyg.sonuclar = analiz_et(uyg.fotolar, "tam", 0, uyg.ilerleme)
    rapor.append(f"Tek kişi tam analiz: {time.time() - t:.1f} sn")
    for k in uyg.sonuclar:
        rapor.append(f"  {k['ad']}: vücut={k['vucut']['tip'] if k['vucut'] else k['hata']} "
                     f"renk={k['renk']['mevsim'] if k['renk'] else '-'} kombin={len(k['kombinler'])}")
    uyg.sonuclar[0]["secili"] = {0, 2}
    uyg.ekran = "sonuc"
    cv2.imwrite(str(cikti / "sonuc_tek.png"), uyg.ciz())
    rapor.append(f"  Kaydedilen kombin: {kombinleri_kaydet(uyg)}")
    yol = rapor_olustur(uyg, ac=False)
    rapor.append(f"  PDF: {yol.name if yol else 'YOK'}")

    # 2) İki kişi: iki farklı fotoğrafı yan yana koyup "iki kişilik" fotoğraf yap
    a, b = oku("vucut_3.jpg"), oku("vucut_4.jpg")
    hh = 900
    a = cv2.resize(a, (int(a.shape[1] * hh / a.shape[0]), hh))
    b = cv2.resize(b, (int(b.shape[1] * hh * 0.8 / b.shape[0]), int(hh * 0.8)))
    b = cv2.copyMakeBorder(b, hh - b.shape[0], 0, 0, 0, cv2.BORDER_REPLICATE)
    iki = np.hstack([a, b])
    ya, yb = oku("yuz_2.jpg"), oku("yuz_4.jpg")
    yb = cv2.resize(yb, (int(yb.shape[1] * ya.shape[0] * 0.8 / yb.shape[0]), int(ya.shape[0] * 0.8)))
    yb = cv2.copyMakeBorder(yb, ya.shape[0] - yb.shape[0], 0, 0, 0, cv2.BORDER_REPLICATE)
    iki_yuz = np.hstack([ya, yb])
    uyg.ekran, uyg.fotolar = "kamera", {"vucut": iki, "yuz": iki_yuz}
    uyg.kisiler = bulucu.kisiler(iki)
    rapor.append(f"İki kişilik fotoğrafta bulunan: {[k['ad'] for k in uyg.kisiler]}")
    rapor.append(f"İki kişilik yüz fotoğrafında bulunan: {[k['ad'] for k in bulucu.yuzler(iki_yuz)]}")
    uyg.secim = "hepsi"
    cv2.imwrite(str(cikti / "kamera_iki.png"), uyg.ciz(onizleme_hazirla(iki, uyg.kisiler, "hepsi")))
    uyg.sonuclar = analiz_et(uyg.fotolar, "tam", "hepsi", uyg.ilerleme)
    for k in uyg.sonuclar:
        rapor.append(f"  {k['ad']}: vücut={k['vucut']['tip'] if k['vucut'] else k['hata']} "
                     f"renk={k['renk']['mevsim'] if k['renk'] else k['hata']} kombin={len(k['kombinler'])}")
    uyg.ekran, uyg.aktif = "sonuc", 1 if len(uyg.sonuclar) > 1 else 0
    cv2.imwrite(str(cikti / "sonuc_iki.png"), uyg.ciz())

    # 3) Yalnızca renk ve yalnızca vücut modları
    for mod, fotolar in (("renk", {"yuz": oku("yuz_5.jpg")}), ("vucut", {"vucut": oku("vucut_1.jpg")})):
        uyg.mod, uyg.fotolar = mod, fotolar
        uyg.sonuclar, uyg.aktif = analiz_et(fotolar, mod, 0, uyg.ilerleme), 0
        uyg.ekran = "sonuc"
        cv2.imwrite(str(cikti / f"sonuc_{mod}.png"), uyg.ciz())
        k = uyg.sonuclar[0]
        rapor.append(f"Mod {mod}: vücut={k['vucut']['tip'] if k['vucut'] else '-'} "
                     f"renk={k['renk']['mevsim'] if k['renk'] else '-'} kombin={len(k['kombinler'])} hata={k['hata']}")
    (cikti / "sonuc.txt").write_text("\n".join(rapor), encoding="utf-8")
    print("\n".join(rapor))


if __name__ == "__main__":
    if "--test" in sys.argv:
        test_modu()
    else:
        main()
