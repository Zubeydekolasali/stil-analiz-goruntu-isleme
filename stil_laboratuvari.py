# stil_laboratuvari.py - Stil Analiz: Görüntü İşleme ve Stil Laboratuvarı (masaüstü uygulaması)
"""
Telefon uygulaması görünümünde 4 ekranlı masaüstü uygulaması (alttaki gezinme çubuğuyla):
  Ana Sayfa : tanıtım, nasıl çalışır, kamera bağlantı durumu
  Analiz    : Tam / Vücut / Renk analizi seçimi
  Kamera    : canlı önizleme, deklanşör tuşu (ya da Boşluk tuşu), birden fazla kişi varsa
              kimin analiz edileceğini seçme, çekilen fotoğrafların hemen altta gösterilmesi
  Öneriler  : çekilen fotoğraf + ölçüm çizimleri, vücut tipi ve renk mevsimi sonuçları,
              gerçek fotoğraflı kombin önerileri, kaydetme ve PDF rapor

Çalıştırma: masaüstündeki "Stil Analiz Laboratuvari" dosyasına çift tıkla
           ya da Anaconda Prompt: conda activate stilanaliz  ->  python stil_laboratuvari.py
Test (kamerasız, ekran görüntüsü üretir): python stil_laboratuvari.py --test

Görüntü işleme adımları body.py, renk.py, analiz_hatti.py ve preprocess.py'den gelir;
bu dosya yalnızca arayüzü, kamera akışını ve çoklu kişi seçimini yönetir.
"""
import base64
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
import kesfet
from oneri_motoru import (VERI, VERI_ERKEK, boy_bilgisi, gerekceli_kurallar, gorunen_ad, kombin_fotosu, kombin_uret,
                          makyaj_taki)

KLASOR = Path(__file__).parent
KAYIT = KLASOR / "canli_kayitlar"
W, H = 540, 800                     # uygulama ekranı (telefon oranı)
UST, NAV = 56, 66                   # üst çubuk ve alt gezinme çubuğu yükseklikleri
ONIZLEME = (540, 304)               # kamera önizleme alanı (16:9)
PENCERE = "STIL ANALIZ - Goruntu Isleme ve Stil Laboratuvari"

# ---------------- Renkler (RGB) - Android uygulamasıyla aynı marka paleti ----------------
BEJ = (239, 232, 223)               # sayfa zemini
KREM = (250, 247, 242)              # kart zemini
KAHVE = (86, 43, 26)                # ana renk
KARAMEL = (203, 138, 88)            # vurgu
KARAMEL_ACIK = (241, 220, 201)      # vurgulu kart zemini
VIZON = (178, 159, 145)             # çizgi, pasif
CIZGI = (226, 215, 204)
METIN = (46, 26, 18)
YUMUSAK = (110, 90, 78)
YESIL = (52, 112, 72)
YESIL_ACIK = (226, 238, 228)
HATA = (160, 60, 40)
KOYU = (34, 24, 20)                 # kamera kontrol şeridi
BEYAZ = (255, 252, 248)

MODLAR = {
    "tam": ("Tam Analiz", "Vücut tipi, renk mevsimi ve kombin önerileri birlikte.", "2 fotoğraf: tam boy + yüz"),
    "vucut": ("Vücut Analizi", "Omuz, bel ve kalça oranlarından vücut tipi.", "1 fotoğraf: tam boy"),
    "renk": ("Renk Analizi", "Cilt alt tonu, renk mevsimi ve sana yakışan palet.", "1 fotoğraf: yüz"),
}
ALANLAR = {"vucut": ("Tam boy", "2–3 m uzaklaş, tam boy görün"),
           "yuz": ("Yüz", "Kameraya yaklaş, yüzün aydınlık olsun")}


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
    "logo": _font(SERIF, 40), "h1": _font(KALIN, 21), "h2": _font(KALIN, 16), "baslik": _font(KALIN, 14),
    "govde": _font(DUZ, 14), "kucuk": _font(DUZ, 12), "mini": _font(DUZ, 11), "etiket": _font(KALIN, 11),
    "buton": _font(KALIN, 15), "nav": _font(DUZ, 11), "navk": _font(KALIN, 11), "sayi": _font(SERIF, 88),
    "ust": _font(KALIN, 17), "marka": _font(SERIF, 46), "marka_alt": _font(DUZ, 17),
}


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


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


def ok_isareti(c, x, y, boy=7, renk=VIZON, yon="sag", kalinlik=2):
    if yon == "sag":
        c.line((x, y - boy, x + boy, y, x, y + boy), fill=renk, width=kalinlik, joint="curve")
    else:
        c.line((x + boy, y - boy, x, y, x + boy, y + boy), fill=renk, width=kalinlik, joint="curve")


def foto_yerlestir(pil, foto, kutu, kapla=True, yaricap=12, ust_pay=0.15):
    """Fotoğrafı (BGR dizi) kutuya yerleştirir: kapla=True kutuyu doldurur (kırparak),
    False ise tamamı görünür. Köşeler yuvarlatılır."""
    x1, y1, x2, y2 = (int(round(v)) for v in kutu)
    bw, bh = x2 - x1, y2 - y1
    fh, fw = foto.shape[:2]
    s = max(bw / fw, bh / fh) if kapla else min(bw / fw, bh / fh)
    yeni = (max(1, round(fw * s)), max(1, round(fh * s)))
    k = cv2.resize(foto, yeni, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    if kapla:
        sol = (k.shape[1] - bw) // 2
        ust = int((k.shape[0] - bh) * ust_pay)
        k = k[ust:ust + bh, sol:sol + bw]
        ox, oy = x1, y1
    else:
        ox, oy = x1 + (bw - k.shape[1]) // 2, y1 + (bh - k.shape[0]) // 2
    im = Image.fromarray(cv2.cvtColor(k, cv2.COLOR_BGR2RGB))
    maske = Image.new("L", im.size, 0)
    ImageDraw.Draw(maske).rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius=yaricap, fill=255)
    pil.paste(im, (ox, oy), maske)


_FOTO_ONBELLEK = {}


def kombin_foto_oku(k):
    """Kombinin gerçek fotoğrafı (kombin_fotolar klasöründen, bir kez okunur)."""
    if not k.get("foto"):
        return None
    yol = KLASOR / k["foto"].replace("kombin-foto", "kombin_fotolar")
    if yol not in _FOTO_ONBELLEK:
        _FOTO_ONBELLEK[yol] = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR) if yol.exists() else None
    return _FOTO_ONBELLEK[yol]


def b64_goruntu(metin):
    if not metin:
        return None
    try:
        return cv2.imdecode(np.frombuffer(base64.b64decode(metin.split(",")[-1]), np.uint8), cv2.IMREAD_COLOR)
    except (ValueError, TypeError):
        return None


# =====================================================================
# Çizimler: manken, renk çarkı ve simgeler
# =====================================================================
def manken_ciz(c, cx, ust, boy, renk=KAHVE, kalinlik=3, olcu=True):
    """Terzi mankeni: omuz, göğüs, bel ve kalça genişlikleri kontrol noktalarından yumuşak
    bir eğriyle (np.interp + kayan ortalama) hesaplanır; ölçü çizgileri omuz/bel/kalçayı gösterir."""
    t_k = [0.00, 0.04, 0.10, 0.28, 0.55, 0.80, 0.92, 1.00]
    g_k = [0.050, 0.150, 0.200, 0.180, 0.115, 0.190, 0.180, 0.140]
    ts = np.linspace(0, 1, 60)
    gs = np.interp(ts, t_k, g_k)
    gs = np.convolve(np.pad(gs, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    govde_ust, govde_boy = ust + boy * 0.13, boy * 0.58
    sol = [(cx - g * boy, govde_ust + t * govde_boy) for t, g in zip(ts, gs)]
    sag = [(cx + g * boy, govde_ust + t * govde_boy) for t, g in zip(ts, gs)]
    c.line(sol, fill=renk, width=kalinlik, joint="curve")
    c.line(sag, fill=renk, width=kalinlik, joint="curve")
    alt_y = sol[-1][1]
    e = boy * 0.04
    c.arc((sol[-1][0], alt_y - e, sag[-1][0], alt_y + e), 0, 180, fill=renk, width=kalinlik)
    c.line((sol[0][0], sol[0][1], sag[0][0], sag[0][1]), fill=renk, width=kalinlik)
    c.rectangle((cx - boy * 0.035, ust + boy * 0.07, cx + boy * 0.035, govde_ust), outline=renk, width=kalinlik)
    c.ellipse((cx - boy * 0.055, ust, cx + boy * 0.055, ust + boy * 0.075), outline=renk, width=kalinlik)
    c.line((cx, alt_y + e, cx, ust + boy * 0.95), fill=renk, width=kalinlik)
    c.line((cx - boy * 0.14, ust + boy * 0.96, cx + boy * 0.14, ust + boy * 0.96), fill=renk, width=kalinlik + 1)
    if olcu:
        for t in (0.10, 0.55, 0.85):
            i = int(t * (len(ts) - 1))
            y, g = govde_ust + ts[i] * govde_boy, gs[i] * boy
            for dx in range(int(-g) + 4, int(g) - 4, 9):
                c.line((cx + dx, y, cx + dx + 4, y), fill=KARAMEL, width=2)


def renk_carki(c, cx, cy, r, renkler, orta=BEJ):
    n = len(renkler)
    for i, hx in enumerate(renkler):
        c.pieslice((cx - r, cy - r, cx + r, cy + r), i * 360 / n - 90, (i + 1) * 360 / n - 90, fill=hex_rgb(hx))
    c.ellipse((cx - r * 0.42, cy - r * 0.42, cx + r * 0.42, cy + r * 0.42), fill=orta)


def simge_palet(c, cx, cy, r, renk=KAHVE, delik=KARAMEL_ACIK):
    c.ellipse((cx - r, cy - r * 0.8, cx + r, cy + r * 0.8), outline=renk, width=2)
    c.ellipse((cx + r * 0.2, cy + r * 0.15, cx + r * 0.55, cy + r * 0.5), fill=delik, outline=renk, width=2)
    for i, hx in enumerate(["#B85C4A", "#D9A441", "#5F8A6B", "#4F6D9A"]):
        a = np.radians(195 + i * 42)
        px, py = cx + np.cos(a) * r * 0.55, cy + np.sin(a) * r * 0.45
        c.ellipse((px - r * 0.17, py - r * 0.17, px + r * 0.17, py + r * 0.17), fill=hex_rgb(hx))


def simge_kamera(c, cx, cy, r, renk=KAHVE, kalinlik=2):
    c.rounded_rectangle((cx - r, cy - r * 0.62, cx + r, cy + r * 0.72), radius=r * 0.25, outline=renk, width=kalinlik)
    c.rectangle((cx - r * 0.35, cy - r * 0.85, cx + r * 0.25, cy - r * 0.62), fill=renk)
    c.ellipse((cx - r * 0.42, cy - r * 0.37, cx + r * 0.42, cy + r * 0.47), outline=renk, width=kalinlik)


def simge_ev(c, cx, cy, r, renk, kalinlik=2):
    c.line((cx - r, cy - r * 0.05, cx, cy - r, cx + r, cy - r * 0.05), fill=renk, width=kalinlik, joint="curve")
    c.line((cx - r * 0.72, cy - r * 0.3, cx - r * 0.72, cy + r * 0.85, cx + r * 0.72, cy + r * 0.85,
            cx + r * 0.72, cy - r * 0.3), fill=renk, width=kalinlik, joint="curve")
    c.rectangle((cx - r * 0.2, cy + r * 0.3, cx + r * 0.2, cy + r * 0.85), outline=renk, width=kalinlik)


def simge_analiz(c, cx, cy, r, renk, kalinlik=2):
    for i, oran in enumerate((0.55, 1.0, 0.75)):
        x = cx - r * 0.7 + i * r * 0.7
        c.rounded_rectangle((x - r * 0.2, cy + r * 0.85 - r * 1.7 * oran, x + r * 0.2, cy + r * 0.85), radius=2,
                            outline=renk, width=kalinlik)


def simge_aski(c, cx, cy, r, renk, kalinlik=2):
    """Elbise askısı simgesi (Öneriler)."""
    c.arc((cx - r * 0.25, cy - r, cx + r * 0.25, cy - r * 0.45), 180, 90, fill=renk, width=kalinlik)
    c.line((cx, cy - r * 0.45, cx, cy - r * 0.25), fill=renk, width=kalinlik)
    c.line((cx, cy - r * 0.25, cx + r, cy + r * 0.55, cx - r, cy + r * 0.55, cx, cy - r * 0.25),
           fill=renk, width=kalinlik, joint="curve")


def simge_kesfet(c, cx, cy, r, renk, kalinlik=2):
    """Pusula simgesi (Keşfet)."""
    c.ellipse((cx - r, cy - r, cx + r, cy + r), outline=renk, width=kalinlik)
    c.polygon([(cx + r * 0.5, cy - r * 0.5), (cx + r * 0.12, cy + r * 0.12), (cx - r * 0.5, cy + r * 0.5),
               (cx - r * 0.12, cy - r * 0.12)], fill=renk)


def simge_kaydet(c, cx, cy, r, renk, kalinlik=2):
    """Yer imi simgesi (Sonucu kaydet)."""
    c.line((cx - r * 0.6, cy + r, cx - r * 0.6, cy - r, cx + r * 0.6, cy - r, cx + r * 0.6, cy + r,
            cx, cy + r * 0.45, cx - r * 0.6, cy + r), fill=renk, width=kalinlik, joint="curve")


def simge_belge(c, cx, cy, r, renk, kalinlik=2):
    """Belge simgesi (PDF rapor)."""
    c.line((cx - r * 0.7, cy - r, cx + r * 0.25, cy - r, cx + r * 0.7, cy - r * 0.55, cx + r * 0.7, cy + r,
            cx - r * 0.7, cy + r, cx - r * 0.7, cy - r), fill=renk, width=kalinlik, joint="curve")
    for k in (-0.2, 0.2, 0.55):
        c.line((cx - r * 0.4, cy + r * k, cx + r * 0.4, cy + r * k), fill=renk, width=kalinlik)


def simge_galeri(c, cx, cy, r, renk, kalinlik=2):
    c.rounded_rectangle((cx - r, cy - r * 0.8, cx + r, cy + r * 0.8), radius=4, outline=renk, width=kalinlik)
    c.line((cx - r * 0.8, cy + r * 0.6, cx - r * 0.25, cy - r * 0.05, cx + r * 0.15, cy + r * 0.35,
            cx + r * 0.45, cy + r * 0.1, cx + r * 0.8, cy + r * 0.6), fill=renk, width=kalinlik, joint="curve")
    c.ellipse((cx + r * 0.25, cy - r * 0.55, cx + r * 0.55, cy - r * 0.25), fill=renk)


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


def notr_kombinler(tip, cinsiyet=None):
    """Renk analizi yokken kombin kesimlerini nötr renklerle gösterir."""
    import re
    sonuc = []
    kaynak = VERI_ERKEK if cinsiyet == "erkek" else VERI
    for sira, sablon in enumerate(kaynak["vucut_tipleri"][tip]["kombinler"]):
        parcalar = []
        for parca in ("ust", "alt", "ayakkabi"):
            metin = sablon[parca]
            rol = re.search(r"\{(\w+)\}", metin).group(1)
            ad, hx = NOTR_PALET[rol]
            parcalar.append({"tur": parca, "metin": metin.replace("{" + rol + "}", ad.lower()), "renk_adi": ad,
                             "hex": hx, "sekil": sablon["sekil"].get(parca, "ayakkabi")})
        sonuc.append({"baslik": sablon["baslik"], "parcalar": parcalar, "foto": kombin_fotosu(tip, sira, cinsiyet)})
    return sonuc


def onerileri_hazirla(kisi, cinsiyet=None, boy=None):
    """Kişinin vücut ve renk sonucundan kombinleri, gerekçeleri ve boy önerilerini hazırlar.
    Cinsiyet ya da boy sonradan değişirse yalnızca bu fonksiyon tekrar çalışır (fotoğraf yeniden analiz edilmez)."""
    kisi["cinsiyet"], kisi["boy"] = cinsiyet, boy
    v, r = kisi["vucut"], kisi["renk"]
    tip = v["tip"] if v else None
    mevsim = r["mevsim"] if r else None
    if tip and mevsim:
        kisi["kombinler"] = kombin_uret(tip, mevsim, (), cinsiyet)
    elif tip:
        kisi["kombinler"] = notr_kombinler(tip, cinsiyet)
    else:
        kisi["kombinler"] = []
    kontrast = r["kontrast"] if r else None
    for k in kisi["kombinler"]:
        k["renk_uyumu"] = renk_uyumu(k, kontrast) if kontrast else None
    kisi["gerekceler"] = gerekceli_kurallar(
        tip, mevsim, v["omuz_kalca"] if v else None, v["bel_kalca"] if v else None,
        r["cilt"]["alt_ton"] if r else None, None, cinsiyet)
    for ad, x in (("Vücut", v), ("Renk", r)):       # hangi ölçümün güveni düşükse onu söyle
        if x and x["guven"] < 0.55:
            kisi["gerekceler"].insert(0, f"Not: {ad} ölçümünün güveni düşük (%{x['guven'] * 100:.0f}); "
                                         "daha iyi ışıkta tekrar çekerek doğrula.")
    kisi["boy_bilgisi"] = boy_bilgisi(boy, cinsiyet) if boy else None
    kisi["makyaj_taki"] = makyaj_taki(mevsim, kontrast, tip, cinsiyet, boy) if mevsim else None
    return kisi


def analiz_et(fotolar, mod, secim, ilerleme, cinsiyet=None, boy=None):
    """fotolar: {'vucut': bgr, 'yuz': bgr}; secim: 0, 1, ... ya da 'hepsi'.
    Her seçilen kişi için vücut ve/veya renk analizi yapar.
    cinsiyet / boy: profilde seçilenler (sonuç ekranında kişi başına değiştirilebilir)."""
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
                    kisi["renk_cizim"] = b64_goruntu(r.get("islenmis_goruntu"))
                    if kisi["foto"] is None:
                        kisi["foto"] = kirpik
                else:
                    kisi["hata"].append(r.get("hata", "Renk analizi yapılamadı."))
            else:
                kisi["hata"].append("Bu kişinin yüzü yüz fotoğrafında bulunamadı.")

        ilerleme["adim"] = f"{kisi['ad']}: kombinler hazırlanıyor"
        onerileri_hazirla(kisi, cinsiyet, boy)
        sonuclar.append(kisi)
    ilerleme["adim"] = "Tamamlandı"
    return sonuclar


# =====================================================================
# Uygulama durumu ve ekran çizimi (telefon uygulaması görünümü)
# =====================================================================
class Uygulama:
    def __init__(self):
        self.ekran = "giris"
        self.mod = "tam"
        self.kamera_durumu = "Kamera kontrol ediliyor"
        self.kamera_var = False
        self.kisiler = []           # canlı önizlemedeki kişiler
        self.secim = 0              # 0, 1, ... ya da "hepsi"
        self.fotolar = {}           # {'vucut': bgr, 'yuz': bgr}
        self.aktif_alan = "vucut"   # deklanşöre basınca hangi fotoğraf çekilecek
        self.cekim = None           # (alan, bitiş zamanı)
        self.toplanan = []
        self.ilerleme = {"adim": ""}
        self.is_parcacigi = None
        self.sonuclar = []
        self.aktif = 0
        self.kaydir = 0             # öneriler ekranında kaydırma miktarı (piksel)
        self.icerik_boyu = 0
        self._onbellek = None
        self.bildirim, self.bildirim_bitis = "", 0.0
        self.butonlar = []
        self.son_tik = (0, 0)
        # Profil (isteğe bağlı): daha doğru kombin ve boy önerileri için
        self.cinsiyet = None        # "kadin", "erkek" ya da None
        self.boy = None             # cm
        # Keşfet
        self.kesfet_veri = None
        self.kesfet_filtre = None   # None = profildeki cinsiyet
        self.kesfet_sekme = "trendler"   # "trendler" ya da "rehber"
        self.acik_trend = set()     # ayrıntısı açık trend kartları
        self.acik_uyarla = set()    # "mevsimime uyarla" açık kartlar
        self.acik_modul = set()
        self.haber = {"durum": "bekliyor", "liste": [], "hata": None}
        self.trend_cizimleri = {}

    def gerekli_alanlar(self):
        return {"vucut": ["vucut"], "renk": ["yuz"], "tam": ["vucut", "yuz"]}[self.mod]

    def calisiyor(self):
        return self.is_parcacigi is not None and self.is_parcacigi.is_alive()

    # ---------- ortak parçalar ----------
    def buton(self, c, kutu, yazi, eylem, tur="birincil", font=None):
        font = font or F["buton"]
        x1, y1, x2, y2 = kutu
        yaricap = (y2 - y1) / 2
        renkler = {"birincil": (KAHVE, None, BEYAZ), "ikincil": (KREM, KAHVE, KAHVE),
                   "pasif": (CIZGI, None, VIZON), "acik": (KARAMEL_ACIK, None, KAHVE)}
        dolgu, kenar, yazi_renk = renkler[tur]
        c.rounded_rectangle(kutu, radius=yaricap, fill=dolgu, outline=kenar, width=1 if kenar else 0)
        tw = c.textlength(yazi, font=font)
        c.text(((x1 + x2 - tw) / 2, (y1 + y2) / 2 - font.size * 0.66), yazi, font=font, fill=yazi_renk)
        if eylem and tur != "pasif":
            self.butonlar.append((kutu, eylem))

    def ust_cubuk(self, c, baslik, geri=None, sag=None, simgeler=None):
        c.rectangle((0, 0, W, UST), fill=BEJ)
        x = 20
        if geri:
            c.ellipse((10, 10, 46, 46), fill=KREM)
            ok_isareti(c, 23, 28, 7, KAHVE, "sol", 3)
            self.butonlar.append(((4, 4, 52, 52), ("git", geri)))
            x = 58
        c.text((x, 16), baslik, font=F["ust"], fill=METIN)
        if simgeler:                       # sağ üstte simge düğmeleri (ör. kaydet, PDF)
            for i, (cizici, eylem) in enumerate(reversed(simgeler)):
                cx = W - 34 - i * 48
                c.ellipse((cx - 18, 10, cx + 18, 46), fill=KREM)
                cizici(c, cx, 28, 9, KAHVE, 2)
                self.butonlar.append(((cx - 22, 6, cx + 22, 50), eylem))
        elif sag:
            sw = c.textlength(sag, font=F["etiket"]) + 22
            c.rounded_rectangle((W - 16 - sw, 16, W - 16, 40), radius=12, fill=KARAMEL_ACIK)
            c.text((W - 16 - sw + 11, 20), sag, font=F["etiket"], fill=KAHVE)

    def alt_gezinme(self, c):
        y0 = H - NAV
        c.rectangle((0, y0, W, H), fill=KREM)
        c.line((0, y0, W, y0), fill=CIZGI)
        ogeler = [("giris", "Ana Sayfa", simge_ev), ("secim", "Analiz", simge_analiz),
                  ("kamera", "Kamera", simge_kamera), ("sonuc", "Öneriler", simge_aski),
                  ("kesfet", "Keşfet", simge_kesfet)]
        aktif_ekran = self.ekran
        for i, (anahtar, ad, simge) in enumerate(ogeler):
            cx = W / 10 + i * W / 5
            aktif = anahtar == aktif_ekran
            pasif = anahtar == "sonuc" and not self.sonuclar
            renk = KAHVE if aktif else (CIZGI if pasif else YUMUSAK)
            if aktif:
                c.rounded_rectangle((cx - 28, y0 + 8, cx + 28, y0 + 36), radius=14, fill=KARAMEL_ACIK)
            simge(c, cx, y0 + 22, 9, renk, 2)
            font = F["navk"] if aktif else F["nav"]
            c.text((cx - c.textlength(ad, font=font) / 2, y0 + 41), ad, font=font, fill=renk)
            self.butonlar.append(((cx - W / 10, y0, cx + W / 10, H), ("git", anahtar)))

    # ---------- Ana Sayfa ----------
    def ciz_giris(self, c, pil):
        c.rounded_rectangle((16, 16, W - 16, 340), radius=28, fill=KARAMEL_ACIK)
        manken_ciz(c, 196, 44, 290, renk=KAHVE)
        palet = ["#E8B4B8", "#B5A1D6", "#7FA7C9", "#5F8A6B", "#D9A441", "#C9773C", "#8C3B2E", "#4A3A5E",
                 "#2F4858", "#9B6B43", "#D6CFC4", "#6B2420"]
        renk_carki(c, 372, 214, 66, palet, orta=KARAMEL_ACIK)
        c.text((24, 362), "Stil Analiz", font=F["logo"], fill=KAHVE)
        alt = "Fotoğrafını çek; vücut tipini, renk mevsimini ve sana yakışan kombinleri gör."
        for i, s in enumerate(sar(c, alt, F["govde"], W - 48)):
            c.text((24, 416 + i * 21), s, font=F["govde"], fill=YUMUSAK)
        adimlar = [("1", "Analiz türünü seç"), ("2", "Fotoğrafını çek"), ("3", "Önerilerini gör")]
        kw = (W - 48 - 20) / 3
        for i, (no, metin) in enumerate(adimlar):
            x = 24 + i * (kw + 10)
            c.rounded_rectangle((x, 476, x + kw, 566), radius=16, fill=KREM)
            c.ellipse((x + 12, 488, x + 40, 516), fill=KAHVE)
            c.text((x + 26 - c.textlength(no, font=F["baslik"]) / 2, 491), no, font=F["baslik"], fill=BEYAZ)
            for j, s in enumerate(sar(c, metin, F["baslik"], kw - 24)):
                c.text((x + 12, 524 + j * 18), s, font=F["baslik"], fill=METIN)
        self.buton(c, (24, 590, W - 24, 642), "Analize Başla", ("git", "secim"))
        durum_renk = YESIL if self.kamera_var else KARAMEL
        tw = c.textlength(self.kamera_durumu, font=F["kucuk"])
        x = (W - tw) / 2
        c.ellipse((x - 14, 666, x - 6, 674), fill=durum_renk)
        c.text((x, 660), self.kamera_durumu, font=F["kucuk"], fill=YUMUSAK)

    # ---------- Analiz seçimi ----------
    def ciz_secim(self, c, pil):
        self.ust_cubuk(c, "Analiz Türü", geri="giris")
        c.text((20, 66), "Ne analiz edelim?", font=F["h1"], fill=METIN)
        c.text((20, 94), "Önce profilini seç, sonra bir analiz türüne dokun.", font=F["govde"], fill=YUMUSAK)
        self.profil_karti(c, 124)
        y = 254
        for anahtar in ("tam", "vucut", "renk"):
            baslik, aciklama, foto = MODLAR[anahtar]
            onerilen = anahtar == "tam"
            kutu = (16, y, W - 16, y + 112)
            c.rounded_rectangle(kutu, radius=22, fill=KREM, outline=KAHVE if onerilen else CIZGI,
                                width=2 if onerilen else 1)
            cx, cy = 66, y + 56
            c.ellipse((cx - 34, cy - 34, cx + 34, cy + 34), fill=KARAMEL_ACIK)
            if anahtar == "vucut":
                manken_ciz(c, cx, cy - 26, 54, renk=KAHVE, kalinlik=2, olcu=False)
            elif anahtar == "renk":
                simge_palet(c, cx, cy, 20)
            else:
                simge_kamera(c, cx - 3, cy - 2, 17, KAHVE, 2)
                c.ellipse((cx + 8, cy + 6, cx + 22, cy + 20), fill=hex_rgb("#C9773C"))
            c.text((118, y + 18), baslik, font=F["h2"], fill=METIN)
            if onerilen:
                bx = 124 + c.textlength(baslik, font=F["h2"])
                c.rounded_rectangle((bx, y + 19, bx + 76, y + 39), radius=10, fill=KAHVE)
                c.text((bx + 38 - c.textlength("Önerilen", font=F["etiket"]) / 2, y + 22), "Önerilen",
                       font=F["etiket"], fill=BEYAZ)
            for i, s in enumerate(sar(c, aciklama, F["kucuk"], W - 118 - 56)[:2]):
                c.text((118, y + 44 + i * 17), s, font=F["kucuk"], fill=YUMUSAK)
            simge_kamera(c, 124, y + 90, 6, KARAMEL, 1)
            c.text((136, y + 82), foto, font=F["etiket"], fill=KARAMEL)
            ok_isareti(c, W - 42, y + 56, 7, VIZON, "sag", 2)
            self.butonlar.append((kutu, ("mod", anahtar)))
            y += 124

    BOY_ARALIGI = (140, 210)

    def secim_cipi(self, c, x, y, yazi, secili, eylem, font=None):
        """Seçilebilir yuvarlak etiket (chip). Genişliğini döndürür."""
        font = font or F["etiket"]
        bw = c.textlength(yazi, font=font) + 28
        c.rounded_rectangle((x, y, x + bw, y + 30), radius=15, fill=KAHVE if secili else KREM,
                            outline=KAHVE if secili else CIZGI)
        c.text((x + 14, y + 15 - font.size * 0.62), yazi, font=font, fill=BEYAZ if secili else KAHVE)
        self.butonlar.append(((x, y - 3, x + bw, y + 33), eylem))
        return bw

    def profil_karti(self, c, y):
        """Cinsiyet ve boy seçimi (isteğe bağlı). Erkeklerde vücut tipi eşikleri, adları ve kombinler;
        boyla da kısa / orta / uzun boya göre oran önerileri değişir."""
        c.rounded_rectangle((16, y, W - 16, y + 118), radius=22, fill=KREM)
        c.text((32, y + 12), "PROFİLİN", font=F["etiket"], fill=KARAMEL)
        t = "İsteğe bağlı · öneriler buna göre değişir"
        c.text((W - 32 - c.textlength(t, font=F["mini"]), y + 13), t, font=F["mini"], fill=YUMUSAK)
        c.text((32, y + 42), "Cinsiyet", font=F["baslik"], fill=METIN)
        x = 112
        for deger, ad in (("kadin", "Kadın"), ("erkek", "Erkek"), (None, "Belirtme")):
            x += self.secim_cipi(c, x, y + 36, ad, self.cinsiyet == deger, ("cinsiyet", deger)) + 8
        c.text((32, y + 84), "Boy", font=F["baslik"], fill=METIN)
        x1, x2, ty = 112, W - 176, y + 92
        en_az, en_cok = self.BOY_ARALIGI
        c.rounded_rectangle((x1, ty - 3, x2, ty + 3), radius=3, fill=CIZGI)
        if self.boy:
            kx = x1 + (x2 - x1) * (self.boy - en_az) / (en_cok - en_az)
            c.rounded_rectangle((x1, ty - 3, kx, ty + 3), radius=3, fill=KARAMEL)
            c.ellipse((kx - 10, ty - 10, kx + 10, ty + 10), fill=KAHVE, outline=BEYAZ, width=2)
            deger = f"{self.boy} cm"
        else:
            deger = "Kaydır"
        c.text((x2 + 16, ty - 10), deger, font=F["baslik"], fill=KAHVE if self.boy else VIZON)
        self.butonlar.append(((x1 - 12, ty - 18, x2 + 12, ty + 18), ("boy_kaydir", x1, x2)))
        for i, (ad, delta) in enumerate((("−", -1), ("+", 1))):      # 1 cm hassas ayar
            bx = W - 82 + i * 28
            c.ellipse((bx, ty - 10, bx + 20, ty + 10), outline=CIZGI, fill=BEJ)
            c.text((bx + 10 - c.textlength(ad, font=F["baslik"]) / 2, ty - 10), ad, font=F["baslik"], fill=KAHVE)
            self.butonlar.append(((bx - 2, ty - 14, bx + 22, ty + 14), ("boy_adim", delta)))

    # ---------- Kamera ----------
    def ciz_kamera(self, c, pil, onizleme):
        self.ust_cubuk(c, "Fotoğraf Çek", geri="secim", sag=MODLAR[self.mod][0])
        ox, oy = 0, UST
        pw, ph = ONIZLEME
        if onizleme is not None:
            pil.paste(Image.fromarray(cv2.cvtColor(onizleme, cv2.COLOR_BGR2RGB)), (ox, oy))
        else:
            c.rectangle((ox, oy, ox + pw, oy + ph), fill=(52, 42, 38))
            simge_kamera(c, W / 2, oy + 120, 22, (150, 135, 125), 3)
            m = ("Kamera açılıyor…" if not self.kamera_durumu.startswith("Kamera bulunamadı")
                 else "Kamera bulunamadı — galeriden fotoğraf seçebilirsin")
            c.text(((W - c.textlength(m, font=F["govde"])) / 2, oy + 160), m, font=F["govde"], fill=(235, 225, 215))
        # hangi fotoğraf çekilecek
        alan_ad, ipucu = ALANLAR[self.aktif_alan]
        m = f"{alan_ad} fotoğrafı · {ipucu}"
        mw = c.textlength(m, font=F["etiket"]) + 24
        c.rounded_rectangle((12, oy + 12, 12 + mw, oy + 36), radius=12, fill=(40, 30, 26))
        c.text((24, oy + 16), m, font=F["etiket"], fill=BEYAZ)
        # birden fazla kişi
        n = len(self.kisiler)
        if n >= 2:
            by = oy + ph - 70
            c.rounded_rectangle((40, by, W - 40, by + 60), radius=16, fill=BEYAZ)
            mesaj = f"{n} kişi algılandı — Kimi analiz edelim?"
            c.text(((W - c.textlength(mesaj, font=F["baslik"])) / 2, by + 6), mesaj, font=F["baslik"], fill=METIN)
            secenekler = [(i, k["ad"]) for i, k in enumerate(self.kisiler[:3])] + [("hepsi", "Hepsi" if n > 2 else "Her ikisi")]
            genislik = sum(c.textlength(a, font=F["etiket"]) + 24 for _, a in secenekler) + 8 * (len(secenekler) - 1)
            bx = (W - genislik) / 2
            for anahtar, ad in secenekler:
                bw = c.textlength(ad, font=F["etiket"]) + 24
                secili = self.secim == anahtar
                c.rounded_rectangle((bx, by + 30, bx + bw, by + 54), radius=12, fill=KAHVE if secili else KREM,
                                    outline=KAHVE)
                c.text((bx + 12, by + 34), ad, font=F["etiket"], fill=BEYAZ if secili else KAHVE)
                self.butonlar.append(((bx, by + 26, bx + bw, by + 58), ("kisi", anahtar)))
                bx += bw + 8
        elif onizleme is not None and not self.cekim:
            m = "1 kişi algılandı" if n == 1 else ("Yüzünü kameraya yaklaştır" if self.aktif_alan == "yuz" else "Kadraja gir, tam boy görün")
            mw = c.textlength(m, font=F["etiket"]) + 24
            c.rounded_rectangle(((W - mw) / 2, oy + ph - 36, (W + mw) / 2, oy + ph - 12), radius=12, fill=BEYAZ)
            c.text(((W - mw) / 2 + 12, oy + ph - 32), m, font=F["etiket"], fill=METIN)

        # kamera kontrol şeridi: son fotoğraf · deklanşör · galeri
        sy = oy + ph
        c.rectangle((0, sy, W, sy + 112), fill=KOYU)
        alanlar = self.gerekli_alanlar()
        tx = W / 2 - (len(alanlar) - 1) * 50
        for a in alanlar:
            ad = ALANLAR[a][0].upper()
            font = F["etiket"]
            aktif = a == self.aktif_alan
            c.text((tx - c.textlength(ad, font=font) / 2, sy + 8), ad, font=font,
                   fill=KARAMEL if aktif else (190, 178, 168))
            if aktif:
                c.ellipse((tx - 2, sy + 24, tx + 2, sy + 28), fill=KARAMEL)
            self.butonlar.append(((tx - 45, sy, tx + 45, sy + 30), ("alan", a)))
            tx += 100
        dx, dy = W / 2, sy + 68
        cekilebilir = self.kamera_var and onizleme is not None and not self.cekim and not self.calisiyor()
        c.ellipse((dx - 33, dy - 33, dx + 33, dy + 33), outline=BEYAZ, width=4)
        c.ellipse((dx - 25, dy - 25, dx + 25, dy + 25),
                  fill=KARAMEL if self.cekim else (BEYAZ if cekilebilir else (110, 100, 95)))
        if cekilebilir:
            self.butonlar.append(((dx - 40, dy - 40, dx + 40, dy + 40), ("cek",)))
        son = self.fotolar.get(self.aktif_alan)
        if son is None and self.fotolar:
            son = list(self.fotolar.values())[-1]
        if son is not None:
            foto_yerlestir(pil, son, (60, dy - 24, 108, dy + 24), kapla=True, yaricap=10)
            c.rounded_rectangle((60, dy - 24, 108, dy + 24), radius=10, outline=BEYAZ, width=2)
        else:
            c.rounded_rectangle((60, dy - 24, 108, dy + 24), radius=10, outline=(120, 108, 100), width=2)
        gx = W - 84
        c.ellipse((gx - 24, dy - 24, gx + 24, dy + 24), fill=(70, 58, 52))
        simge_galeri(c, gx, dy, 11, BEYAZ, 2)
        self.butonlar.append(((gx - 30, dy - 30, gx + 30, dy + 30), ("dosya",)))

        # çekilen fotoğraflar
        y = sy + 112 + 14
        c.text((20, y), "ÇEKTİĞİN FOTOĞRAFLAR", font=F["etiket"], fill=KARAMEL)
        c.text((W - 20 - c.textlength("Yeniden çekmek için dokun", font=F["mini"]), y + 1),
               "Yeniden çekmek için dokun", font=F["mini"], fill=YUMUSAK)
        y += 22
        n = len(alanlar)
        kw = (W - 32 - 12 * (n - 1)) / n
        for i, a in enumerate(alanlar):
            x = 16 + i * (kw + 12)
            kutu = (x, y, x + kw, y + 158)
            aktif = a == self.aktif_alan
            c.rounded_rectangle(kutu, radius=18, fill=KREM, outline=KAHVE if aktif else CIZGI, width=2 if aktif else 1)
            fk = (x + 8, y + 8, x + kw - 8, y + 112)
            if a in self.fotolar:
                c.rounded_rectangle(fk, radius=12, fill=BEJ)
                foto_yerlestir(pil, self.fotolar[a], fk, kapla=False, yaricap=10)
            else:
                c.rounded_rectangle(fk, radius=12, fill=BEJ, outline=CIZGI)
                simge_kamera(c, (fk[0] + fk[2]) / 2, (fk[1] + fk[3]) / 2 - 8, 14, VIZON, 2)
                t = "Henüz çekilmedi"
                c.text(((fk[0] + fk[2] - c.textlength(t, font=F["mini"])) / 2, fk[3] - 30), t, font=F["mini"], fill=YUMUSAK)
            c.text((x + 12, y + 120), f"{ALANLAR[a][0]} fotoğrafı", font=F["baslik"], fill=METIN)
            if a in self.fotolar:
                tik(c, x + 12, y + 142, 9, YESIL, 2)
                c.text((x + 26, y + 137), "Çekildi", font=F["kucuk"], fill=YESIL)
            else:
                c.text((x + 12, y + 137), "Sırada" if aktif else "Bekliyor", font=F["kucuk"],
                       fill=KARAMEL if aktif else YUMUSAK)
            self.butonlar.append((kutu, ("alan", a)))
        hazir = all(a in self.fotolar for a in alanlar)
        self.buton(c, (16, H - NAV - 62, W - 16, H - NAV - 12), "Analizi Başlat", ("analiz",),
                   tur="birincil" if hazir and not self.calisiyor() else "pasif")

    # ---------- Öneriler (kaydırılabilir) ----------
    def ciz_sonuc(self, c, pil):
        self.ust_cubuk(c, "Analiz Sonucu", geri="kamera",
                       simgeler=[(simge_kaydet, ("kaydet",)), (simge_belge, ("rapor",))] if self.sonuclar else None)
        gorunur = H - NAV - UST
        if not self.sonuclar:
            c.text((20, UST + 30), "Henüz analiz yok.", font=F["h2"], fill=METIN)
            c.text((20, UST + 58), "Kamera sekmesinden fotoğraf çekip analizi başlat.", font=F["govde"], fill=YUMUSAK)
            return
        anahtar = (id(self.sonuclar), self.aktif, self.sonuclar[self.aktif].get("cinsiyet"),
                   self.sonuclar[self.aktif].get("boy"))
        if self._onbellek is None or self._onbellek[0] != anahtar:
            icerik, butonlar, boy = self._sonuc_icerigi()
            self._onbellek = (anahtar, icerik, butonlar, boy)
        _, icerik, butonlar, boy = self._onbellek
        self.icerik_boyu = boy
        self.kaydir = int(max(0, min(self.kaydir, boy - gorunur)))
        pil.paste(icerik.crop((0, self.kaydir, W, self.kaydir + gorunur)), (0, UST))
        for (x1, y1, x2, y2), eylem in butonlar:
            y1, y2 = y1 - self.kaydir + UST, y2 - self.kaydir + UST
            if y2 > UST and y1 < H - NAV:
                self.butonlar.append(((x1, max(y1, UST), x2, min(y2, H - NAV)), eylem))
        if boy > gorunur:                          # kaydırma çubuğu
            cb = gorunur * gorunur / boy
            cy = UST + (gorunur - cb) * self.kaydir / (boy - gorunur)
            c.rounded_rectangle((W - 6, cy + 4, W - 3, cy + cb - 4), radius=2, fill=VIZON)
        c.line((0, UST, W, UST), fill=CIZGI)

    def _sonuc_icerigi(self):
        """Öneriler sayfasının tamamını uzun bir tuvale çizer (kaydırma bu tuvalden kırpılır)."""
        pil = Image.new("RGB", (W, 4000), BEJ)
        c = ImageDraw.Draw(pil)
        dis = self.butonlar
        self.butonlar = []
        kisi = self.sonuclar[self.aktif]
        v, r = kisi["vucut"], kisi["renk"]
        y = 14
        if len(self.sonuclar) > 1:                         # kişi sekmeleri
            x = 16
            for i, k in enumerate(self.sonuclar):
                bw = c.textlength(k["ad"], font=F["baslik"]) + 32
                c.rounded_rectangle((x, y, x + bw, y + 34), radius=17, fill=KAHVE if i == self.aktif else KREM,
                                    outline=KAHVE)
                c.text((x + 16, y + 7), k["ad"], font=F["baslik"], fill=BEYAZ if i == self.aktif else KAHVE)
                self.butonlar.append(((x, y, x + bw, y + 34), ("aktif", i)))
                x += bw + 8
            y += 48

        # Bu kişi için cinsiyet (iki kişilik fotoğrafta her kişi ayrı seçilebilir)
        c.text((20, y + 7), "Öneriler:", font=F["baslik"], fill=METIN)
        x = 96
        for deger, ad in (("kadin", "Kadın"), ("erkek", "Erkek"), (None, "Belirtilmedi")):
            x += self.secim_cipi(c, x, y, ad, kisi.get("cinsiyet") == deger, ("kisi_cinsiyet", deger)) + 8
        y += 46

        # 1) Çekilen fotoğraf + ölçüm çizimleri
        gorseller = []
        if kisi.get("vucut_cizim") is not None:
            gorseller.append(("Vücut ölçümü", kisi["vucut_cizim"]))
        if kisi.get("renk_cizim") is not None:
            gorseller.append(("Renk ölçümü", kisi["renk_cizim"]))
        if not gorseller and kisi.get("foto") is not None:
            gorseller.append(("Çektiğin fotoğraf", kisi["foto"]))
        if gorseller:
            gh = 300 if len(gorseller) == 1 else 250
            c.rounded_rectangle((16, y, W - 16, y + gh + 74), radius=22, fill=KREM)
            c.text((32, y + 14), "Çektiğin fotoğraf", font=F["h2"], fill=METIN)
            n = len(gorseller)
            gw = (W - 64 - 12 * (n - 1)) / n
            for i, (ad, g) in enumerate(gorseller):
                x = 32 + i * (gw + 12)
                c.rounded_rectangle((x, y + 44, x + gw, y + 44 + gh), radius=14, fill=BEJ)
                foto_yerlestir(pil, g, (x, y + 44, x + gw, y + 44 + gh), kapla=False, yaricap=12)
                c.text((x + 4, y + gh + 50), ad, font=F["kucuk"], fill=YUMUSAK)
            y += gh + 74 + 12

        # 2) Sonuç kutucukları
        kutular = [x for x in (("vucut", v), ("renk", r)) if x[1]]
        if kutular:
            n = len(kutular)
            kw = (W - 32 - 12 * (n - 1)) / n
            for i, (tur, x_) in enumerate(kutular):
                x = 16 + i * (kw + 12)
                c.rounded_rectangle((x, y, x + kw, y + 172), radius=20, fill=KREM)
                if tur == "vucut":
                    c.text((x + 16, y + 14), "VÜCUT TİPİ", font=F["etiket"], fill=KARAMEL)
                    ad = gorunen_ad(x_["tip"], kisi.get("cinsiyet"))
                    c.text((x + 16, y + 32), ad, font=F["h1"] if c.textlength(ad, font=F["h1"]) < kw - 30 else F["h2"],
                           fill=METIN)
                    satirlar = [f"Omuz/kalça {x_['omuz_kalca']:.2f}", f"Bel/kalça {x_['bel_kalca']:.2f}"]
                    if x_.get("ysa"):
                        satirlar.append(f"YSA: {x_['ysa']['tip']} (%{x_['ysa']['olasilik'] * 100:.0f})")
                    for j, s in enumerate(satirlar):
                        c.text((x + 16, y + 66 + j * 18), s, font=F["kucuk"], fill=YUMUSAK)
                else:
                    c.text((x + 16, y + 14), "RENK MEVSİMİ", font=F["etiket"], fill=KARAMEL)
                    c.text((x + 16, y + 32), x_["mevsim"], font=F["h1"], fill=METIN)
                    c.text((x + 16, y + 66), f"{x_['cilt']['alt_ton']} alt ton · {x_['kontrast']} kontrast",
                           font=F["kucuk"], fill=YUMUSAK)
                    for j, rr in enumerate(VERI["mevsimler"][x_["mevsim"]]["palet"][:6]):
                        px = x + 16 + j * 26
                        c.ellipse((px, y + 90, px + 20, y + 110), fill=hex_rgb(rr["hex"]), outline=CIZGI)
                guven = x_["guven"]
                c.text((x + 16, y + 126), f"Güven %{guven * 100:.0f}", font=F["etiket"], fill=METIN)
                c.rounded_rectangle((x + 16, y + 146, x + kw - 16, y + 154), radius=4, fill=CIZGI)
                c.rounded_rectangle((x + 16, y + 146, x + 16 + (kw - 32) * guven, y + 154), radius=4,
                                    fill=YESIL if guven >= 0.55 else KARAMEL)
            y += 172 + 12
        for h in kisi["hata"][:3]:
            for s in sar(c, h, F["kucuk"], W - 40):
                c.text((20, y), s, font=F["kucuk"], fill=HATA)
                y += 17
            y += 4

        # 3) Neden bu sonuç?
        if kisi["gerekceler"]:
            satirlar = []
            for kural in kisi["gerekceler"][:3]:
                satirlar.append(sar(c, kural, F["kucuk"], W - 80))
            yuk = 48 + sum(len(s) * 17 + 8 for s in satirlar)
            c.rounded_rectangle((16, y, W - 16, y + yuk), radius=20, fill=KREM)
            c.text((32, y + 14), "Neden bu sonuç?", font=F["h2"], fill=METIN)
            yy = y + 44
            for s in satirlar:
                c.ellipse((34, yy + 6, 40, yy + 12), fill=KARAMEL)
                for satir in s:
                    c.text((48, yy), satir, font=F["kucuk"], fill=YUMUSAK)
                    yy += 17
                yy += 8
            y += yuk + 20

        # Boya göre öneriler
        if kisi.get("boy_bilgisi"):
            b = kisi["boy_bilgisi"]
            satirlar = [sar(c, o, F["kucuk"], W - 80) for o in b["boy_onerileri"]]
            yuk = 48 + sum(len(x) * 17 + 8 for x in satirlar)
            c.rounded_rectangle((16, y, W - 16, y + yuk), radius=20, fill=KREM)
            c.text((32, y + 14), f"Boyuna göre ({b['boy']} cm · {b['boy_grubu']})", font=F["h2"], fill=METIN)
            yy = y + 44
            for x in satirlar:
                c.ellipse((34, yy + 6, 40, yy + 12), fill=KARAMEL)
                for satir in x:
                    c.text((48, yy), satir, font=F["kucuk"], fill=YUMUSAK)
                    yy += 17
                yy += 8
            y += yuk + 20

        # Makyaj ve takı (erkekte aksesuar) önerileri
        if kisi.get("makyaj_taki"):
            y = self._makyaj_taki_karti(c, y, kisi["makyaj_taki"]) + 20

        # 4) Kombin önerileri (gerçek fotoğraflar)
        kombinler = kisi["kombinler"]
        if kombinler:
            c.text((20, y), "Kombin Önerileri", font=F["h1"], fill=METIN)
            alt = "Vücut tipine ve renk paletine göre seçildi" if r else "Vücut tipine göre seçildi (renkler nötr)"
            c.text((20, y + 30), alt, font=F["kucuk"], fill=YUMUSAK)
            y += 58
            for i, k in enumerate(kombinler[:4]):
                y = self._kombin_karti(c, pil, y, i, k, v is not None) + 12
        elif r:
            y = self._renk_paleti_karti(c, y, r) + 12
        if v:
            yak = (VERI_ERKEK if kisi.get("cinsiyet") == "erkek" else VERI)["vucut_tipleri"][v["tip"]]["yakisanlar"]
            satirlar = []
            for bolum, liste in yak.items():
                satirlar.append((bolum, sar(c, ", ".join(liste), F["kucuk"], W - 140)))
            yuk = 50 + sum(max(len(s), 1) * 17 + 6 for _, s in satirlar)
            c.rounded_rectangle((16, y, W - 16, y + yuk), radius=20, fill=KREM)
            c.text((32, y + 14), "Vücut tipine göre önerilen kesimler", font=F["h2"], fill=METIN)
            yy = y + 44
            for bolum, s in satirlar:
                c.text((32, yy), bolum, font=F["etiket"], fill=KAHVE)
                for satir in s:
                    c.text((108, yy), satir, font=F["kucuk"], fill=YUMUSAK)
                    yy += 17
                yy += 6
            y += yuk + 16
        self.buton(c, (16, y, W - 16, y + 46), "Bu sezonun trendlerini keşfet", ("git", "kesfet"), tur="acik")
        y += 58
        y += 12
        butonlar = self.butonlar
        self.butonlar = dis
        return pil.crop((0, 0, W, y)), butonlar, y

    def _renk_satiri(self, c, x, y, etiket, renkler):
        c.text((x, y + 6), etiket, font=F["etiket"], fill=KAHVE)
        rx = x + 92
        for r in renkler:
            c.ellipse((rx, y + 2, rx + 22, y + 24), fill=hex_rgb(r["hex"]), outline=CIZGI)
            c.text((rx + 28, y + 6), r["ad"], font=F["kucuk"], fill=METIN)
            rx += 36 + c.textlength(r["ad"], font=F["kucuk"])
        return y + 32

    def _makyaj_taki_karti(self, c, y, m):
        """Renk mevsimine göre makyaj ve takı (erkekte aksesuar) önerileri kartı."""
        notlar = [sar(c, n, F["kucuk"], W - 80) for n in m["notlar"]]
        if m.get("makyaj"):
            yuk = 48 + len(m["makyaj"]) * 32 + 40 + 44 + 32 + 22 + 24 + sum(len(x) * 17 + 6 for x in notlar) + 10
        else:
            akses = [sar(c, a, F["kucuk"], W - 80) for a in m["aksesuar"]]
            yuk = 48 + 24 + sum(len(x) * 17 + 6 for x in akses) + 12 + sum(len(x) * 17 + 6 for x in notlar) + 10
        c.rounded_rectangle((16, y, W - 16, y + yuk), radius=20, fill=KREM)
        yy = y + 14
        if m.get("makyaj"):
            c.text((32, yy), f"Makyaj önerilerin · {m['mevsim']}", font=F["h2"], fill=METIN)
            yy += 34
            for b in m["makyaj"]:
                yy = self._renk_satiri(c, 32, yy, b["bolum"], b["renkler"])
            for s_ in sar(c, "Fondöten: " + m["fondoten"], F["kucuk"], W - 80)[:2]:
                c.text((32, yy + 4), s_, font=F["kucuk"], fill=YUMUSAK)
                yy += 17
            yy += 26
            c.line((32, yy - 8, W - 32, yy - 8), fill=CIZGI)
            c.text((32, yy), "Takı önerilerin", font=F["h2"], fill=METIN)
            yy += 30
            c.text((32, yy), f"Metal: {m['metal']}", font=F["kucuk"], fill=METIN)
            yy += 20
            yy = self._renk_satiri(c, 32, yy, "Taşlar", m["taslar"][:3])
            c.text((32, yy), f"İnci: {m['inci']}", font=F["kucuk"], fill=METIN)
            yy += 24
        else:
            c.text((32, yy), f"Aksesuar önerilerin · {m['mevsim']}", font=F["h2"], fill=METIN)
            yy += 30
            c.text((32, yy), f"Metal: {m['metal']}", font=F["kucuk"], fill=METIN)
            yy += 24
            for x in akses:
                c.ellipse((34, yy + 6, 40, yy + 12), fill=KARAMEL)
                for s_ in x:
                    c.text((48, yy), s_, font=F["kucuk"], fill=METIN)
                    yy += 17
                yy += 6
            yy += 6
        for x in notlar:
            c.ellipse((34, yy + 6, 40, yy + 12), fill=KARAMEL)
            for s_ in x:
                c.text((48, yy), s_, font=F["kucuk"], fill=YUMUSAK)
                yy += 17
            yy += 6
        return y + yuk

    def _kombin_karti(self, c, pil, y, i, k, vucuda_uygun):
        x1, x2 = 16, W - 16
        tx = x1 + 166
        tg = x2 - 16 - tx
        baslik = sar(c, k["baslik"], F["h2"], tg)[:2]
        parcalar = [sar(c, p["metin"], F["kucuk"], tg - 18)[:2] for p in k["parcalar"]]
        icerik = 32 + len(baslik) * 21 + 8 + sum(len(s) * 16 + 6 for s in parcalar) + 34
        yuk = max(228, icerik + 16)
        c.rounded_rectangle((x1, y, x2, y + yuk), radius=22, fill=KREM)
        fk = (x1 + 10, y + 10, x1 + 154, y + yuk - 10)
        foto = kombin_foto_oku(k)
        if foto is not None:
            foto_yerlestir(pil, foto, fk, kapla=True, yaricap=16, ust_pay=0.1)
        else:
            c.rounded_rectangle(fk, radius=16, fill=BEJ)
            simge_aski(c, (fk[0] + fk[2]) / 2, (fk[1] + fk[3]) / 2, 22, VIZON, 2)
        c.text((tx, y + 14), f"KOMBİN {i + 1}", font=F["etiket"], fill=KARAMEL)
        yy = y + 32
        for s in baslik:
            c.text((tx, yy), s, font=F["h2"], fill=METIN)
            yy += 21
        yy += 8
        for p, satirlar in zip(k["parcalar"], parcalar):
            c.ellipse((tx, yy + 3, tx + 11, yy + 14), fill=hex_rgb(p["hex"]), outline=VIZON)
            for s in satirlar:
                c.text((tx + 18, yy), s, font=F["kucuk"], fill=YUMUSAK)
                yy += 16
            yy += 6
        by = y + yuk - 42
        bx = tx
        rozetler = []
        if vucuda_uygun:
            rozetler.append(("Vücuduna uygun", YESIL_ACIK, YESIL, True))
        if k.get("renk_uyumu") is not None:
            rozetler.append((f"%{k['renk_uyumu']} renk uyumu", KARAMEL_ACIK, KAHVE, False))
        else:
            rozetler.append(("Nötr renkler", CIZGI, YUMUSAK, False))
        for metin, zemin, renk, tikli in rozetler:
            rw = c.textlength(metin, font=F["etiket"]) + (36 if tikli else 22)
            if bx + rw > x2 - 12:
                bx, by = tx, by - 30
            c.rounded_rectangle((bx, by, bx + rw, by + 26), radius=13, fill=zemin)
            if tikli:
                tik(c, bx + 10, by + 8, 9, renk, 2)
            c.text((bx + (24 if tikli else 11), by + 5), metin, font=F["etiket"], fill=renk)
            bx += rw + 6
        return y + yuk

    def _renk_paleti_karti(self, c, y, r):
        m = VERI["mevsimler"][r["mevsim"]]
        c.rounded_rectangle((16, y, W - 16, y + 250), radius=22, fill=KREM)
        c.text((32, y + 14), f"Renk paletin · {r['mevsim']}", font=F["h2"], fill=METIN)
        for j, s in enumerate(sar(c, m["tanim"], F["kucuk"], W - 70)[:2]):
            c.text((32, y + 42 + j * 17), s, font=F["kucuk"], fill=YUMUSAK)
        for j, rr in enumerate(m["palet"][:8]):
            cx = 32 + j * 60
            c.ellipse((cx, y + 84, cx + 42, y + 126), fill=hex_rgb(rr["hex"]), outline=CIZGI)
            c.text((cx, y + 130), rr["ad"][:9], font=F["mini"], fill=YUMUSAK)
        c.text((32, y + 156), "Metal: " + m["metal"], font=F["kucuk"], fill=METIN)
        c.text((32, y + 176), "Kaçın: " + ", ".join(x["ad"] for x in m["kacin"][:3]), font=F["kucuk"], fill=METIN)
        self.buton(c, (32, y + 202, 260, y + 238), "Kombinler için Tam Analiz", ("mod", "tam"), tur="acik",
                   font=F["baslik"])
        return y + 250

    # ---------- Keşfet (kaydırılabilir) ----------
    def kesfet_mevsimi(self):
        """Mevsimine uyarla için kişinin renk mevsimi (analiz yapıldıysa)."""
        for k in ([self.sonuclar[self.aktif]] if self.sonuclar else []) + self.sonuclar:
            if k.get("renk"):
                return k["renk"]["mevsim"]
        return None

    def kesfet_cinsiyeti(self):
        if self.kesfet_filtre is not None:
            return None if self.kesfet_filtre == "hepsi" else self.kesfet_filtre
        if self.sonuclar and self.sonuclar[self.aktif].get("cinsiyet"):
            return self.sonuclar[self.aktif]["cinsiyet"]
        return self.cinsiyet

    def ciz_kesfet(self, c, pil):
        self.ust_cubuk(c, "Keşfet", geri=None)
        if self.kesfet_veri is None:
            self.kesfet_veri = kesfet.trendler()
        gorunur = H - NAV - UST
        anahtar = (self.kesfet_sekme, self.kesfet_cinsiyeti(), self.kesfet_filtre, tuple(sorted(self.acik_trend)),
                   tuple(sorted(self.acik_uyarla)), tuple(sorted(self.acik_modul)), self.haber["durum"],
                   self.kesfet_mevsimi(), len(self.trend_cizimleri))
        if self._onbellek is None or self._onbellek[0] != ("kesfet", anahtar):
            icerik, butonlar, boy = self._kesfet_icerigi()
            self._onbellek = (("kesfet", anahtar), icerik, butonlar, boy)
        _, icerik, butonlar, boy = self._onbellek
        self.icerik_boyu = boy
        self.kaydir = int(max(0, min(self.kaydir, boy - gorunur)))
        pil.paste(icerik.crop((0, self.kaydir, W, self.kaydir + gorunur)), (0, UST))
        for (x1, y1, x2, y2), eylem in butonlar:
            y1, y2 = y1 - self.kaydir + UST, y2 - self.kaydir + UST
            if y2 > UST and y1 < H - NAV:
                self.butonlar.append(((x1, max(y1, UST), x2, min(y2, H - NAV)), eylem))
        if boy > gorunur:
            cb = gorunur * gorunur / boy
            cy = UST + (gorunur - cb) * self.kaydir / (boy - gorunur)
            c.rounded_rectangle((W - 6, cy + 4, W - 3, cy + cb - 4), radius=2, fill=VIZON)
        c.line((0, UST, W, UST), fill=CIZGI)

    def _kesfet_icerigi(self):
        pil = Image.new("RGB", (W, 9000), BEJ)
        c = ImageDraw.Draw(pil)
        dis, self.butonlar = self.butonlar, []
        cinsiyet = self.kesfet_cinsiyeti()
        mevsim = self.kesfet_mevsimi()
        veri = self.kesfet_veri
        y = 12
        # Trendler / Rehber: iki ayrı bölüm, üstte ayrı düğmelerle
        c.rounded_rectangle((16, y, W - 16, y + 44), radius=22, fill=(230, 221, 210))
        for i, (deger, ad) in enumerate((("trendler", "Trendler"), ("rehber", "Rehber"))):
            bx1 = 20 + i * (W - 40) / 2
            bx2 = bx1 + (W - 40) / 2
            secili_sekme = self.kesfet_sekme == deger
            if secili_sekme:
                c.rounded_rectangle((bx1, y + 4, bx2, y + 40), radius=18, fill=KAHVE)
            c.text(((bx1 + bx2 - c.textlength(ad, font=F["baslik"])) / 2, y + 12), ad, font=F["baslik"],
                   fill=BEYAZ if secili_sekme else YUMUSAK)
            self.butonlar.append(((bx1, y, bx2, y + 44), ("ksekme", deger)))
        y += 58
        # Filtre
        x = 16
        secili = self.kesfet_filtre or (cinsiyet or "hepsi")
        for deger, ad in (("hepsi", "Hepsi"), ("kadin", "Kadın"), ("erkek", "Erkek")):
            x += self.secim_cipi(c, x, y, ad, secili == deger, ("kfiltre", deger)) + 8
        t = f"Güncelleme {veri['guncelleme']}"
        c.text((W - 20 - c.textlength(t, font=F["mini"]), y + 8), t, font=F["mini"], fill=YUMUSAK)
        y += 46
        if self.kesfet_sekme == "rehber":
            y = self._rehber_bolumu(c, y, cinsiyet, pil)
            butonlar, self.butonlar = self.butonlar, dis
            return pil.crop((0, 0, W, y)), butonlar, y
        # Kişisel uyarlama bilgisi
        c.rounded_rectangle((16, y, W - 16, y + 62), radius=18, fill=KARAMEL_ACIK)
        if mevsim:
            m1, m2 = f"Renk mevsimin: {mevsim}", "Bir trende dokun, 'Mevsimime uyarla' ile renklerini sana göre değiştir."
        else:
            m1, m2 = "Trendleri sana uyarlayalım", "Renk analizi yaparsan her trendin renklerini paletine çeviririm."
            self.buton(c, (W - 150, y + 15, W - 28, y + 47), "Renk analizi", ("mod", "renk"), font=F["etiket"])
        c.text((32, y + 12), m1, font=F["baslik"], fill=KAHVE)
        for i, satir in enumerate(sar(c, m2, F["kucuk"], (W - 64) if mevsim else (W - 200))[:2]):
            c.text((32, y + 32 + i * 15), satir, font=F["kucuk"], fill=KAHVE)
        y += 76

        # Güncel haber başlıkları
        c.text((20, y), "GÜNCEL MODA HABERLERİ", font=F["etiket"], fill=KARAMEL)
        y += 22
        if self.haber["durum"] != "hazir":
            c.rounded_rectangle((16, y, W - 16, y + 48), radius=16, fill=KREM)
            m = "Başlıklar yükleniyor…" if self.haber["durum"] in ("bekliyor", "yukleniyor") else (self.haber["hata"] or "")
            c.text((32, y + 15), m, font=F["kucuk"], fill=YUMUSAK)
            y += 60
        else:
            for h in self.haber["liste"][:5]:
                satirlar = sar(c, h["baslik"], F["baslik"], W - 80)[:2]
                yuk = 30 + len(satirlar) * 18
                c.rounded_rectangle((16, y, W - 16, y + yuk), radius=16, fill=KREM)
                c.text((32, y + 9), f"{h['kaynak']}  ·  {h['tarih']}", font=F["mini"], fill=KARAMEL)
                for i, s_ in enumerate(satirlar):
                    c.text((32, y + 25 + i * 18), s_, font=F["baslik"], fill=METIN)
                ok_isareti(c, W - 34, y + yuk / 2, 5, VIZON, "sag", 2)
                self.butonlar.append(((16, y, W - 16, y + yuk), ("haber", h["link"])))
                y += yuk + 8
            y += 6

        # Trend arşivi: sezon sezon
        trendler = {t["kimlik"]: t for t in veri["trendler"] if kesfet._cinsiyete_uygun(t, cinsiyet)}
        for sezon in veri["arsiv"]:
            kimlikler = [k for k in sezon["trendler"] if k in trendler]
            if not kimlikler:
                continue
            y += 10
            c.text((20, y), sezon["baslik"], font=F["h2"], fill=METIN)
            c.text((20, y + 24), f"{sezon['ozet']} · {sezon['tarih']}", font=F["mini"], fill=YUMUSAK)
            y += 48
            for k in kimlikler:
                y = self._trend_karti(c, pil, y, trendler[k], mevsim) + 14

        y += 6
        self.buton(c, (16, y, W - 16, y + 46), "Rehbere geç", ("ksekme", "rehber"), tur="acik")
        y += 70
        butonlar, self.butonlar = self.butonlar, dis
        return pil.crop((0, 0, W, y)), butonlar, y

    def _rehber_bolumu(self, c, y, cinsiyet, pil=None):
        """Rehber sekmesi: kişinin makyaj/takı önerileri (analiz varsa) ve cinsiyete göre modüller."""
        kisi = self.sonuclar[self.aktif] if self.sonuclar else None
        if kisi and kisi.get("makyaj_taki") and (cinsiyet in (None, kisi.get("cinsiyet"))
                                                  or (cinsiyet == "kadin" and kisi.get("cinsiyet") is None)):
            c.text((20, y), "Sana özel", font=F["h1"], fill=METIN)
            y = self._makyaj_taki_karti(c, y + 36, kisi["makyaj_taki"]) + 20
        elif not kisi or not kisi.get("renk"):
            c.rounded_rectangle((16, y, W - 16, y + 70), radius=18, fill=KARAMEL_ACIK)
            c.text((32, y + 12), "Makyaj ve takı önerilerin için", font=F["baslik"], fill=KAHVE)
            c.text((32, y + 34), "renk analizi yap; ruj, allık, far ve takı renklerin çıkar.", font=F["kucuk"], fill=KAHVE)
            self.buton(c, (W - 150, y + 20, W - 28, y + 50), "Renk analizi", ("mod", "renk"), font=F["etiket"])
            y += 86
        baslik = {"kadin": "Kadınlar için rehber", "erkek": "Erkekler için rehber"}.get(cinsiyet, "Rehber")
        c.text((20, y), baslik, font=F["h1"], fill=METIN)
        alt = "Önce sana özel modüller, sonra herkese uygun olanlar." if cinsiyet else "Kadın ya da Erkek seçerek daraltabilirsin."
        c.text((20, y + 30), alt, font=F["kucuk"], fill=YUMUSAK)
        y += 56
        rehber = kesfet.rehber_modulleri(cinsiyet)
        for m in rehber["moduller"]:
            y = self._modul_karti(c, y, m, pil) + 10
        for s_ in sar(c, rehber["not"], F["mini"], W - 40):
            c.text((20, y), s_, font=F["mini"], fill=YUMUSAK)
            y += 15
        return y + 24

    def _trend_karti(self, c, pil, y, t, mevsim):
        x1, x2 = 16, W - 16
        tx = x1 + 168
        tg = x2 - 16 - tx
        a = t.get("analiz") or {}
        baslik = sar(c, t["baslik"], F["h2"], tg)[:2]
        ozet = sar(c, t["ozet"], F["kucuk"], tg)[:5]
        ust_yuk = max(250, 34 + len(baslik) * 21 + 6 + len(ozet) * 16 + 124)
        acik = t["kimlik"] in self.acik_trend
        uyarla = t["kimlik"] in self.acik_uyarla
        # ayrıntı ve uyarlama bölümlerinin yüksekliğini önceden hesapla
        detay_satir = []
        if acik:
            for m in t["nasil_giyilir"]:
                detay_satir.append(sar(c, m, F["kucuk"], W - 90))
        uyarlama = kesfet.mevsime_uyarla(t["kimlik"], mevsim, VERI) if (uyarla and mevsim) else None
        yuk = ust_yuk
        if acik:
            yuk += 30 + sum(len(x) * 16 + 6 for x in detay_satir) + 40 + 250
        if uyarlama:
            yuk += 70 + len(uyarlama["eslesmeler"]) * 34
        c.rounded_rectangle((x1, y, x2, y + yuk), radius=22, fill=KREM)
        foto = kombin_foto_oku({"foto": t["foto_url"].replace("kesfet-foto", "kesfet_fotolar")})
        fk = (x1 + 10, y + 10, x1 + 156, y + ust_yuk - 10)
        if foto is not None:
            foto_yerlestir(pil, foto, fk, kapla=True, yaricap=16, ust_pay=0.12)
        cins = {"kadin": "KADIN", "erkek": "ERKEK"}.get(t["cinsiyet"], "KADIN · ERKEK")
        c.text((tx, y + 14), cins, font=F["etiket"], fill=KARAMEL)
        yy = y + 32
        for s_ in baslik:
            c.text((tx, yy), s_, font=F["h2"], fill=METIN)
            yy += 21
        yy += 4
        for s_ in ozet:
            c.text((tx, yy), s_, font=F["kucuk"], fill=YUMUSAK)
            yy += 16
        # Görüntü işleme analizi: baskın renkler, kontrast, kesim, doku
        yy = y + ust_yuk - 122
        c.text((tx, yy), "GÖRÜNTÜ İŞLEME ANALİZİ", font=F["etiket"], fill=KAHVE)
        rx = tx
        for r in (a.get("renkler") or [])[:4]:
            c.ellipse((rx, yy + 18, rx + 22, yy + 40), fill=hex_rgb(r["hex"]), outline=CIZGI)
            c.text((rx, yy + 42), f"%{r['oran'] * 100:.0f}", font=F["mini"], fill=YUMUSAK)
            rx += 32
        c.text((rx + 4, yy + 20), f"Kontrast {a.get('kontrast', '-').lower()}", font=F["mini"], fill=METIN)
        c.text((rx + 4, yy + 34), (a.get("kumas_dokusu") or "").split(" (")[0], font=F["mini"], fill=METIN)
        c.text((tx, yy + 58), (a.get("kesim") or ""), font=F["mini"], fill=METIN)
        # Düğmeler
        by = y + ust_yuk - 36
        if mevsim:
            self.buton(c, (tx, by, tx + 150, by + 30), "Mevsimime uyarla" if not uyarla else "Uyarlamayı kapat",
                       ("uyarla", t["kimlik"]), tur="birincil" if not uyarla else "ikincil", font=F["etiket"])
        else:
            self.buton(c, (tx, by, tx + 150, by + 30), "Mevsimime uyarla", None, tur="pasif", font=F["etiket"])
        self.buton(c, (tx + 158, by, x2 - 12, by + 30), "Kapat" if acik else "Ayrıntı", ("trend", t["kimlik"]),
                   tur="ikincil", font=F["etiket"])
        yy = y + ust_yuk
        if uyarlama:
            c.line((x1 + 16, yy, x2 - 16, yy), fill=CIZGI)
            c.text((x1 + 16, yy + 12), f"Senin paletine göre ({mevsim}) · uyum %{uyarlama['uyum']}", font=F["baslik"],
                   fill=METIN)
            c.text((x1 + 16, yy + 32), uyarlama["yorum"], font=F["kucuk"], fill=YUMUSAK)
            yy += 58
            for e in uyarlama["eslesmeler"]:
                tr, sn = e["trend_renk"], e["senin_rengin"]
                c.ellipse((x1 + 16, yy, x1 + 42, yy + 26), fill=hex_rgb(tr["hex"]), outline=CIZGI)
                c.text((x1 + 50, yy + 5), f"Trend: {tr['ad']}", font=F["kucuk"], fill=METIN)
                ok_isareti(c, x1 + 196, yy + 13, 6, KARAMEL, "sag", 2)
                c.ellipse((x1 + 214, yy, x1 + 240, yy + 26), fill=hex_rgb(sn["hex"]), outline=CIZGI)
                c.text((x1 + 248, yy + 5), f"Sana: {sn['ad']}", font=F["kucuk"], fill=METIN)
                etiket = "zaten uyumlu" if e["zaten_uyumlu"] else f"ΔE {e['delta_e']:.0f}"
                c.text((x2 - 20 - c.textlength(etiket, font=F["mini"]), yy + 7), etiket, font=F["mini"],
                       fill=YESIL if e["zaten_uyumlu"] else YUMUSAK)
                yy += 34
            yy += 12
        if acik:
            c.line((x1 + 16, yy, x2 - 16, yy), fill=CIZGI)
            c.text((x1 + 16, yy + 10), "Nasıl giyilir?", font=F["baslik"], fill=METIN)
            yy += 32
            for x in detay_satir:
                c.ellipse((x1 + 18, yy + 6, x1 + 24, yy + 12), fill=KARAMEL)
                for s_ in x:
                    c.text((x1 + 32, yy), s_, font=F["kucuk"], fill=YUMUSAK)
                    yy += 16
                yy += 6
            c.text((x1 + 16, yy + 4), f"Kumaş: {t['kumas']}   ·   Kaynak: {t['kaynak']}", font=F["mini"], fill=YUMUSAK)
            yy += 32
            cizim = self.trend_cizimleri.get(t["kimlik"])
            c.text((x1 + 16, yy), "Analiz çizimi: ölçülen kıyafet bölgesi ve baskın renkler", font=F["mini"], fill=KAHVE)
            if cizim is not None:
                c.rounded_rectangle((x1 + 16, yy + 18, x2 - 16, yy + 238), radius=14, fill=BEJ)
                foto_yerlestir(pil, cizim, (x1 + 16, yy + 18, x2 - 16, yy + 238), kapla=False, yaricap=12)
        return y + yuk

    def _modul_karti(self, c, y, m, pil=None):
        acik = m["kimlik"] in self.acik_modul
        ozet = sar(c, m["ozet"], F["kucuk"], W - 100)[:2]
        bolumler = []
        FOTO = 64                                   # her MADDENİN solunda kendi örnek fotoğrafı (kare)
        if acik:
            for b in m["bolumler"]:
                ogeler = b.get("ogeler") or [{"baslik": b["baslik"], "aciklama": x, "foto": b.get("foto")} for x in b["maddeler"]]
                bolumler.append((b["baslik"], [(o["baslik"], sar(c, o["aciklama"], F["kucuk"], W - 100 - FOTO - 10), o.get("foto"))
                                               for o in ogeler]))
        yuk = 52 + len(ozet) * 16
        if acik:
            yuk += sum(24 + sum(max(20 + len(sat) * 16, FOTO) + 8 for _, sat, _f in og) for _, og in bolumler) + 6
        c.rounded_rectangle((16, y, W - 16, y + yuk), radius=18, fill=KREM)
        etiket = {"kadin": "KADIN", "erkek": "ERKEK", "hepsi": "HERKES"}[m["cinsiyet"]]
        c.text((32, y + 12), etiket, font=F["etiket"], fill=KARAMEL)
        c.text((32 + c.textlength(etiket, font=F["etiket"]) + 10, y + 10), m["baslik"], font=F["baslik"], fill=METIN)
        ok_isareti(c, W - 40, y + 20, 6, VIZON, "sag" if not acik else "sol", 2)
        yy = y + 34
        for s_ in ozet:
            c.text((32, yy), s_, font=F["kucuk"], fill=YUMUSAK)
            yy += 16
        if acik:
            yy += 8
            for bas, ogeler in bolumler:
                c.text((32, yy), bas, font=F["etiket"], fill=KAHVE)
                yy += 24
                for o_bas, satirlar, foto_yolu in ogeler:
                    oy = yy
                    foto = kombin_foto_oku({"foto": foto_yolu.replace("rehber-foto", "rehber_fotolar")}) if foto_yolu else None
                    if foto is not None and pil is not None:
                        foto_yerlestir(pil, foto, (32, oy, 32 + FOTO, oy + FOTO), kapla=True, yaricap=10, ust_pay=0.0)
                    tx = 32 + FOTO + 10
                    c.text((tx, oy), o_bas, font=F["etiket"], fill=METIN)
                    oy += 20
                    for s_ in satirlar:
                        c.text((tx, oy), s_, font=F["kucuk"], fill=YUMUSAK)
                        oy += 16
                    yy = max(oy, yy + FOTO) + 8
                yy += 6
        self.butonlar.append(((16, y, W - 16, y + yuk), ("modul", m["kimlik"])))
        return y + yuk

    # ---------- analiz sürerken ----------
    def ciz_bekleme(self, pil):
        katman = Image.new("RGBA", (W, H), (46, 26, 18, 120))
        pil = Image.alpha_composite(pil.convert("RGBA"), katman).convert("RGB")
        c = ImageDraw.Draw(pil)
        c.rounded_rectangle((70, 300, W - 70, 470), radius=24, fill=KREM)
        a = (time.time() * 300) % 360
        c.arc((W / 2 - 26, 324, W / 2 + 26, 376), 0, 360, fill=CIZGI, width=6)
        c.arc((W / 2 - 26, 324, W / 2 + 26, 376), a, a + 100, fill=KAHVE, width=6)
        t = "Analiz ediliyor…"
        c.text(((W - c.textlength(t, font=F["h2"])) / 2, 394), t, font=F["h2"], fill=METIN)
        m = self.ilerleme.get("adim", "")
        c.text(((W - c.textlength(m, font=F["kucuk"])) / 2, 424), m, font=F["kucuk"], fill=YUMUSAK)
        return pil

    # ---------- tüm ekran ----------
    def ciz(self, onizleme=None):
        self.butonlar = []
        pil = Image.new("RGB", (W, H), BEJ)
        c = ImageDraw.Draw(pil)
        if self.ekran == "giris":
            self.ciz_giris(c, pil)
        elif self.ekran == "secim":
            self.ciz_secim(c, pil)
        elif self.ekran == "kamera":
            self.ciz_kamera(c, pil, onizleme)
        elif self.ekran == "kesfet":
            self.ciz_kesfet(c, pil)
        else:
            self.ciz_sonuc(c, pil)
        self.alt_gezinme(c)
        if self.calisiyor():
            pil = self.ciz_bekleme(pil)
            self.butonlar = []
            c = ImageDraw.Draw(pil)
        if time.time() < self.bildirim_bitis:
            tw = c.textlength(self.bildirim, font=F["baslik"])
            c.rounded_rectangle(((W - tw) / 2 - 20, H - NAV - 112, (W + tw) / 2 + 20, H - NAV - 74), radius=19, fill=METIN)
            c.text(((W - tw) / 2, H - NAV - 103), self.bildirim, font=F["baslik"], fill=BEYAZ)
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    def bildir(self, metin, sure=4.0):
        self.bildirim, self.bildirim_bitis = metin, time.time() + sure

    def tikla(self, x, y):
        self.son_tik = (x, y)
        for (x1, y1, x2, y2), eylem in reversed(self.butonlar):
            if x1 <= x <= x2 and y1 <= y <= y2:
                return eylem
        return None


# =====================================================================
# Pencereye yerleştirme: pencere büyütülünce gri boşluk kalmaz
# =====================================================================
_ARKA_ONBELLEK = {}


def pencereye_yerlestir(ekran, ww, wh):
    """Uygulama ekranını pencere boyutuna yerleştirir.
    Pencere uygulamayla aynı orandaysa ekran pencereyi tamamen doldurur;
    pencere büyütülürse (tam ekran) uygulama ortada telefon gibi durur,
    çevresi gri değil marka renginde bir arka planla doldurulur.
    Döndürür: (görüntü, x kayması, y kayması, ölçek) -> fare koordinatlarını çevirmek için."""
    s_tam = min(ww / W, wh / H)
    if abs(ww - W * s_tam) < 12 and abs(wh - H * s_tam) < 12:          # pencere = uygulama
        return cv2.resize(ekran, (ww, wh), interpolation=cv2.INTER_AREA if s_tam < 1 else cv2.INTER_LINEAR), 0, 0, (ww / W, wh / H)
    s = min((wh - 48) / H, (ww - 48) / W, 1.0)
    aw, ah = int(W * s), int(H * s)
    ox, oy = (ww - aw) // 2, (wh - ah) // 2
    if wh > 900 and ww > 1500:
        ox = int(ww * 0.58 - aw / 2)
    anahtar = (ww, wh)
    if anahtar not in _ARKA_ONBELLEK:
        arka = np.zeros((wh, ww, 3), np.uint8)
        ust_r, alt_r = np.array((44, 34, 74), float), np.array((22, 20, 40), float)     # BGR: koyu kahve
        t = np.linspace(0, 1, wh)[:, None]
        arka[:] = (ust_r * (1 - t) + alt_r * t)[:, None, :].astype(np.uint8)
        golge = np.zeros((wh // 4 + 1, ww // 4 + 1), np.uint8)        # telefonun gölgesi (çeyrek boyutta)
        cv2.rectangle(golge, (ox // 4, (oy + 14) // 4), ((ox + aw) // 4, (oy + ah + 14) // 4), 255, -1)
        golge = cv2.GaussianBlur(golge, (0, 0), 6)
        golge = cv2.resize(golge, (ww, wh))[..., None].astype(np.float32) / 255 * 0.55
        arka = (arka * (1 - golge)).astype(np.uint8)
        sol_bosluk = ox - 40
        if sol_bosluk > 380:                                           # sol tarafta marka yazısı
            pil = Image.fromarray(cv2.cvtColor(arka, cv2.COLOR_BGR2RGB))
            c = ImageDraw.Draw(pil)
            x = max(40, ox - 40 - 430)
            yb = wh // 2 - 120
            c.text((x, yb), "Stil Analiz", font=F["marka"], fill=(241, 220, 201))
            c.text((x, yb + 66), "Görüntü İşleme ile kişisel stil", font=F["marka_alt"], fill=(214, 190, 170))
            for j, m in enumerate(("OpenCV + MediaPipe ile vücut ve renk ölçümü",
                                   "Android uygulamasıyla aynı Python analizi",
                                   "Fotoğraflar yalnızca bu bilgisayarda kalır")):
                c.ellipse((x, yb + 120 + j * 30, x + 8, yb + 128 + j * 30), fill=(203, 138, 88))
                c.text((x + 20, yb + 112 + j * 30), m, font=F["govde"], fill=(220, 205, 192))
            arka = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        maske_pil = Image.new("L", (aw, ah), 0)                        # telefonun yuvarlak köşeleri
        ImageDraw.Draw(maske_pil).rounded_rectangle((0, 0, aw - 1, ah - 1), radius=int(26 * s), fill=255)
        maske = np.array(maske_pil)
        _ARKA_ONBELLEK.clear()
        _ARKA_ONBELLEK[anahtar] = (arka, (maske.astype(np.float32) / 255)[..., None])
    arka, maske = _ARKA_ONBELLEK[anahtar]
    tuval = arka.copy()
    k = cv2.resize(ekran, (aw, ah), interpolation=cv2.INTER_AREA) if s < 1 else ekran
    bolge = tuval[oy:oy + ah, ox:ox + aw]
    tuval[oy:oy + ah, ox:ox + aw] = (k * maske + bolge * (1 - maske)).astype(np.uint8)
    return tuval, ox, oy, (s, s)


# =====================================================================
# Önizleme çizimi, kaydetme ve rapor
# =====================================================================
def onizleme_hazirla(kare, kisiler, secim, geri_sayim=None):
    """Kareyi önizleme alanını dolduracak şekilde yerleştirir, kişi kutularını ve geri sayımı çizer."""
    h, w = kare.shape[:2]
    olcek = max(ONIZLEME[0] / w, ONIZLEME[1] / h)
    k = cv2.resize(kare, (int(round(w * olcek)), int(round(h * olcek))), interpolation=cv2.INTER_AREA)
    ox, oy = (ONIZLEME[0] - k.shape[1]) // 2, (ONIZLEME[1] - k.shape[0]) // 2
    tuval = np.zeros((ONIZLEME[1], ONIZLEME[0], 3), np.uint8)
    sx, sy = max(-ox, 0), max(-oy, 0)
    tx, ty = max(ox, 0), max(oy, 0)
    gw, gh = min(k.shape[1] - sx, ONIZLEME[0] - tx), min(k.shape[0] - sy, ONIZLEME[1] - ty)
    tuval[ty:ty + gh, tx:tx + gw] = k[sy:sy + gh, sx:sx + gw]
    pil = Image.fromarray(cv2.cvtColor(tuval, cv2.COLOR_BGR2RGB))
    c = ImageDraw.Draw(pil)
    for i, kisi in enumerate(kisiler):
        x1, y1, x2, y2 = [v * olcek for v in kisi["kutu"]]
        x1, x2, y1, y2 = x1 + ox, x2 + ox, max(y1 + oy, 2), min(y2 + oy, ONIZLEME[1] - 2)
        vurgulu = secim == "hepsi" or secim == i
        renk = (255, 250, 245) if vurgulu else (190, 180, 170)
        c.rounded_rectangle((x1, y1, x2, y2), radius=10, outline=renk, width=3 if vurgulu else 1)
        tw = c.textlength(kisi["ad"], font=F["etiket"]) + 16
        ly = max(y1 + 6, 44)                      # üstteki ipucu yazısının altında kalsın
        c.rounded_rectangle((x1 + 6, ly, x1 + 6 + tw, ly + 20), radius=10, fill=KAHVE if vurgulu else (90, 80, 76))
        c.text((x1 + 14, ly + 3), kisi["ad"], font=F["etiket"], fill=(255, 250, 245))
    if geri_sayim is not None:
        cx, cy, r = ONIZLEME[0] // 2, ONIZLEME[1] // 2, 54
        c.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 250, 245), outline=KAHVE, width=4)
        t = str(geri_sayim)
        c.text((cx - c.textlength(t, font=F["sayi"]) / 2, cy - 58), t, font=F["sayi"], fill=KAHVE)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def kombinleri_kaydet(uyg):
    """Her kişinin sonucunu ve kombin önerilerini canli_kayitlar/kombinlerim.json'a ekler."""
    KAYIT.mkdir(exist_ok=True)
    yol = KAYIT / "kombinlerim.json"
    try:
        kayitlar = json.loads(yol.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        kayitlar = []
    adet = 0
    for kisi in uyg.sonuclar:
        if not (kisi["vucut"] or kisi["renk"]):
            continue
        kayitlar.append({
            "zaman": datetime.now().strftime("%Y-%m-%d %H:%M"), "kisi": kisi["ad"],
            "vucut_tipi": kisi["vucut"]["tip"] if kisi["vucut"] else None,
            "mevsim": kisi["renk"]["mevsim"] if kisi["renk"] else None,
            "kombinler": [{"baslik": k["baslik"], "parcalar": [p["metin"] for p in k["parcalar"]],
                           "foto": k.get("foto"), "renk_uyumu": k.get("renk_uyumu")} for k in kisi["kombinler"]],
        })
        adet += 1
    yol.write_text(json.dumps(kayitlar, ensure_ascii=False, indent=2), encoding="utf-8")
    return adet


def rapor_olustur(uyg, ac=True):
    """Her kişi için bir sayfa: ölçüm çizimi, sonuçlar, palet, gerekçeler, gerçek fotoğraflı kombinler. PDF."""
    KAYIT.mkdir(exist_ok=True)
    sayfalar = []
    RW, RH = 1240, 1754
    fb = {"b": _font(SERIF, 54), "h": _font(KALIN, 30), "g": _font(DUZ, 24), "k": _font(DUZ, 20), "e": _font(KALIN, 22)}
    for kisi in uyg.sonuclar:
        s = Image.new("RGB", (RW, RH), (255, 253, 249))
        c = ImageDraw.Draw(s)
        c.rectangle((0, 0, RW, 150), fill=KAHVE)
        c.text((70, 40), "Stil Analiz Raporu", font=fb["b"], fill=(255, 250, 245))
        c.text((RW - 520, 64), f"{kisi['ad']} · {datetime.now():%d.%m.%Y %H:%M}", font=fb["g"], fill=(240, 225, 215))
        y = 200
        gorsel = kisi.get("vucut_cizim") if kisi.get("vucut_cizim") is not None else kisi.get("foto")
        if gorsel is not None:
            foto_yerlestir(s, gorsel, (70, y, 450, y + 460), kapla=False, yaricap=16)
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
            if kisi.get("renk_cizim") is not None:
                foto_yerlestir(s, kisi["renk_cizim"], (x, y, x + 300, y + 220), kapla=False, yaricap=12)
                y += 230
        y = max(y, 700)
        c.text((70, y), "Neden bu öneriler?", font=fb["h"], fill=KAHVE)
        y += 46
        for kural in kisi["gerekceler"]:
            for satir in sar(c, "•  " + kural, fb["k"], RW - 140):
                c.text((70, y), satir, font=fb["k"], fill=METIN)
                y += 28
            y += 6
        m = kisi.get("makyaj_taki")
        if m:                                   # makyaj ve takı (erkekte aksesuar) önerileri
            y += 14
            c.text((70, y), "Makyaj ve takı" if m.get("makyaj") else "Aksesuar", font=fb["h"], fill=KAHVE)
            y += 46
            satirlar = ([f"{b['bolum']}: " + ", ".join(r["ad"] for r in b["renkler"]) for b in m["makyaj"]]
                        + [f"Metal: {m['metal']}", "Taşlar: " + ", ".join(t["ad"] for t in m["taslar"])]
                        if m.get("makyaj") else [f"Metal: {m['metal']}"] + m["aksesuar"])
            for satir in satirlar:
                c.text((70, y), "•  " + satir, font=fb["k"], fill=METIN)
                y += 28
        y += 20
        c.text((70, y), "Kombin önerileri", font=fb["h"], fill=KAHVE)
        y += 50
        for k in kisi["kombinler"]:
            if y > RH - 260:
                break
            c.rounded_rectangle((70, y, RW - 70, y + 200), radius=16, outline=CIZGI, width=2)
            foto = kombin_foto_oku(k)
            if foto is not None:
                foto_yerlestir(s, foto, (84, y + 14, 214, y + 186), kapla=True, yaricap=12, ust_pay=0.1)
            c.text((240, y + 20), k["baslik"], font=fb["e"], fill=METIN)
            for j, p in enumerate(k["parcalar"]):
                c.ellipse((240, y + 66 + j * 34, 262, y + 88 + j * 34), fill=hex_rgb(p["hex"]), outline=CIZGI)
                c.text((276, y + 62 + j * 34), p["metin"], font=fb["k"], fill=METIN)
            if k.get("renk_uyumu") is not None:
                c.text((240, y + 166), f"Renk uyumu %{k['renk_uyumu']}", font=fb["k"], fill=YUMUSAK)
            y += 216
        c.text((70, RH - 80), "Stil Analiz · Görüntü işleme: OpenCV + MediaPipe · Kombin fotoğrafları: Unsplash",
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



# =====================================================================
# Yardımcılar: dosyadan seçme, en net kare, ekran ölçeği
# =====================================================================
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


def haberleri_yukle(uyg):
    """Moda haber başlıklarını arka planda bir kez yükler (internet yavaşsa ekran donmaz)."""
    if uyg.haber["durum"] != "bekliyor":
        return
    uyg.haber["durum"] = "yukleniyor"

    def yukle():
        sonuc = kesfet.haber_basliklari()
        uyg.haber.update(liste=sonuc["haberler"], hata=sonuc["hata"], durum="hazir" if sonuc["haberler"] else "hata")
    threading.Thread(target=yukle, daemon=True).start()


def trend_ayrintisi(uyg, kimlik):
    """Trend kartının ayrıntısını açar/kapatır; ilk açılışta analiz çizimini hazırlar."""
    if kimlik in uyg.acik_trend:
        uyg.acik_trend.discard(kimlik)
        return
    t = next(x for x in kesfet.TRENDLER["trendler"] if x["kimlik"] == kimlik)
    if kimlik not in uyg.trend_cizimleri:
        img = cv2.imdecode(np.fromfile(str(kesfet.FOTO_KLASORU / t["foto"]), np.uint8), cv2.IMREAD_COLOR)
        uyg.trend_cizimleri[kimlik] = kesfet.trend_fotografi_analizi(img, cizim_dondur=True)["cizim"]
    uyg.acik_trend.add(kimlik)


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
            uyg.kamera_var = True
            uyg.kamera_durumu = "Kamera bağlantısı hazır"
        else:
            uyg.kamera_durumu = "Kamera bulunamadı (galeriden fotoğraf seçebilirsin)"

    threading.Thread(target=kamera_ac, daemon=True).start()
    canli = None                       # canlı önizleme için VIDEO modunda bulucu
    olcek = ekran_olcegi()
    # WINDOW_NORMAL: pencere büyütülünce görüntüyü biz pencere boyutunda çiziyoruz (gri boşluk kalmaz)
    cv2.namedWindow(PENCERE, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
    cv2.resizeWindow(PENCERE, int(W * olcek), int(H * olcek))
    yerlesim = {"ox": 0, "oy": 0, "s": (olcek, olcek)}
    fare = {"bas": None, "son": None, "surukle": False, "tik": None, "kaydir": 0.0}

    def uygulama_xy(x, y):
        return (x - yerlesim["ox"]) / yerlesim["s"][0], (y - yerlesim["oy"]) / yerlesim["s"][1]

    def fare_olayi(olay, x, y, bayrak, _):
        # Telefon gibi: dokun = tıkla, basılı tutup sürükle = kaydır; fare tekerleği de kaydırır
        if olay == cv2.EVENT_LBUTTONDOWN:
            fare.update(bas=(x, y), son=(x, y), surukle=False)
        elif olay == cv2.EVENT_MOUSEMOVE and fare["bas"] and (bayrak & cv2.EVENT_FLAG_LBUTTON):
            if abs(y - fare["bas"][1]) > 10:
                fare["surukle"] = True
            if fare["surukle"]:
                fare["kaydir"] -= (y - fare["son"][1]) / yerlesim["s"][1]
            fare["son"] = (x, y)
        elif olay == cv2.EVENT_LBUTTONUP:
            if fare["bas"] and not fare["surukle"]:
                fare["tik"] = uygulama_xy(x, y)
            fare["bas"] = None
        elif olay == cv2.EVENT_MOUSEWHEEL:
            fare["kaydir"] += -90 if cv2.getMouseWheelDelta(bayrak) > 0 else 90

    cv2.setMouseCallback(PENCERE, fare_olayi)
    son_zaman = 0
    sonuc_kutusu = {}

    while True:
        onizleme = None
        if kamera["nesne"] is not None and uyg.ekran == "kamera":
            ok, ham = kamera["nesne"].read()
            if ok:
                ham = cv2.flip(ham, 1)                     # ayna görüntüsü (telefon ön kamerası gibi)
                kucuk = cv2.resize(ham, (480, int(ham.shape[0] * 480 / ham.shape[1])))
                try:
                    if canli is None:
                        canli = Bulucu("video")
                    son_zaman = max(son_zaman + 1, int(time.monotonic() * 1000))
                    kisiler = (canli.yuzler(kucuk, son_zaman) if uyg.aktif_alan == "yuz"
                               else canli.kisiler(kucuk, son_zaman))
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
                            alan = uyg.cekim[0]
                            uyg.fotolar[alan] = en_net(uyg.toplanan)
                            uyg.cekim, uyg.toplanan = None, []
                            eksik = [a for a in uyg.gerekli_alanlar() if a not in uyg.fotolar]
                            if eksik:
                                uyg.aktif_alan = eksik[0]
                                uyg.bildir(f"Çekildi! Sırada: {ALANLAR[eksik[0]][0].lower()} fotoğrafı")
                            else:
                                uyg.bildir("Fotoğraflar hazır — Analizi Başlat'a dokun")
                onizleme = onizleme_hazirla(ham, uyg.kisiler, uyg.secim, sayac)

        if uyg.is_parcacigi is not None and not uyg.is_parcacigi.is_alive():
            if "sonuc" in sonuc_kutusu:
                uyg.sonuclar, uyg.aktif, uyg.kaydir = sonuc_kutusu.pop("sonuc"), 0, 0
                uyg.ekran = "sonuc"
            else:
                uyg.bildir("Analiz hatası: " + str(sonuc_kutusu.pop("hata", ""))[:50], 6)
            uyg.is_parcacigi = None

        if fare["kaydir"] and uyg.ekran in ("sonuc", "kesfet"):
            uyg.kaydir += fare["kaydir"]
        fare["kaydir"] = 0.0

        ekran = uyg.ciz(onizleme)
        try:
            _, _, ww, wh = cv2.getWindowImageRect(PENCERE)
        except cv2.error:
            ww, wh = -1, -1
        if ww < 50 or wh < 50:
            ww, wh = int(W * olcek), int(H * olcek)
        goruntu, yerlesim["ox"], yerlesim["oy"], yerlesim["s"] = pencereye_yerlestir(ekran, ww, wh)
        cv2.imshow(PENCERE, goruntu)
        tus = cv2.waitKey(15) & 0xFF
        if tus in (ord("q"), 27) or cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            break
        eylem = None
        if tus == 32 and uyg.ekran == "kamera":           # Boşluk tuşu = deklanşör
            eylem = ("cek",)
        elif fare["tik"] is not None:
            eylem = uyg.tikla(*fare["tik"])
            fare["tik"] = None
        if not eylem:
            continue
        tur = eylem[0]
        if tur == "git":
            if eylem[1] == "sonuc" and not uyg.sonuclar:
                uyg.bildir("Önce fotoğraf çekip analiz yap")
            else:
                if uyg.ekran != eylem[1]:
                    uyg.kaydir = 0
                uyg.ekran = eylem[1]
                if eylem[1] == "kesfet":
                    haberleri_yukle(uyg)
        elif tur == "cinsiyet":
            uyg.cinsiyet = eylem[1]
        elif tur == "boy_kaydir":
            x1, x2 = eylem[1], eylem[2]
            en_az, en_cok = Uygulama.BOY_ARALIGI
            oran = min(max((uyg.son_tik[0] - x1) / (x2 - x1), 0), 1)
            uyg.boy = int(round(en_az + oran * (en_cok - en_az)))
        elif tur == "boy_adim":
            en_az, en_cok = Uygulama.BOY_ARALIGI
            uyg.boy = min(max((uyg.boy or 165) + eylem[1], en_az), en_cok)
        elif tur == "kisi_cinsiyet":
            kisi = uyg.sonuclar[uyg.aktif]
            onerileri_hazirla(kisi, eylem[1], kisi.get("boy") or uyg.boy)
        elif tur == "kfiltre":
            uyg.kesfet_filtre = eylem[1]
        elif tur == "ksekme":
            uyg.kesfet_sekme, uyg.kaydir = eylem[1], 0
        elif tur == "uyarla":
            uyg.acik_uyarla.symmetric_difference_update({eylem[1]})
        elif tur == "trend":
            trend_ayrintisi(uyg, eylem[1])
        elif tur == "modul":
            uyg.acik_modul.symmetric_difference_update({eylem[1]})
        elif tur == "haber":
            import webbrowser
            webbrowser.open(eylem[1])
        elif tur == "mod":
            uyg.mod, uyg.fotolar, uyg.ekran, uyg.kaydir = eylem[1], {}, "kamera", 0
            uyg.aktif_alan = uyg.gerekli_alanlar()[0]
        elif tur == "kisi":
            uyg.secim = eylem[1]
        elif tur == "alan":
            uyg.aktif_alan = eylem[1]
        elif tur == "cek":
            if kamera["nesne"] is None:
                uyg.bildir("Kamera yok — galeri düğmesiyle fotoğraf seç")
            elif uyg.cekim is None and not uyg.calisiyor():
                uyg.cekim, uyg.toplanan = (uyg.aktif_alan, time.time() + 3), []
        elif tur == "dosya":
            foto = dosyadan_sec()
            if foto is not None:
                uyg.fotolar[uyg.aktif_alan] = foto
                eksik = [a for a in uyg.gerekli_alanlar() if a not in uyg.fotolar]
                if eksik:
                    uyg.aktif_alan = eksik[0]
        elif tur == "analiz" and all(a in uyg.fotolar for a in uyg.gerekli_alanlar()) and not uyg.calisiyor():
            fotolar = {a: uyg.fotolar[a] for a in uyg.gerekli_alanlar()}

            def calis(fotolar=fotolar, mod=uyg.mod, secim=uyg.secim, cinsiyet=uyg.cinsiyet, boy=uyg.boy):
                try:
                    sonuc_kutusu["sonuc"] = analiz_et(fotolar, mod, secim, uyg.ilerleme, cinsiyet, boy)
                except Exception as hata:
                    import traceback
                    traceback.print_exc()
                    sonuc_kutusu["hata"] = hata

            uyg.is_parcacigi = threading.Thread(target=calis, daemon=True)
            uyg.is_parcacigi.start()
        elif tur == "aktif":
            uyg.aktif, uyg.kaydir = eylem[1], 0
        elif tur == "kaydet":
            adet = kombinleri_kaydet(uyg)
            uyg.bildir("Sonuç kaydedildi (canli_kayitlar klasörü)" if adet else "Kaydedilecek sonuç yok")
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

    def kaydet(ad, goruntu):
        cv2.imwrite(str(cikti / f"{ad}.png"), goruntu)

    uyg = Uygulama()
    uyg.kamera_var, uyg.kamera_durumu = True, "Kamera bağlantısı hazır"
    for ekran in ("giris", "secim"):
        uyg.ekran = ekran
        kaydet(ekran, uyg.ciz())

    # 1) Tek kişi, tam analiz
    uyg.ekran, uyg.mod = "kamera", "tam"
    bulucu = Bulucu("image")
    vucut = oku("vucut_3.jpg")
    uyg.kisiler = bulucu.kisiler(vucut)
    kaydet("kamera_bos", uyg.ciz(onizleme_hazirla(vucut, uyg.kisiler, 0)))
    uyg.fotolar = {"vucut": vucut}
    uyg.aktif_alan = "yuz"
    yuz = oku("yuz_2.jpg")
    kaydet("kamera_bir_foto", uyg.ciz(onizleme_hazirla(yuz, bulucu.yuzler(yuz), 0, geri_sayim=2)))
    uyg.fotolar["yuz"] = yuz
    t = time.time()
    uyg.sonuclar = analiz_et(uyg.fotolar, "tam", 0, uyg.ilerleme)
    rapor.append(f"Tek kişi tam analiz: {time.time() - t:.1f} sn")
    for k in uyg.sonuclar:
        rapor.append(f"  {k['ad']}: vücut={k['vucut']['tip'] if k['vucut'] else k['hata']} "
                     f"renk={k['renk']['mevsim'] if k['renk'] else '-'} kombin={len(k['kombinler'])} "
                     f"kombin_fotolari={sum(kombin_foto_oku(x) is not None for x in k['kombinler'])} "
                     f"vucut_cizim={k.get('vucut_cizim') is not None} renk_cizim={k.get('renk_cizim') is not None}")
    uyg.ekran = "sonuc"
    for i, kay in enumerate((0, 700, 1400, 99999)):
        uyg.kaydir = kay
        kaydet(f"sonuc_tek_{i}", uyg.ciz())
    rapor.append(f"  Öneriler sayfası boyu: {uyg.icerik_boyu} px (kaydırılabilir)")
    rapor.append(f"  Kaydedilen sonuç: {kombinleri_kaydet(uyg)}")
    yol = rapor_olustur(uyg, ac=False)
    rapor.append(f"  PDF: {yol.name if yol else 'YOK'}")

    # Pencere büyütülünce (tam ekran) gri boşluk yerine telefon görünümü
    uyg.kaydir = 0
    for ww, wh in ((540, 800), (1832, 906), (1280, 700)):
        g, ox, oy, s = pencereye_yerlestir(uyg.ciz(), ww, wh)
        gri = int(np.sum(np.all(np.abs(g.astype(int) - 64) < 3, axis=2)))
        rapor.append(f"Pencere {ww}x{wh}: görüntü {g.shape[1]}x{g.shape[0]}, ölçek {s[0]:.2f}, gri piksel {gri}")
        kaydet(f"pencere_{ww}x{wh}", g)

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
    uyg.ekran, uyg.fotolar, uyg.aktif_alan = "kamera", {"vucut": iki, "yuz": iki_yuz}, "vucut"
    uyg.kisiler = bulucu.kisiler(iki)
    rapor.append(f"İki kişilik fotoğrafta bulunan: {[k['ad'] for k in uyg.kisiler]}")
    rapor.append(f"İki kişilik yüz fotoğrafında bulunan: {[k['ad'] for k in bulucu.yuzler(iki_yuz)]}")
    uyg.secim = "hepsi"
    kaydet("kamera_iki", uyg.ciz(onizleme_hazirla(iki, uyg.kisiler, "hepsi")))
    uyg.sonuclar = analiz_et(uyg.fotolar, "tam", "hepsi", uyg.ilerleme)
    for k in uyg.sonuclar:
        rapor.append(f"  {k['ad']}: vücut={k['vucut']['tip'] if k['vucut'] else k['hata']} "
                     f"renk={k['renk']['mevsim'] if k['renk'] else k['hata']} kombin={len(k['kombinler'])}")
    uyg.ekran, uyg.aktif, uyg.kaydir = "sonuc", 1 if len(uyg.sonuclar) > 1 else 0, 0
    kaydet("sonuc_iki", uyg.ciz())

    # 3) Analiz sürerken bekleme ekranı
    uyg.ekran = "kamera"
    uyg.is_parcacigi = threading.Thread(target=time.sleep, args=(1,))
    uyg.is_parcacigi.start()
    uyg.ilerleme["adim"] = "Kişi 1: vücut ölçülüyor"
    kaydet("bekleme", uyg.ciz(onizleme_hazirla(iki, uyg.kisiler, "hepsi")))
    uyg.is_parcacigi.join()
    uyg.is_parcacigi = None

    # 4) Yalnızca renk ve yalnızca vücut modları
    for mod, fotolar in (("renk", {"yuz": oku("yuz_5.jpg")}), ("vucut", {"vucut": oku("vucut_1.jpg")})):
        uyg.mod, uyg.fotolar = mod, fotolar
        uyg.sonuclar, uyg.aktif, uyg.kaydir = analiz_et(fotolar, mod, 0, uyg.ilerleme), 0, 0
        uyg.ekran = "sonuc"
        kaydet(f"sonuc_{mod}", uyg.ciz())
        uyg.kaydir = 99999
        kaydet(f"sonuc_{mod}_alt", uyg.ciz())
        k = uyg.sonuclar[0]
        rapor.append(f"Mod {mod}: vücut={k['vucut']['tip'] if k['vucut'] else '-'} "
                     f"renk={k['renk']['mevsim'] if k['renk'] else '-'} kombin={len(k['kombinler'])} hata={k['hata']}")
    # 5) Profil: cinsiyet ve boy seçimi
    uyg.ekran, uyg.cinsiyet, uyg.boy = "secim", "erkek", 178
    kaydet("secim_profil", uyg.ciz())
    uyg.sonuclar = analiz_et({"vucut": oku("vucut_3.jpg"), "yuz": oku("yuz_2.jpg")}, "tam", 0, uyg.ilerleme, "erkek", 178)
    k = uyg.sonuclar[0]
    rapor.append(f"Erkek + 178 cm: tip={gorunen_ad(k['vucut']['tip'], 'erkek')} boy_grubu={k['boy_bilgisi']['boy_grubu']} "
                 f"erkek_kombin_fotolari={all('erkek_' in x['foto'] for x in k['kombinler'])}")
    uyg.ekran, uyg.aktif, uyg.kaydir = "sonuc", 0, 0
    kaydet("sonuc_erkek_0", uyg.ciz())
    uyg.kaydir = 900
    kaydet("sonuc_erkek_1", uyg.ciz())
    onerileri_hazirla(k, "kadin", 178)                  # sonuç ekranında kişi için cinsiyet değiştirme
    rapor.append(f"Kişi cinsiyeti kadına çevrilince kombin={len(k['kombinler'])} "
                 f"kadın_fotoları={all('erkek_' not in x['foto'] for x in k['kombinler'])} boy_grubu={k['boy_bilgisi']['boy_grubu']}")

    # 6) Keşfet: trendler, haberler, mevsimine uyarla, ayrıntı ve rehber modülleri
    uyg.cinsiyet = None
    t0 = time.time()
    h = kesfet.haber_basliklari()
    uyg.haber.update(liste=h["haberler"], hata=h["hata"], durum="hazir" if h["haberler"] else "hata")
    rapor.append(f"Haber başlıkları: {len(h['haberler'])} adet ({time.time() - t0:.1f} sn) hata={h['hata']}")
    uyg.ekran, uyg.kaydir = "kesfet", 0
    kaydet("kesfet_0", uyg.ciz())
    rapor.append(f"Keşfet: {len(uyg.kesfet_veri['trendler'])} trend, {len(uyg.kesfet_veri['arsiv'])} sezon, sayfa boyu {uyg.icerik_boyu} px")
    uyg.acik_uyarla.add("derin-kirmizi")
    trend_ayrintisi(uyg, "derin-kirmizi")
    uyg.kaydir = 560
    kaydet("kesfet_1_uyarla", uyg.ciz())
    uyg.kaydir = 1150
    kaydet("kesfet_2_ayrinti", uyg.ciz())
    uyg.kesfet_filtre = "erkek"
    uyg.acik_modul.add("sakal-yuz-dengesi")
    uyg.kaydir = 0
    kaydet("kesfet_3_erkek", uyg.ciz())
    uyg.kesfet_sekme, uyg.kaydir = "rehber", 0
    kaydet("kesfet_4_rehber", uyg.ciz())
    uyg.kesfet_filtre = "kadin"
    onerileri_hazirla(uyg.sonuclar[0], "kadin", 165)
    kaydet("kesfet_5_rehber_kadin", uyg.ciz())
    uyg.acik_modul.add("makyaj-ailesi")        # açık modülde her kuralın yanında örnek fotoğraf
    uyg._onbellek, uyg.kaydir = None, 700
    kaydet("kesfet_6_rehber_fotolu", uyg.ciz())
    m = uyg.sonuclar[0]["makyaj_taki"]
    rapor.append(f"Makyaj/takı (kadın, {m['mevsim']}): bölümler={[b['bolum'] for b in m['makyaj']]} metal={m['metal']} not={len(m['notlar'])}")
    uyg.kesfet_sekme = "trendler"
    uyg.kesfet_filtre = "kadin"
    rapor.append(f"Kadın filtresinde trend cinsiyetleri: {sorted({t['cinsiyet'] for t in kesfet.trendler('kadin')['trendler']})}")
    uyg.ekran, uyg.kaydir = "sonuc", 1300
    kaydet("sonuc_makyaj", uyg.ciz())
    rapor.append(f"Keşfet erkek filtresi: sayfa boyu {uyg.icerik_boyu} px")
    (cikti / "sonuc.txt").write_text("\n".join(rapor), encoding="utf-8")
    print("\n".join(rapor))


if __name__ == "__main__":
    if "--test" in sys.argv:
        test_modu()
    else:
        main()
