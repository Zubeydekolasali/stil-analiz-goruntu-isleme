# canli_demo.py - Kamera ile CANLI görüntü işleme laboratuvarı
"""
Stil Analiz projesinin görüntü işleme adımlarını bilgisayar kamerasıyla canlı gösterir.

Çalıştırma: masaüstündeki "Canli Kamera Demo" dosyasına çift tıkla
           (ya da Anaconda Prompt: conda activate stilanaliz  ->  python canli_demo.py)

Kullanım: Sağdaki paneldeki adımlara ve butonlara FAREYLE tıkla.
Klavye kısayolları (pencere seçiliyken): 1-6 adımlar · S fotoğraf çek · K kayıtlar · Q çıkış

İki ayrı hat çalışır:
  • Canlı önizleme : küçültülmüş karede hızlı takip (MediaPipe VIDEO modu), ekrana çizim
  • Tam analiz     : "Fotoğraf çek" ile 3 sn geri sayım, 5 tam çözünürlüklü kare,
                     arka planda (pencere donmadan) analiz, çoğunluk oyu + güven skoru,
                     sonuçlar canli_kayitlar klasörüne ve gecmis.json dosyasına kaydedilir.
"""
import json
import os
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import analiz_hatti as AH
import body
import renk as R
from oneri_motoru import VERI, gerekceli_kurallar
from preprocess import boyutlandir, gri_dunya_beyaz_dengesi, gurultu_azalt, on_isle
from skin import _ten_tonu

KLASOR = Path(__file__).parent
KAYIT_KLASORU = KLASOR / "canli_kayitlar"
KAMERA_NO = 0
GORUNTU_GENISLIGI = 1120          # ekrandaki önizleme genişliği
TAKIP_GENISLIGI = 640             # canlı takip bu genişlikte yapılır (hız için)
PANEL_GENISLIGI = 440
KENAR = 24

# ---------------- Renkler (RGB) ----------------
FILDISI = (250, 246, 239)
KART = (243, 236, 226)
CIZGI = (226, 214, 199)
KUM = (214, 201, 186)
BORDO = (94, 34, 30)
BORDO_ACIK = (128, 62, 52)
METIN = (46, 26, 18)
YUMUSAK = (128, 108, 96)
KARAMEL = (196, 128, 74)

ADIMLAR = [
    ("1", "Orijinal görüntü", "Kalite kontrolü"),
    ("2", "Ön işleme", "Beyaz dengesi + Gauss"),
    ("3", "Segmentasyon", "Maske → silüet"),
    ("4", "Vücut analizi", "Oranlar + güven"),
    ("5", "Renk analizi", "Maskeli ten ölçümü"),
    ("6", "Kenar tespiti", "Canny"),
]


# =====================================================================
# Yazı tipleri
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
F_LOGO = _font(SERIF, 25)
F_ALT = _font(DUZ, 13)
F_ETIKET = _font(KALIN, 11)
F_ADIM = _font(KALIN, 15)
F_ADIM_ACIK = _font(DUZ, 12)
F_KART_ETIKET = _font(DUZ, 13)
F_KART_DEGER = _font(KALIN, 16)
F_BUTON = _font(KALIN, 13)
F_BUYUK = _font(SERIF, 96)
F_HAP = _font(KALIN, 14)


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def _kisalt(ciz, metin, font, genislik):
    metin = str(metin)
    while metin and ciz.textlength(metin, font=font) > genislik:
        metin = metin[:-2] + "…" if len(metin) > 2 else ""
    return metin


# =====================================================================
# Önizleme üstü çizimler (PIL ile Türkçe karakterli)
# =====================================================================
def hap_yaz(bgr, isler):
    """isler: [(x, y, metin), ...] yarı saydam koyu hap etiketler."""
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    katman = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    c = ImageDraw.Draw(katman)
    for x, y, metin in isler:
        w = c.textlength(metin, font=F_HAP)
        c.rounded_rectangle((x, y, x + w + 24, y + 30), radius=15, fill=(46, 26, 18, 190))
        c.text((x + 12, y + 6), metin, font=F_HAP, fill=FILDISI)
    return cv2.cvtColor(np.array(Image.alpha_composite(pil, katman).convert("RGB")), cv2.COLOR_RGB2BGR)


def geri_sayim_ciz(bgr, sayi):
    h, w = bgr.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    katman = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    c = ImageDraw.Draw(katman)
    r = 90
    c.ellipse((w // 2 - r, h // 2 - r, w // 2 + r, h // 2 + r), fill=(250, 246, 239, 215), outline=BORDO, width=4)
    metin = str(sayi)
    tw = c.textlength(metin, font=F_BUYUK)
    c.text((w // 2 - tw / 2, h // 2 - 62), metin, font=F_BUYUK, fill=BORDO)
    sw = c.textlength("Sabit dur…", font=F_HAP)
    c.text((w // 2 - sw / 2, h // 2 + r + 14), "Sabit dur…", font=F_HAP, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(Image.alpha_composite(pil, katman).convert("RGB")), cv2.COLOR_RGB2BGR)


def bildirim_ciz(bgr, metin):
    h, w = bgr.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    c = ImageDraw.Draw(pil)
    tw = c.textlength(metin, font=F_HAP)
    x1, y1 = w / 2 - tw / 2 - 20, h - 64
    c.rounded_rectangle((x1, y1, x1 + tw + 40, y1 + 38), radius=19, fill=FILDISI, outline=BORDO, width=2)
    c.text((x1 + 20, y1 + 9), metin, font=F_HAP, fill=BORDO)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# =====================================================================
# MediaPipe (canlı önizleme hattı: VIDEO modu)
# =====================================================================
_poz_bulucu = None
_yuz_bulucu = None


def _mp_goruntu(bgr):
    import mediapipe as mp
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def poz_tespit(kucuk, zaman_ms):
    global _poz_bulucu
    import mediapipe as mp
    if _poz_bulucu is None:
        _poz_bulucu = mp.tasks.vision.PoseLandmarker.create_from_options(mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=body.MODEL_YOLU),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1, output_segmentation_masks=True))
    sonuc = _poz_bulucu.detect_for_video(_mp_goruntu(kucuk), zaman_ms)
    if not sonuc.pose_landmarks:
        return None, None
    maske = np.squeeze(sonuc.segmentation_masks[0].numpy_view()) if sonuc.segmentation_masks else None
    return sonuc.pose_landmarks[0], maske


def yuz_tespit(kucuk, zaman_ms, hedef_boyut):
    global _yuz_bulucu
    import mediapipe as mp
    if _yuz_bulucu is None:
        _yuz_bulucu = mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=R.MODEL_YOLU),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1))
    sonuc = _yuz_bulucu.detect_for_video(_mp_goruntu(kucuk), zaman_ms)
    if not sonuc.face_landmarks:
        return None
    w, h = hedef_boyut
    return np.array([[n.x * w, n.y * h] for n in sonuc.face_landmarks[0]], dtype=np.float32)


# =====================================================================
# Adımlar: her biri (görsel, sol_kart, sag_kart, palet, ipucu) döndürür
# kart = [(etiket, değer), ...]
# =====================================================================
class Canli:
    """Canlı önizlemede kareler arası taşınan bilgiler."""
    govde = AH.GovdeOrtalayici(15)
    ten = deque(maxlen=12)
    kalite = None


def kalite_karti(kalite, ek=None):
    kart = []
    if ek is not None:
        kart.append(("Güven skoru", ek))
    kart += [("Işık", f"%{kalite['isik'] * 100:.0f}"),
             ("Netlik", f"%{kalite['netlik'] * 100:.0f}"),
             ("Arka plan", f"%{kalite['arka_plan'] * 100:.0f}")]
    return kart[:3]


def adim_orijinal(kare, kamera_boyutu):
    k = Canli.kalite
    sol = [("Kamera", f"{kamera_boyutu[0]} × {kamera_boyutu[1]}"),
           ("Önizleme", f"{kare.shape[1]} × {kare.shape[0]}"),
           ("Genel kalite", f"%{k['genel'] * 100:.0f}")]
    ipucu = " · ".join(k["uyarilar"]) if k["uyarilar"] else "Işık ve netlik analize uygun."
    return kare, sol, kalite_karti(k), [], ipucu


def adim_onisleme(kare):
    islenmis = gurultu_azalt(gri_dunya_beyaz_dengesi(kare))
    h, w = kare.shape[:2]
    birlesik = kare.copy()
    birlesik[:, w // 2:] = islenmis[:, w // 2:]
    cv2.line(birlesik, (w // 2, 0), (w // 2, h), (239, 246, 250), 2)
    birlesik = hap_yaz(birlesik, [(16, 16, "Önce"), (w // 2 + 16, 16, "Sonra · Gray World + Gauss 3×3")])
    once, sonra = kare.reshape(-1, 3).mean(0), islenmis.reshape(-1, 3).mean(0)
    sol = [("B · G · R önce", " · ".join(f"{v:.0f}" for v in once)),
           ("B · G · R sonra", " · ".join(f"{v:.0f}" for v in sonra)),
           ("Kanal farkı", f"{np.ptp(once):.0f} → {np.ptp(sonra):.0f}")]
    return birlesik, sol, kalite_karti(Canli.kalite), [], "Renk sapması giderilir, gürültü azaltılır."


def _izgara(resimler, basliklar, w, h):
    hw, hh = w // 2, h // 2
    parcalar = [cv2.resize(cv2.cvtColor(i, cv2.COLOR_GRAY2BGR) if i.ndim == 2 else i, (hw, hh)) for i in resimler]
    izgara = np.vstack([np.hstack(parcalar[:2]), np.hstack(parcalar[2:])])
    cv2.line(izgara, (hw, 0), (hw, h), (239, 246, 250), 2)
    cv2.line(izgara, (0, hh), (w, hh), (239, 246, 250), 2)
    yer = [(12, 12), (hw + 12, 12), (12, hh + 12), (hw + 12, hh + 12)]
    return hap_yaz(izgara, [(x, y, b) for (x, y), b in zip(yer, basliklar)])


def adim_segmentasyon(kare, maske):
    h, w = kare.shape[:2]
    if maske is None:
        return kare, [("Durum", "Kişi bulunamadı")], kalite_karti(Canli.kalite), [], "Kadraja gir."
    maske = cv2.resize(maske, (w, h))
    olasilik = (maske * 255).astype(np.uint8)
    esikli = (maske > 0.5).astype(np.uint8) * 255
    ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    morf = cv2.morphologyEx(cv2.morphologyEx(esikli, cv2.MORPH_OPEN, ck), cv2.MORPH_CLOSE, ck)
    siluet, kontur = body._siluet_maskesi(maske)
    son = kare.copy()
    if siluet is not None:
        son[siluet > 0] = (son[siluet > 0] * 0.55 + np.array([30, 34, 94]) * 0.45).astype(np.uint8)
        cv2.drawContours(son, [kontur], -1, (239, 246, 250), 2)
    gorsel = _izgara([olasilik, esikli, morf, son], ["1 · Olasılık", "2 · Eşik > 0,5", "3 · Açma + kapama", "4 · Silüet"], w, h)
    oran = (siluet > 0).mean() * 100 if siluet is not None else 0
    sol = [("Silüet alanı", f"%{oran:.1f}"), ("Yapı elemanı", "Elips 7×7"),
           ("Gürültü azalması", f"{int((esikli > 0).sum() - (morf > 0).sum()):+d} px")]
    return gorsel, sol, kalite_karti(Canli.kalite), [], "Olasılık maskesi eşiklenir ve temizlenir."


def adim_vucut(kare, noktalar, maske):
    h, w = kare.shape[:2]
    bos_sag = kalite_karti(Canli.kalite)
    if noktalar is None or maske is None:
        Canli.govde.sifirla()
        return kare, [("Durum", "Kişi yok")], bos_sag, [], "Tam boy görünecek kadar uzaklaş."

    def p(i):
        return np.array([noktalar[i].x * w, noktalar[i].y * h])

    gerekli = (body.SOL_OMUZ, body.SAG_OMUZ, body.SOL_KALCA, body.SAG_KALCA)
    if not all(noktalar[i].visibility is None or noktalar[i].visibility > 0.5 for i in gerekli):
        return kare, [("Durum", "Omuz/kalça görünmüyor")], bos_sag, [], "Kalçaların da kadraja girsin."

    maske = cv2.resize(maske, (w, h))
    siluet, kontur = body._siluet_maskesi(maske)
    if siluet is None:
        return kare, [("Durum", "Silüet yok")], bos_sag, [], "Sade bir arka plan önünde dur."

    # Eğim düzeltme: omuz çizgisi yatay olacak şekilde döndür
    duz, M, egim = AH.egim_duzelt(siluet, p(body.SOL_OMUZ), p(body.SAG_OMUZ))
    so, sa = AH.noktayi_donustur(M, p(body.SOL_OMUZ)), AH.noktayi_donustur(M, p(body.SAG_OMUZ))
    ko, ka = AH.noktayi_donustur(M, p(body.SOL_KALCA)), AH.noktayi_donustur(M, p(body.SAG_KALCA))
    omuz_orta, kalca_orta = (so + sa) / 2, (ko + ka) / 2
    govde = kalca_orta[1] - omuz_orta[1]
    if govde < 30:
        return kare, [("Durum", "Çok uzaktasın")], bos_sag, [], "Biraz yaklaş."
    mx = int(np.clip((omuz_orta[0] + kalca_orta[0]) / 2, 0, w - 1))
    omuz = body._bant_olc(duz, omuz_orta[1] + 0.02 * govde, omuz_orta[1] + 0.12 * govde, mx, "max")
    bel = body._bant_olc(duz, omuz_orta[1] + 0.50 * govde, omuz_orta[1] + 0.90 * govde, mx, "min")
    kalca = body._bant_olc(duz, kalca_orta[1] - 0.05 * govde, kalca_orta[1] + 0.25 * govde, mx, "max")

    cizim = kare.copy()
    cizim[siluet > 0] = (cizim[siluet > 0] * 0.62 + np.array([30, 34, 94]) * 0.38).astype(np.uint8)
    cv2.drawContours(cizim, [kontur], -1, (239, 246, 250), 2)
    if not (omuz and bel and kalca):
        return cizim, [("Durum", "Ölçülemedi")], bos_sag, [], "Kollarını gövdeden biraz ayır."

    Canli.govde.ekle(omuz[0], bel[0], kalca[0], egim)
    Mi = cv2.invertAffineTransform(M)
    hap = []
    for (g, x1, x2, y), ad in [(omuz, "Omuz"), (bel, "Bel"), (kalca, "Kalça")]:
        a = (Mi @ np.array([x1, y, 1.0])).astype(int)
        b = (Mi @ np.array([x2, y, 1.0])).astype(int)
        cv2.line(cizim, tuple(a), tuple(b), (74, 128, 196), 3, cv2.LINE_AA)
        hap.append((int(b[0]) + 10, int(b[1]) - 15, ad))
    cizim = hap_yaz(cizim, hap)

    s = Canli.govde.sonuc()
    mesafe = govde / h
    if s is None:
        return cizim, [("Durum", "Ölçülüyor…")], bos_sag, [], "Birkaç saniye sabit dur."
    sol = [("Vücut tipi", s["tip"]), ("Omuz/kalça · Bel/kalça", f"{s['omuz_kalca']:.2f} · {s['bel_kalca']:.2f}"),
           ("Eğim · Kare", f"{egim:+.0f}° · {s['kare']}/15")]
    g = s["guven"] * (0.6 + 0.4 * Canli.kalite["genel"])
    sag = kalite_karti(Canli.kalite, f"%{g * 100:.0f} {AH.guven_etiketi(g)}")
    if mesafe > 0.42:
        ipucu = "Çok yakınsın, bir adım geri git."
    elif abs(egim) > 6:
        ipucu = "Omuzların eğik; dik dur (eğim düzeltildi)."
    elif AH.guven_etiketi(g) == "Belirsiz":
        ipucu = "Sonuç sınırda: dar kıyafet giy, kollarını ayır."
    else:
        ipucu = "Ölçüm kararlı. Fotoğraf çekip kaydedebilirsin."
    return cizim, sol, sag, [], ipucu


def adim_renk(kare, nk):
    bos_sag = kalite_karti(Canli.kalite)
    if nk is None:
        Canli.ten.clear()
        return kare, [("Durum", "Yüz yok")], bos_sag, [], "Kameraya yaklaş ve önden bak."
    maske = AH.yuz_cilt_maskesi(kare.shape, nk)
    sac_L = AH.sac_parlakligi(kare, nk)
    olcum = AH.ten_olc(kare, maske, sac_L)
    cizim = kare.copy()
    alan = maske > 0
    cizim[alan] = (cizim[alan] * 0.55 + np.array([74, 128, 196]) * 0.45).astype(np.uint8)
    cv2.polylines(cizim, [nk[AH.YUZ_OVALI].astype(np.int32)], True, (239, 246, 250), 2, cv2.LINE_AA)
    if olcum is None:
        return cizim, [("Durum", "Cilt alanı az")], bos_sag, [], "Yüzün kadrajın büyük kısmını kaplasın."

    Canli.ten.append(olcum)
    L = float(np.median([o["L"] for o in Canli.ten]))
    b = float(np.median([o["b"] for o in Canli.ten]))
    aci = float(np.median([o["aci"] for o in Canli.ten]))
    ita = float(np.degrees(np.arctan2(L - 50, b)))
    alt_ton = AH._alt_ton_sinifi(aci)
    kontrast = olcum["kontrast"][0] if olcum["kontrast"] else "Orta"
    mevsim = R.mevsim_belirle(alt_ton, ita, kontrast)
    kararlilik = 1 - min(np.std([o["aci"] for o in Canli.ten]) / 6, 1)
    g = float(np.median([o["guven"] for o in Canli.ten])) * (0.5 + 0.5 * kararlilik) * (0.6 + 0.4 * Canli.kalite["genel"])

    sol = [("Ten · Alt ton", f"{_ten_tonu(ita)} · {alt_ton}"),
           ("LAB açısı · HSV ton", f"{aci:.0f}° · {olcum['hsv_ton']:.0f}°"),
           ("Kontrast · Mevsim", f"{kontrast} · {mevsim}")]
    sag = kalite_karti(Canli.kalite, f"%{g * 100:.0f} {AH.guven_etiketi(g)}")
    palet = [("Ten", olcum["renk_hex"])] + [(r["ad"], r["hex"]) for r in VERI["mevsimler"][mevsim]["palet"]][:7]
    ipucu = ("LAB ve HSV aynı sonucu veriyor." if olcum["lab_hsv_uyumu"]
             else "LAB ve HSV farklı: ışığı sadeleştir.")
    return cizim, sol, sag, palet, ipucu


def adim_kenar(kare):
    gri = cv2.GaussianBlur(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    kenar = cv2.Canny(gri, 60, 150)
    gorsel = np.full_like(kare, (239, 246, 250))
    gorsel[kenar > 0] = (30, 34, 94)
    sol = [("Yöntem", "Canny 60 / 150"), ("Ön filtre", "Gauss 5×5"), ("Kenar oranı", f"%{(kenar > 0).mean() * 100:.1f}")]
    return gorsel, sol, kalite_karti(Canli.kalite), [], "Arka plandaki kenar yoğunluğu kaliteyi etkiler."


# =====================================================================
# Tam çözünürlüklü analiz hattı (arka plan iş parçacığı)
# =====================================================================
def tam_analiz(kareler):
    """5 tam çözünürlüklü kareyi analiz eder, çoğunluk oyu ve güven skoru üretir."""
    KAYIT_KLASORU.mkdir(exist_ok=True)
    zaman = datetime.now().strftime("%Y%m%d_%H%M%S")
    kaliteler = [AH.kalite_raporu(k) for k in kareler]
    en_iyi = int(np.argmax([q["genel"] for q in kaliteler]))
    cv2.imencode(".jpg", kareler[en_iyi])[1].tofile(str(KAYIT_KLASORU / f"{zaman}_orijinal.jpg"))

    tipler, oranlar, mevsimler, alt_tonlar = [], [], [], []
    vucut_gorsel = renk_gorsel = None
    for k in kareler:
        islenmis = on_isle(k)
        cizim = islenmis.copy()
        v = body.vucut_analizi(islenmis, cizim)
        if v.get("basarili"):
            tipler.append(v["tip"])
            oranlar.append((v["omuz_kalca"], v["bel_kalca"]))
            vucut_gorsel = vucut_gorsel if vucut_gorsel is not None else cizim
        r = R.renk_analizi(boyutlandir(k))
        if r.get("basarili"):
            mevsimler.append(r["mevsim"])
            alt_tonlar.append(r["cilt"]["alt_ton"])
            if renk_gorsel is None and r.get("islenmis_goruntu"):
                import base64
                renk_gorsel = base64.b64decode(r["islenmis_goruntu"])

    def oy(liste):
        if not liste:
            return None, 0.0
        ad, sayi = Counter(liste).most_common(1)[0]
        return ad, sayi / len(kareler)

    kalite = float(np.mean([q["genel"] for q in kaliteler]))
    tip, tip_uyum = oy(tipler)
    mevsim, mevsim_uyum = oy(mevsimler)
    rapor = {
        "zaman": zaman,
        "kalite": kaliteler[en_iyi],
        "vucut": None if tip is None else {
            "tip": tip, "kare_uyumu": round(tip_uyum, 2),
            "omuz_kalca": round(float(np.median([o[0] for o in oranlar])), 3),
            "bel_kalca": round(float(np.median([o[1] for o in oranlar])), 3),
            "guven": round(tip_uyum * (0.5 + 0.5 * kalite), 2)},
        "renk": None if mevsim is None else {
            "mevsim": mevsim, "alt_ton": Counter(alt_tonlar).most_common(1)[0][0],
            "kare_uyumu": round(mevsim_uyum, 2), "guven": round(mevsim_uyum * (0.5 + 0.5 * kalite), 2)},
    }
    rapor["gerekceler"] = gerekceli_kurallar(
        tip, mevsim,
        rapor["vucut"]["omuz_kalca"] if rapor["vucut"] else None,
        rapor["vucut"]["bel_kalca"] if rapor["vucut"] else None,
        rapor["renk"]["alt_ton"] if rapor["renk"] else None,
        min([x["guven"] for x in (rapor["vucut"], rapor["renk"]) if x] or [None]) if (rapor["vucut"] or rapor["renk"]) else None)
    if vucut_gorsel is not None:
        cv2.imencode(".jpg", vucut_gorsel)[1].tofile(str(KAYIT_KLASORU / f"{zaman}_vucut.jpg"))
    if renk_gorsel is not None:
        (KAYIT_KLASORU / f"{zaman}_renk.jpg").write_bytes(renk_gorsel)
    (KAYIT_KLASORU / f"{zaman}_rapor.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")

    # Yerel geçmiş: her analiz gecmis.json dosyasına eklenir
    gecmis_yolu = KAYIT_KLASORU / "gecmis.json"
    try:
        gecmis = json.loads(gecmis_yolu.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        gecmis = []
    gecmis.append(rapor)
    gecmis_yolu.write_text(json.dumps(gecmis[-100:], ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n================ TAM ANALİZ ================")
    print(json.dumps(rapor, ensure_ascii=False, indent=2))
    return rapor


def rapor_ozeti(rapor):
    parcalar = []
    if rapor.get("vucut"):
        v = rapor["vucut"]
        parcalar.append(f"{v['tip']} (%{v['guven'] * 100:.0f})")
    if rapor.get("renk"):
        r = rapor["renk"]
        parcalar.append(f"{r['mevsim']} (%{r['guven'] * 100:.0f})")
    return "Kaydedildi · " + (" · ".join(parcalar) if parcalar else "kişi/yüz bulunamadı")


# =====================================================================
# Sağ panel
# =====================================================================
class Arayuz:
    def __init__(self):
        self.aktif = "1"
        self.butonlar = []          # (x1, y1, x2, y2, eylem) panel koordinatında
        self.istek = None           # fareyle tıklanan eylem

    def tikla(self, x, y):
        for x1, y1, x2, y2, eylem in self.butonlar:
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.istek = eylem
                return


def gosterge_durumlari(kalite, analiz_calisiyor, kisi_var):
    """Üstteki ince göstergenin 4 parçası: (ad, durum) durum: iyi / uyari / bos."""
    return [
        ("Kamera", "iyi"),
        ("Işık", "iyi" if kalite["isik"] >= 0.55 else "uyari"),
        ("Netlik", "iyi" if kalite["netlik"] >= 0.35 else "uyari"),
        ("Analiz", "calisiyor" if analiz_calisiyor else ("iyi" if kisi_var else "bos")),
    ]


def panel_ciz(arayuz, yukseklik, sol_kart, sag_kart, palet, ipucu, gosterge, fps, analiz_calisiyor):
    W = PANEL_GENISLIGI
    pil = Image.new("RGB", (W, yukseklik), FILDISI)
    c = ImageDraw.Draw(pil)
    arayuz.butonlar = []
    x0, x1 = KENAR, W - KENAR
    c.line((0, 0, 0, yukseklik), fill=CIZGI, width=1)

    # --- Başlık ---
    c.text((x0, 14), "Stil Analiz", font=F_LOGO, fill=BORDO)
    c.text((x0, 45), "Görüntü işleme laboratuvarı", font=F_ALT, fill=YUMUSAK)

    # --- Modül durum göstergesi (ince çizgi + küçük etiket) ---
    y = 72
    parca = (x1 - x0 - 3 * 8) / 4
    renkler = {"iyi": BORDO, "uyari": KARAMEL, "bos": KUM, "calisiyor": BORDO_ACIK}
    for i, (ad, durum) in enumerate(gosterge):
        px = x0 + i * (parca + 8)
        c.rounded_rectangle((px, y, px + parca, y + 3), radius=2, fill=renkler[durum])
        c.text((px, y + 8), ad.upper(), font=F_ETIKET, fill=METIN if durum != "bos" else YUMUSAK)

    # --- Adımlar ---
    y = 104
    c.text((x0, y), "ADIMLAR", font=F_ETIKET, fill=KARAMEL)
    y += 16
    satir, ara = 32, 4
    for no, ad, aciklama in ADIMLAR:
        secili = no == arayuz.aktif
        kutu = (x0, y, x1, y + satir)
        if secili:
            c.rounded_rectangle(kutu, radius=10, fill=BORDO)
        else:
            c.rounded_rectangle(kutu, radius=10, fill=FILDISI, outline=CIZGI, width=1)
        rozet = (x0 + 9, y + 6, x0 + 29, y + 26)
        c.ellipse(rozet, fill=FILDISI if secili else KART, outline=None if secili else CIZGI)
        nw = c.textlength(no, font=F_ETIKET)
        c.text((x0 + 19 - nw / 2, y + 9), no, font=F_ETIKET, fill=BORDO)
        c.text((x0 + 40, y + 6), ad, font=F_ADIM, fill=FILDISI if secili else METIN)
        aw = c.textlength(aciklama, font=F_ADIM_ACIK)
        c.text((x1 - 12 - aw, y + 10), aciklama, font=F_ADIM_ACIK, fill=KUM if secili else YUMUSAK)
        arayuz.butonlar.append((x0, y, x1, y + satir, no))
        y += satir + ara

    # --- Ölçümler: iki mini kart ---
    y += 8
    c.text((x0, y), "ÖLÇÜMLER", font=F_ETIKET, fill=KARAMEL)
    mod = "Tam analiz sürüyor" if analiz_calisiyor else "Canlı önizleme"
    mw = c.textlength(mod, font=F_ETIKET)
    c.rounded_rectangle((x1 - mw - 18, y - 3, x1, y + 15), radius=9, fill=KART, outline=CIZGI)
    c.text((x1 - mw - 9, y), mod, font=F_ETIKET, fill=BORDO)
    y += 22
    kart_w = (x1 - x0 - 10) / 2
    kart_h = 3 * 36 + 12
    for i, kart in enumerate((sol_kart, sag_kart)):
        kx = x0 + i * (kart_w + 10)
        c.rounded_rectangle((kx, y, kx + kart_w, y + kart_h), radius=12, fill=KART, outline=CIZGI)
        for j, (etiket, deger) in enumerate(kart[:3]):
            ty = y + 8 + j * 36
            c.text((kx + 12, ty), _kisalt(c, etiket, F_KART_ETIKET, kart_w - 24), font=F_KART_ETIKET, fill=YUMUSAK)
            c.text((kx + 12, ty + 14), _kisalt(c, deger, F_KART_DEGER, kart_w - 24), font=F_KART_DEGER, fill=METIN)
    y += kart_h + 10

    # --- Palet (renk adımında) ya da ipucu ---
    if palet:
        hucre = (x1 - x0) / 8
        for i, (ad, hx) in enumerate(palet[:8]):
            cx = x0 + i * hucre
            c.ellipse((cx, y, cx + 24, y + 24), fill=hex_rgb(hx), outline=CIZGI)
        y += 30
    else:
        y += 4
    c.text((x0, y), _kisalt(c, ipucu, F_ALT, x1 - x0), font=F_ALT, fill=YUMUSAK)

    # --- Alt durum satırı: butonlar ve FPS hapı ---
    by = yukseklik - 50
    c.line((x0, by - 12, x1, by - 12), fill=CIZGI, width=1)
    dugmeler = [("cek", "●  Fotoğraf çek", True), ("kayit", "Kayıtlar", False), ("cikis", "Çıkış", False)]
    bx = x0
    for eylem, yazi, birincil in dugmeler:
        bw = c.textlength(yazi, font=F_BUTON) + 28
        if birincil:
            dolgu = BORDO_ACIK if analiz_calisiyor else BORDO
            c.rounded_rectangle((bx, by, bx + bw, by + 34), radius=17, fill=dolgu)
            c.text((bx + 14, by + 8), yazi, font=F_BUTON, fill=FILDISI)
        else:
            c.rounded_rectangle((bx, by, bx + bw, by + 34), radius=17, fill=FILDISI, outline=BORDO, width=2)
            c.text((bx + 14, by + 8), yazi, font=F_BUTON, fill=BORDO)
        arayuz.butonlar.append((bx, by, bx + bw, by + 34, eylem))
        bx += bw + 8
    fps_yazi = f"{fps:.0f} FPS"
    fw = c.textlength(fps_yazi, font=F_BUTON) + 24
    c.rounded_rectangle((x1 - fw, by, x1, by + 34), radius=17, fill=METIN)
    c.text((x1 - fw + 12, by + 8), fps_yazi, font=F_BUTON, fill=FILDISI)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# =====================================================================
# Ana döngü
# =====================================================================
def kayitlari_ac():
    KAYIT_KLASORU.mkdir(exist_ok=True)
    try:
        os.startfile(str(KAYIT_KLASORU))  # Windows
    except AttributeError:
        print(f"Kayıtlar: {KAYIT_KLASORU}")


def ekran_olcegi(genislik, yukseklik):
    """Pencere ekrana sığsın diye küçültme oranı (1 = küçültme yok)."""
    try:
        import ctypes
        ekran_w = ctypes.windll.user32.GetSystemMetrics(0)
        ekran_h = ctypes.windll.user32.GetSystemMetrics(1)
    except (AttributeError, OSError):
        return 1.0
    return min(1.0, (ekran_w * 0.97) / genislik, (ekran_h * 0.88) / yukseklik)


def main():
    kamera = cv2.VideoCapture(KAMERA_NO, cv2.CAP_DSHOW)
    if not kamera.isOpened():
        kamera = cv2.VideoCapture(KAMERA_NO)
    if not kamera.isOpened():
        print("Kamera açılamadı. Android emülatörü ya da başka bir program kamerayı kullanıyor olabilir.")
        return
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    pencere = "Stil Analiz - Canli Goruntu Isleme"
    # Pencere ekrana sığmazsa Windows onu kaba biçimde küçültür ve ince harfler (l, i) kaybolur.
    # Bu yüzden kareyi önceden ekran boyutuna INTER_AREA ile biz küçültüp ölçeklemesiz gösteriyoruz.
    cv2.namedWindow(pencere, cv2.WINDOW_AUTOSIZE)
    olcek = ekran_olcegi(GORUNTU_GENISLIGI + PANEL_GENISLIGI, int(GORUNTU_GENISLIGI * 9 / 16))
    arayuz = Arayuz()

    def fare(olay, x, y, bayrak, param):
        if olay == cv2.EVENT_LBUTTONDOWN and x / olcek >= GORUNTU_GENISLIGI:
            arayuz.tikla(x / olcek - GORUNTU_GENISLIGI, y / olcek)

    cv2.setMouseCallback(pencere, fare)

    son_zaman, fps, onceki = 0, 0.0, time.time()
    bildirim, bildirim_bitis = "", 0.0
    geri_sayim_bitis = None
    toplanan = []
    is_parcacigi, sonuc_kutusu = None, {}
    kare_no = 0
    print(__doc__)

    while True:
        ok, ham = kamera.read()
        if not ok:
            print("Kameradan görüntü alınamadı.")
            break
        ham = cv2.flip(ham, 1)                       # tam çözünürlük (analiz hattı)
        kamera_boyutu = (ham.shape[1], ham.shape[0])
        kare = cv2.resize(ham, (GORUNTU_GENISLIGI, int(ham.shape[0] * GORUNTU_GENISLIGI / ham.shape[1])))
        kucuk = cv2.resize(ham, (TAKIP_GENISLIGI, int(ham.shape[0] * TAKIP_GENISLIGI / ham.shape[1])))
        zaman_ms = max(son_zaman + 1, int(time.monotonic() * 1000))
        son_zaman = zaman_ms
        kare_no += 1

        # Kalite kontrolü her 5 karede bir (hız için)
        if Canli.kalite is None or kare_no % 5 == 0:
            Canli.kalite = AH.kalite_raporu(kucuk)

        kisi_var = False
        try:
            a = arayuz.aktif
            if a == "1":
                gorsel, sol, sag, palet, ipucu = adim_orijinal(kare, kamera_boyutu)
            elif a == "2":
                gorsel, sol, sag, palet, ipucu = adim_onisleme(kare)
            elif a == "3":
                _, maske = poz_tespit(kucuk, zaman_ms)
                kisi_var = maske is not None
                gorsel, sol, sag, palet, ipucu = adim_segmentasyon(kare, maske)
            elif a == "4":
                noktalar, maske = poz_tespit(kucuk, zaman_ms)
                kisi_var = noktalar is not None
                gorsel, sol, sag, palet, ipucu = adim_vucut(kare, noktalar, maske)
            elif a == "5":
                nk = yuz_tespit(kucuk, zaman_ms, (kare.shape[1], kare.shape[0]))
                kisi_var = nk is not None
                gorsel, sol, sag, palet, ipucu = adim_renk(kare, nk)
            else:
                gorsel, sol, sag, palet, ipucu = adim_kenar(kare)
        except Exception as hata:  # gösterim sırasında program çökmesin
            gorsel, sol, sag, palet, ipucu = kare, [("Hata", str(hata)[:40])], [], [], "Bir hata oluştu."

        simdi = time.time()

        # --- Fotoğraf çekme: geri sayım -> 5 tam çözünürlüklü kare -> arka planda analiz ---
        if geri_sayim_bitis is not None:
            kalan = geri_sayim_bitis - simdi
            if kalan > 0:
                gorsel = geri_sayim_ciz(gorsel, int(kalan) + 1)
            else:
                toplanan.append(ham.copy())
                gorsel = bildirim_ciz(gorsel, f"Çekiliyor… {len(toplanan)}/5")
                if len(toplanan) >= 5:
                    geri_sayim_bitis = None
                    kareler = toplanan
                    toplanan = []

                    def calis(kareler=kareler):
                        try:
                            sonuc_kutusu["rapor"] = tam_analiz(kareler)
                        except Exception as hata:
                            sonuc_kutusu["hata"] = str(hata)

                    is_parcacigi = threading.Thread(target=calis, daemon=True)
                    is_parcacigi.start()
        analiz_calisiyor = is_parcacigi is not None and is_parcacigi.is_alive()
        if is_parcacigi is not None and not analiz_calisiyor:
            if "rapor" in sonuc_kutusu:
                bildirim = rapor_ozeti(sonuc_kutusu["rapor"])
            else:
                bildirim = "Analiz hatası: " + sonuc_kutusu.get("hata", "")[:40]
            bildirim_bitis = simdi + 6
            sonuc_kutusu.clear()
            is_parcacigi = None
        if analiz_calisiyor:
            gorsel = bildirim_ciz(gorsel, "Tam çözünürlükte analiz ediliyor…")
        elif simdi < bildirim_bitis and geri_sayim_bitis is None:
            gorsel = bildirim_ciz(gorsel, bildirim)

        fps = 0.9 * fps + 0.1 * (1.0 / max(simdi - onceki, 1e-6))
        onceki = simdi

        gosterge = gosterge_durumlari(Canli.kalite, analiz_calisiyor, kisi_var)
        panel = panel_ciz(arayuz, gorsel.shape[0], sol, sag, palet, ipucu, gosterge, fps, analiz_calisiyor)
        tam = np.hstack([gorsel, panel])
        if olcek < 1:
            tam = cv2.resize(tam, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
        cv2.imshow(pencere, tam)

        # --- Klavye ve fare ---
        tus = cv2.waitKey(1) & 0xFF
        eylem = arayuz.istek
        arayuz.istek = None
        if tus != 255:
            ch = chr(tus).lower()
            eylem = {"s": "cek", "k": "kayit", "q": "cikis", "\x1b": "cikis"}.get(ch, ch if ch in "123456" else None)
        if eylem in ("1", "2", "3", "4", "5", "6"):
            arayuz.aktif = eylem
        elif eylem == "cek" and geri_sayim_bitis is None and not analiz_calisiyor:
            geri_sayim_bitis = time.time() + 3
        elif eylem == "kayit":
            kayitlari_ac()
        elif eylem == "cikis":
            break
        if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
            break

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
