# canli_demo.py - Kamera ile CANLI görüntü işleme gösterimi
"""
Stil Analiz projesinin görüntü işleme adımlarını bilgisayar kamerasıyla canlı gösterir.

Çalıştırma (Anaconda Prompt):
    cd %USERPROFILE%\\stil-analiz-goruntu-isleme
    conda activate stilanaliz
    python canli_demo.py

Tuşlar:
    1  Orijinal görüntü
    2  Ön işleme: Gray World beyaz dengesi + Gauss filtresi (önce / sonra)
    3  Segmentasyon: olasılık maskesi -> eşikleme -> morfoloji -> silüet
    4  Vücut analizi: poz noktaları, silüet, omuz / bel / kalça, vücut tipi
    5  Renk analizi: yüz noktaları, cilt bölgeleri, Lab, ITA, alt ton, renk mevsimi
    6  Kenar tespiti: Canny
    S  Anlık görüntüyü kaydet ve tam analiz yap (canli_kayitlar klasörüne)
    Q / ESC  Çıkış

Not: Emülatör kamerayı kullanıyorsa bu program kamerayı açamayabilir; önce emülatörü kapat.
"""
import json
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import body
import renk as R
from oneri_motoru import VERI
from preprocess import gri_dunya_beyaz_dengesi, gurultu_azalt
from skin import _alt_ton, _ten_tonu

KLASOR = Path(__file__).parent
KAMERA_NO = 0
GORUNTU_GENISLIGI = 1120
PANEL_GENISLIGI = 420

# Marka renkleri (PIL için RGB)
BEJ, KREM, KAHVE = (239, 232, 223), (250, 247, 242), (86, 43, 26)
KARAMEL, VIZON, ARDUVAZ, SIS = (203, 138, 88), (178, 159, 145), (98, 114, 129), (177, 189, 192)
YUMUSAK = (110, 90, 78)

MODLAR = {
    ord("1"): "Orijinal görüntü",
    ord("2"): "Ön işleme",
    ord("3"): "Segmentasyon",
    ord("4"): "Vücut analizi",
    ord("5"): "Renk analizi",
    ord("6"): "Kenar tespiti",
}


# ===================================================================
# Yazı tipi ve Türkçe karakterli yazı yazma (OpenCV putText Türkçe desteklemez)
# ===================================================================
def _font(boyut, kalin=False):
    adaylar = (["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"] if kalin else []) + \
              ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"]
    for yol in adaylar:
        try:
            return ImageFont.truetype(yol, boyut)
        except OSError:
            continue
    return ImageFont.load_default()


F_BUYUK, F_BASLIK, F_METIN, F_KUCUK = _font(30, True), _font(20, True), _font(17), _font(14)


def yazilar_ekle(bgr, yazilar):
    """yazilar: [(x, y, metin, font, (r,g,b)), ...] — Türkçe karakter destekler."""
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    ciz = ImageDraw.Draw(pil)
    for x, y, metin, font, renk in yazilar:
        ciz.text((x + 1, y + 1), metin, font=font, fill=(0, 0, 0))  # gölge
        ciz.text((x, y), metin, font=font, fill=renk)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def hex_rgb(hex_kod):
    return tuple(int(hex_kod[i:i + 2], 16) for i in (1, 3, 5))


# ===================================================================
# MediaPipe modelleri (VIDEO modunda: kareler arası takip ile daha hızlı)
# ===================================================================
_poz_bulucu = None
_yuz_bulucu = None


def mp_goruntu(bgr):
    import mediapipe as mp
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def poz_tespit(bgr, zaman_ms):
    global _poz_bulucu
    import mediapipe as mp
    if _poz_bulucu is None:
        secenek = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=body.MODEL_YOLU),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            output_segmentation_masks=True,
        )
        _poz_bulucu = mp.tasks.vision.PoseLandmarker.create_from_options(secenek)
    sonuc = _poz_bulucu.detect_for_video(mp_goruntu(bgr), zaman_ms)
    if not sonuc.pose_landmarks:
        return None, None
    maske = np.squeeze(sonuc.segmentation_masks[0].numpy_view()) if sonuc.segmentation_masks else None
    return sonuc.pose_landmarks[0], maske


def yuz_tespit(bgr, zaman_ms):
    global _yuz_bulucu
    import mediapipe as mp
    if _yuz_bulucu is None:
        secenek = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=R.MODEL_YOLU),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
        )
        _yuz_bulucu = mp.tasks.vision.FaceLandmarker.create_from_options(secenek)
    sonuc = _yuz_bulucu.detect_for_video(mp_goruntu(bgr), zaman_ms)
    if not sonuc.face_landmarks:
        return None
    h, w = bgr.shape[:2]
    return np.array([[n.x * w, n.y * h] for n in sonuc.face_landmarks[0]], dtype=np.float32)


# ===================================================================
# Modlar: her biri (gösterilecek görüntü, ölçümler, renk örnekleri) döndürür
# ===================================================================
def mod_orijinal(kare):
    h, w = kare.shape[:2]
    return kare, [("Çözünürlük", f"{w} × {h}"), ("Renk uzayı", "BGR (OpenCV)")], []


def mod_onisleme(kare):
    islenmis = gurultu_azalt(gri_dunya_beyaz_dengesi(kare))
    h, w = kare.shape[:2]
    birlesik = kare.copy()
    birlesik[:, w // 2:] = islenmis[:, w // 2:]
    cv2.line(birlesik, (w // 2, 0), (w // 2, h), (255, 255, 255), 2)
    birlesik = yazilar_ekle(birlesik, [
        (15, 12, "ÖNCE", F_BASLIK, (255, 255, 255)),
        (w // 2 + 15, 12, "SONRA (Gray World + Gauss)", F_BASLIK, (255, 255, 255)),
    ])
    once = kare.reshape(-1, 3).mean(0)
    sonra = islenmis.reshape(-1, 3).mean(0)
    olcumler = [
        ("Ort. B / G / R önce", " / ".join(f"{v:.0f}" for v in once)),
        ("Ort. B / G / R sonra", " / ".join(f"{v:.0f}" for v in sonra)),
        ("Kanal farkı önce", f"{once.max() - once.min():.1f}"),
        ("Kanal farkı sonra", f"{sonra.max() - sonra.min():.1f}"),
    ]
    return birlesik, olcumler, []


def _izgara(resimler, basliklar, w, h):
    """4 görüntüyü 2×2 ızgarada başlıklarıyla birleştirir."""
    hw, hh = w // 2, h // 2
    parcalar = []
    for img in resimler:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        parcalar.append(cv2.resize(img, (hw, hh)))
    izgara = np.vstack([np.hstack(parcalar[:2]), np.hstack(parcalar[2:])])
    cv2.line(izgara, (hw, 0), (hw, h), (255, 255, 255), 2)
    cv2.line(izgara, (0, hh), (w, hh), (255, 255, 255), 2)
    konumlar = [(10, 8), (hw + 10, 8), (10, hh + 8), (hw + 10, hh + 8)]
    return yazilar_ekle(izgara, [(x, y, b, F_METIN, (255, 255, 255)) for (x, y), b in zip(konumlar, basliklar)])


def mod_segmentasyon(kare, maske):
    h, w = kare.shape[:2]
    if maske is None:
        return kare, [("Durum", "Kişi bulunamadı")], []
    olasilik = (maske * 255).astype(np.uint8)
    esikli = (maske > 0.5).astype(np.uint8) * 255
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    morf = cv2.morphologyEx(cv2.morphologyEx(esikli, cv2.MORPH_OPEN, cekirdek), cv2.MORPH_CLOSE, cekirdek)
    siluet, kontur = body._siluet_maskesi(maske)
    son = kare.copy()
    if siluet is not None:
        son[siluet > 0] = (son[siluet > 0] * 0.5 + np.array([88, 138, 203]) * 0.5).astype(np.uint8)
        cv2.drawContours(son, [kontur], -1, (255, 255, 255), 2)
    gorsel = _izgara([olasilik, esikli, morf, son],
                     ["1) Olasılık maskesi", "2) Eşikleme (> 0,5)", "3) Açma + kapama", "4) Silüet ve kontur"], w, h)
    olcumler = [
        ("Eşikleme pikseli", f"{int((esikli > 0).sum()):,}".replace(",", ".")),
        ("Morfoloji sonrası", f"{int((morf > 0).sum()):,}".replace(",", ".")),
        ("Silüet pikseli", f"{int((siluet > 0).sum()):,}".replace(",", ".") if siluet is not None else "-"),
        ("Yapı elemanı", "Elips 7×7"),
    ]
    return gorsel, olcumler, []


_tip_gecmisi = deque(maxlen=20)


def mod_vucut(kare, noktalar, maske):
    h, w = kare.shape[:2]
    if noktalar is None or maske is None:
        return kare, [("Durum", "Kişi bulunamadı"), ("İpucu", "Kameradan uzaklaş")], []

    def piksel(i):
        return np.array([noktalar[i].x * w, noktalar[i].y * h])

    cizim = kare.copy()
    for n in noktalar:
        if n.visibility is None or n.visibility > 0.5:
            cv2.circle(cizim, (int(n.x * w), int(n.y * h)), 4, (0, 0, 255), -1)

    gerekli = (body.SOL_OMUZ, body.SAG_OMUZ, body.SOL_KALCA, body.SAG_KALCA)
    if not all(noktalar[i].visibility is None or noktalar[i].visibility > 0.5 for i in gerekli):
        return cizim, [("Durum", "Omuz ve kalça görünmüyor"), ("İpucu", "Tam boy görünecek kadar uzaklaş")], []

    siluet, kontur = body._siluet_maskesi(maske)
    if siluet is None:
        return cizim, [("Durum", "Silüet çıkarılamadı")], []

    omuz_orta = (piksel(body.SOL_OMUZ) + piksel(body.SAG_OMUZ)) / 2
    kalca_orta = (piksel(body.SOL_KALCA) + piksel(body.SAG_KALCA)) / 2
    govde = kalca_orta[1] - omuz_orta[1]
    merkez_x = int(np.clip((omuz_orta[0] + kalca_orta[0]) / 2, 0, w - 1))
    omuz = body._bant_olc(siluet, omuz_orta[1] + 0.02 * govde, omuz_orta[1] + 0.12 * govde, merkez_x, "max")
    bel = body._bant_olc(siluet, omuz_orta[1] + 0.50 * govde, omuz_orta[1] + 0.90 * govde, merkez_x, "min")
    kalca = body._bant_olc(siluet, kalca_orta[1] - 0.05 * govde, kalca_orta[1] + 0.25 * govde, merkez_x, "max")

    alan = siluet > 0
    cizim[alan] = (cizim[alan] * 0.6 + np.array([180, 105, 255]) * 0.4).astype(np.uint8)
    cv2.drawContours(cizim, [kontur], -1, (255, 255, 255), 2)
    if not (omuz and bel and kalca) or govde < 20:
        return cizim, [("Durum", "Ölçüm yapılamadı"), ("İpucu", "Kolları gövdeden ayır")], []

    tip, omuz_kalca, bel_kalca = body._siniflandir(omuz[0], bel[0], kalca[0])
    _tip_gecmisi.append(tip)
    kararli_tip = Counter(_tip_gecmisi).most_common(1)[0][0]  # titremeyi önlemek için çoğunluk oyu

    yazilar = []
    for (g, sol, sag, y), ad, renk in [(omuz, "Omuz", (255, 200, 0)), (bel, "Bel", (0, 255, 255)),
                                       (kalca, "Kalça", (0, 140, 255))]:
        cv2.line(cizim, (int(sol), int(y)), (int(sag), int(y)), renk, 3)
        yazilar.append((int(sag) + 8, int(y) - 12, f"{ad}: {g}px", F_METIN, (renk[2], renk[1], renk[0])))
    cizim = yazilar_ekle(cizim, yazilar)

    olcumler = [
        ("Vücut tipi", kararli_tip),
        ("Omuz / kalça", f"{omuz_kalca:.2f}"),
        ("Bel / kalça", f"{bel_kalca:.2f}"),
        ("Omuz · Bel · Kalça", f"{omuz[0]} · {bel[0]} · {kalca[0]} px"),
    ]
    return cizim, olcumler, []


_lab_ortalama = None


def mod_renk(kare, nk):
    global _lab_ortalama
    if nk is None:
        return kare, [("Durum", "Yüz bulunamadı"), ("İpucu", "Kameraya yaklaş ve önden bak")], []

    cizim = kare.copy()
    for p in nk[::3]:
        cv2.circle(cizim, R._nokta(p), 1, (0, 255, 0), -1)
    oval = nk[R.YUZ_OVALI].astype(np.int32)
    cv2.polylines(cizim, [oval], True, (255, 255, 255), 2)
    x, y, yw, yh = cv2.boundingRect(oval)

    # Cilt bölgeleri
    yaricap = yw * 0.07
    parcalar = []
    for i in (R.SOL_YANAK, R.SAG_YANAK, R.ALIN):
        parcalar.append(R._daire_pikselleri(kare, nk[i], yaricap))
        cv2.circle(cizim, R._nokta(nk[i]), int(yaricap), (0, 255, 0), 2)
    # İris halkaları
    if len(nk) >= 478:
        for merkez_i, kenar_i in R.IRISLER:
            r = float(np.linalg.norm(nk[kenar_i] - nk[merkez_i]))
            cv2.circle(cizim, R._nokta(nk[merkez_i]), max(int(r), 2), (0, 255, 255), 1)

    pikseller = np.concatenate(parcalar)
    cilt = R._cilt_mi(pikseller)
    if cilt.sum() >= 30:
        pikseller = pikseller[cilt]
    lab = np.median(R._lab(pikseller), axis=0)
    # Üstel ortalama ile kareler arası titremeyi azalt
    _lab_ortalama = lab if _lab_ortalama is None else 0.85 * _lab_ortalama + 0.15 * lab
    L, a, b = [float(v) for v in _lab_ortalama]
    ita = float(np.degrees(np.arctan2(L - 50, b)))
    alt_ton, aci = _alt_ton(a, b)
    mevsim = R.mevsim_belirle(alt_ton, ita, "Orta")

    kalite = R.kalite_kontrol(kare, (x, y, yw, yh))
    ten_bgr = np.median(pikseller, axis=0)
    ten_hex = R._hex(ten_bgr)

    olcumler = [
        ("Ten tonu", _ten_tonu(ita)),
        ("Alt ton", f"{alt_ton} ({aci:.0f}°)"),
        ("ITA açısı", f"{ita:.1f}°"),
        ("L* · a* · b*", f"{L:.0f} · {a:.0f} · {b:.0f}"),
        ("Netlik (Laplacian)", f"{kalite['keskinlik']:.0f}"),
        ("Renk mevsimi", mevsim),
    ]
    palet = [("Ten rengin", ten_hex)] + [(r["ad"], r["hex"]) for r in VERI["mevsimler"][mevsim]["palet"]]
    return cizim, olcumler, palet


def mod_kenar(kare):
    gri = cv2.GaussianBlur(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    kenarlar = cv2.Canny(gri, 60, 150)
    gorsel = cv2.cvtColor(kenarlar, cv2.COLOR_GRAY2BGR)
    gorsel[kenarlar > 0] = (88, 138, 203)
    oran = (kenarlar > 0).mean() * 100
    return gorsel, [("Yöntem", "Canny (60, 150)"), ("Ön filtre", "Gauss 5×5"), ("Kenar oranı", f"%{oran:.1f}")], []


# ===================================================================
# Sağ bilgi paneli
# ===================================================================
def panel_ciz(yukseklik, aktif_mod, olcumler, palet, fps, mesaj):
    pil = Image.new("RGB", (PANEL_GENISLIGI, yukseklik), BEJ)
    c = ImageDraw.Draw(pil)
    x = 22
    c.text((x, 18), "STİL ANALİZ", font=F_BUYUK, fill=KAHVE)
    c.text((x, 56), "Canlı görüntü işleme", font=F_METIN, fill=YUMUSAK)
    for i, renk in enumerate([SIS, VIZON, KARAMEL, KAHVE, ARDUVAZ]):
        c.rounded_rectangle((x + i * 68, 86, x + i * 68 + 60, 92), radius=3, fill=renk)

    y = 106
    for tus, ad in MODLAR.items():
        secili = tus == aktif_mod
        if secili:
            c.rounded_rectangle((x - 8, y - 2, PANEL_GENISLIGI - 14, y + 23), radius=12, fill=KAHVE)
        c.text((x, y), f"{chr(tus)}  {ad}", font=F_METIN, fill=KREM if secili else YUMUSAK)
        y += 27

    # Ölçümler iki sütun halinde
    y += 8
    c.text((x, y), "ÖLÇÜMLER", font=F_KUCUK, fill=KARAMEL)
    y += 22
    sutun = (PANEL_GENISLIGI - 2 * x) // 2
    for i, (etiket, deger) in enumerate(olcumler[:8]):
        px, py = x + (i % 2) * sutun, y + (i // 2) * 46
        c.text((px, py), etiket, font=F_KUCUK, fill=YUMUSAK)
        c.text((px, py + 17), str(deger)[:20], font=F_BASLIK, fill=KAHVE)
    y += ((min(len(olcumler), 8) + 1) // 2) * 46 + 6

    # Renk paleti (en fazla 8 renk, 4'lü satırlar)
    if palet:
        c.text((x, y), "RENK PALETİ", font=F_KUCUK, fill=KARAMEL)
        y += 22
        hucre = (PANEL_GENISLIGI - 2 * x) // 4
        for i, (ad, hex_kod) in enumerate(palet[:8]):
            px, py = x + (i % 4) * hucre, y + (i // 4) * 50
            c.ellipse((px, py, px + 24, py + 24), fill=hex_rgb(hex_kod), outline=(120, 120, 120))
            c.text((px, py + 27), ad[:10], font=F_KUCUK, fill=YUMUSAK)

    if mesaj:
        c.rounded_rectangle((x - 8, yukseklik - 96, PANEL_GENISLIGI - 14, yukseklik - 62), radius=12, fill=(227, 237, 228))
        c.text((x, yukseklik - 90), mesaj, font=F_KUCUK, fill=(46, 90, 54))
    c.text((x, yukseklik - 50), "S: kaydet ve analiz et   ·   Q: çıkış", font=F_KUCUK, fill=YUMUSAK)
    c.text((x, yukseklik - 28), f"{fps:.1f} kare/sn", font=F_KUCUK, fill=VIZON)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ===================================================================
# S tuşu: anlık görüntüyü kaydet ve tam analiz yap
# ===================================================================
def kaydet_ve_analiz_et(kare):
    klasor = KLASOR / "canli_kayitlar"
    klasor.mkdir(exist_ok=True)
    zaman = datetime.now().strftime("%Y%m%d_%H%M%S")
    cv2.imencode(".jpg", kare)[1].tofile(str(klasor / f"{zaman}_orijinal.jpg"))

    islenmis = gurultu_azalt(gri_dunya_beyaz_dengesi(kare))
    vucut_cizim = islenmis.copy()
    vucut = body.vucut_analizi(islenmis, vucut_cizim)
    cv2.imencode(".jpg", vucut_cizim)[1].tofile(str(klasor / f"{zaman}_vucut.jpg"))

    renk_sonucu = R.renk_analizi(kare)
    renk_sonucu.pop("yuz_kesiti", None)
    gorsel = renk_sonucu.pop("islenmis_goruntu", None)
    if gorsel:
        import base64
        (klasor / f"{zaman}_renk.jpg").write_bytes(base64.b64decode(gorsel))

    print("\n================ ANLIK ANALİZ ================")
    print(json.dumps({"vucut": vucut, "renk": renk_sonucu}, ensure_ascii=False, indent=2))
    print(f"Görseller kaydedildi: {klasor}")
    return f"Kaydedildi: canli_kayitlar/{zaman}_*.jpg"


# ===================================================================
# Ana döngü
# ===================================================================
def main():
    kamera = cv2.VideoCapture(KAMERA_NO, cv2.CAP_DSHOW)
    if not kamera.isOpened():
        kamera = cv2.VideoCapture(KAMERA_NO)
    if not kamera.isOpened():
        print("Kamera açılamadı. Başka bir uygulama (ör. Android emülatörü) kamerayı kullanıyor olabilir.")
        return
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    pencere = "Stil Analiz - Canli Goruntu Isleme"
    cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
    aktif_mod = ord("1")
    son_zaman = 0
    fps, onceki = 0.0, time.time()
    mesaj, mesaj_bitis = "", 0.0
    print(__doc__)

    while True:
        ok, kare = kamera.read()
        if not ok:
            print("Kameradan görüntü alınamadı.")
            break
        kare = cv2.flip(kare, 1)  # ayna görüntüsü
        oran = GORUNTU_GENISLIGI / kare.shape[1]
        kare = cv2.resize(kare, (GORUNTU_GENISLIGI, int(kare.shape[0] * oran)))

        zaman_ms = max(son_zaman + 1, int(time.monotonic() * 1000))
        son_zaman = zaman_ms

        try:
            if aktif_mod == ord("1"):
                gorsel, olcumler, palet = mod_orijinal(kare)
            elif aktif_mod == ord("2"):
                gorsel, olcumler, palet = mod_onisleme(kare)
            elif aktif_mod == ord("3"):
                _, maske = poz_tespit(kare, zaman_ms)
                gorsel, olcumler, palet = mod_segmentasyon(kare, maske)
            elif aktif_mod == ord("4"):
                noktalar, maske = poz_tespit(kare, zaman_ms)
                gorsel, olcumler, palet = mod_vucut(kare, noktalar, maske)
            elif aktif_mod == ord("5"):
                gorsel, olcumler, palet = mod_renk(kare, yuz_tespit(kare, zaman_ms))
            else:
                gorsel, olcumler, palet = mod_kenar(kare)
        except Exception as hata:  # gösterim sırasında program çökmesin
            gorsel, olcumler, palet = kare, [("Hata", str(hata)[:40])], []

        simdi = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(simdi - onceki, 1e-6))
        onceki = simdi
        if simdi > mesaj_bitis:
            mesaj = ""

        panel = panel_ciz(gorsel.shape[0], aktif_mod, olcumler, palet, fps, mesaj)
        cv2.imshow(pencere, np.hstack([gorsel, panel]))

        tus = cv2.waitKey(1) & 0xFF
        if tus in (ord("q"), ord("Q"), 27):
            break
        if tus in MODLAR:
            aktif_mod = tus
        if tus in (ord("s"), ord("S")):
            mesaj = "Analiz ediliyor…"
            try:
                mesaj = kaydet_ve_analiz_et(kare)
            except Exception as hata:
                mesaj = f"Hata: {str(hata)[:30]}"
            mesaj_bitis = time.time() + 4
        if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
            break

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
