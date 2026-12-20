# body.py - Vücut tipi analizi (MediaPipe + OpenCV)
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp

from skin import cilt_analizi
from preprocess import clahe_uygula, dusuk_kontrast_mi
from ysa_vucut import ysa_tahmin

MODEL_YOLU = str(Path(__file__).parent / "models" / "pose_landmarker_full.task")

# Sınıflandırma eşikleri (test fotoğraflarıyla ayarlanabilir)
OMUZ_KALCA_TOLERANS = 0.08   # omuz ile kalça farkı %8'den azsa "dengeli"
KUM_SAATI_BEL_ORANI = 0.78   # bel/kalça bundan küçükse bel belirgin
ELMA_BEL_ORANI = 0.92        # bel, omuz ve kalçaya bu kadar yakınsa elma tipi

# MediaPipe nokta numaraları
SOL_OMUZ, SAG_OMUZ, SOL_KALCA, SAG_KALCA = 11, 12, 23, 24

ACIKLAMALAR = {
    "Kum Saati": "Omuz ve kalça genişliği dengeli, bel belirgin şekilde ince.",
    "Dikdörtgen": "Omuz, bel ve kalça genişlikleri birbirine yakın.",
    "Armut (Üçgen)": "Kalçalar omuzlardan daha geniş.",
    "Ters Üçgen": "Omuzlar kalçalardan daha geniş.",
    "Elma (Oval)": "Bel bölgesi omuz ve kalçaya göre daha dolgun.",
}

# Modeli sunucu açılırken bir kere yüklüyoruz
_secenekler = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_YOLU),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_poses=1,
    output_segmentation_masks=True,
)
_poz_bulucu = mp.tasks.vision.PoseLandmarker.create_from_options(_secenekler)


def _hata(mesaj):
    return {"basarili": False, "hata": mesaj}


ESIK_YONTEMI = "otsu"   # "sabit" (0,5) ya da "otsu" (Hafta 10: eşik otomatik bulunur)


def _siluet_maskesi(maske_float, yontem=None):
    """Segmentasyon maskesini eşikler, temizler ve en büyük silüeti bırakır.
    Olasılık maskesi 0-255 gri görüntüye çevrilir; Otsu yöntemi histogramdaki iki tepe
    (kişi / arka plan) arasındaki en iyi eşiği kendisi seçer."""
    yontem = yontem or ESIK_YONTEMI
    gri = (np.clip(np.squeeze(maske_float), 0, 1) * 255).astype(np.uint8)
    if yontem == "otsu":
        _, maske = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, maske = cv2.threshold(gri, 127, 255, cv2.THRESH_BINARY)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)   # küçük gürültüleri sil
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek)  # küçük delikleri kapat
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not konturlar:
        return None, None
    en_buyuk = max(konturlar, key=cv2.contourArea)
    temiz = np.zeros_like(maske)
    cv2.drawContours(temiz, [en_buyuk], -1, 255, thickness=cv2.FILLED)
    return temiz, en_buyuk


def _satir_genisligi(siluet, y, merkez_x):
    """y satırında, gövde merkezinden başlayan kesintisiz silüet parçasının genişliği."""
    h, w = siluet.shape
    y = int(np.clip(y, 0, h - 1))
    satir = siluet[y] > 0
    if not satir[merkez_x]:
        return 0, merkez_x, merkez_x
    sol = merkez_x
    while sol > 0 and satir[sol - 1]:
        sol -= 1
    sag = merkez_x
    while sag < w - 1 and satir[sag + 1]:
        sag += 1
    return sag - sol, sol, sag


def _bant_olc(siluet, y1, y2, merkez_x, hangisi):
    """y1-y2 arasındaki satırlarda en geniş ('max') ya da en dar ('min') ölçümü bulur."""
    en_iyi = None
    for y in range(int(y1), int(y2) + 1):
        g, sol, sag = _satir_genisligi(siluet, y, merkez_x)
        if g <= 0:
            continue
        if (en_iyi is None
                or (hangisi == "max" and g > en_iyi[0])
                or (hangisi == "min" and g < en_iyi[0])):
            en_iyi = (g, sol, sag, int(np.clip(y, 0, siluet.shape[0] - 1)))
    return en_iyi


def _siniflandir(omuz, bel, kalca):
    omuz_kalca = omuz / kalca
    bel_kalca = bel / kalca
    bel_omuz = bel / omuz
    if bel_kalca >= ELMA_BEL_ORANI and bel_omuz >= ELMA_BEL_ORANI:
        tip = "Elma (Oval)"
    elif abs(omuz_kalca - 1) <= OMUZ_KALCA_TOLERANS:
        tip = "Kum Saati" if bel_kalca <= KUM_SAATI_BEL_ORANI else "Dikdörtgen"
    elif omuz_kalca > 1:
        tip = "Ters Üçgen"
    else:
        tip = "Armut (Üçgen)"
    return tip, omuz_kalca, bel_kalca


def vucut_analizi(goruntu, cizim):
    """goruntu: analiz edilecek BGR fotoğraf, cizim: üstüne işaret çizilecek kopya."""
    h, w = goruntu.shape[:2]

    # 1) MediaPipe ile vücut noktaları ve segmentasyon maskesi
    # Karanlık / düşük kontrastlı fotoğrafta poz bulmayı kolaylaştırmak için CLAHE (Hafta 10).
    # Yalnızca nokta ve maske bulmada kullanılır; ölçümler aynı geometriden yapılır.
    tespit_goruntusu = clahe_uygula(goruntu) if dusuk_kontrast_mi(goruntu) else goruntu
    rgb = cv2.cvtColor(tespit_goruntusu, cv2.COLOR_BGR2RGB)
    mp_goruntu = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    sonuc = _poz_bulucu.detect(mp_goruntu)

    if not sonuc.pose_landmarks:
        return _hata("Fotoğrafta insan bulunamadı. Tam boy, önden bir fotoğraf deneyin.")

    noktalar = sonuc.pose_landmarks[0]

    def piksel(i):
        return np.array([noktalar[i].x * w, noktalar[i].y * h])

    def gorunur(i):
        v = noktalar[i].visibility
        return v is None or v > 0.5

    if not all(gorunur(i) for i in (SOL_OMUZ, SAG_OMUZ, SOL_KALCA, SAG_KALCA)):
        return _hata("Omuzlar ve kalçalar net görünmüyor. Tam boy fotoğraf kullanın.")

    if not sonuc.segmentation_masks:
        return _hata("Silüet çıkarılamadı.")

    # 2) OpenCV ile silüeti temizle
    siluet, kontur = _siluet_maskesi(sonuc.segmentation_masks[0].numpy_view())
    if siluet is None:
        return _hata("Silüet çıkarılamadı.")

    # 3) Omuz, bel ve kalça hizalarında genişlik ölç
    omuz_orta = (piksel(SOL_OMUZ) + piksel(SAG_OMUZ)) / 2
    kalca_orta = (piksel(SOL_KALCA) + piksel(SAG_KALCA)) / 2
    govde = kalca_orta[1] - omuz_orta[1]
    if govde < 20:
        return _hata("Vücut çok küçük görünüyor, daha yakından çekin.")
    merkez_x = int(np.clip((omuz_orta[0] + kalca_orta[0]) / 2, 0, w - 1))

    omuz = _bant_olc(siluet, omuz_orta[1] + 0.02 * govde, omuz_orta[1] + 0.12 * govde, merkez_x, "max")
    bel = _bant_olc(siluet, omuz_orta[1] + 0.50 * govde, omuz_orta[1] + 0.90 * govde, merkez_x, "min")
    kalca = _bant_olc(siluet, kalca_orta[1] - 0.05 * govde, kalca_orta[1] + 0.25 * govde, merkez_x, "max")

    if not (omuz and bel and kalca):
        return _hata("Ölçüm yapılamadı. Kollar gövdeden hafif ayrık, önden bir fotoğraf deneyin.")

    # 4) Oranlara göre vücut tipi
    tip, omuz_kalca, bel_kalca = _siniflandir(omuz[0], bel[0], kalca[0])

    # 5) Sonucu fotoğrafın üstüne çiz
    pembe = np.array([180, 105, 255], dtype=np.float32)
    alan = siluet > 0
    cizim[alan] = (cizim[alan] * 0.6 + pembe * 0.4).astype(np.uint8)
    cv2.drawContours(cizim, [kontur], -1, (255, 255, 255), 2)
    for (g, sol, sag, y), ad, renk in [(omuz, "Omuz", (255, 200, 0)),
                                       (bel, "Bel", (0, 255, 255)),
                                       (kalca, "Kalca", (0, 140, 255))]:
        cv2.line(cizim, (int(sol), int(y)), (int(sag), int(y)), renk, 3)
        cv2.putText(cizim, f"{ad}: {g}px", (int(sol), max(int(y) - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2)
    for i in (SOL_OMUZ, SAG_OMUZ, SOL_KALCA, SAG_KALCA):
        x, y = piksel(i)
        cv2.circle(cizim, (int(x), int(y)), 6, (0, 0, 255), -1)

    return {
        "basarili": True,
        "hata": None,
        "tip": tip,
        "aciklama": ACIKLAMALAR[tip],
        "omuz_px": int(omuz[0]),
        "bel_px": int(bel[0]),
        "kalca_px": int(kalca[0]),
        "omuz_kalca": round(float(omuz_kalca), 2),
        "bel_kalca": round(float(bel_kalca), 2),
        # Hafta 11: aynı oranlarla eğitilmiş YSA'nın ikinci görüşü (model dosyası yoksa None)
        "ysa": ysa_tahmin(float(omuz_kalca), float(bel_kalca), float(bel[0] / omuz[0])),
        "clahe_kullanildi": tespit_goruntusu is not goruntu,
    }

def bas_bolgesi(goruntu):
    """Tam boy fotoğrafta başın bulunduğu kareyi döndürür (x1, y1, x2, y2).
    Uzaktan çekilen fotoğrafta yüz küçük kaldığı için ten analizi yapılamaz;
    bu kutu kırpılıp büyütülerek ten analizine gönderilir."""
    h, w = goruntu.shape[:2]
    rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)
    sonuc = _poz_bulucu.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not sonuc.pose_landmarks:
        return None
    n = sonuc.pose_landmarks[0]

    def p(i):
        return np.array([n[i].x * w, n[i].y * h])

    burun = p(0)
    kulak_genisligi = np.linalg.norm(p(7) - p(8))
    omuz_genisligi = np.linalg.norm(p(SOL_OMUZ) - p(SAG_OMUZ))
    bas = max(kulak_genisligi * 1.6, omuz_genisligi * 0.75, 24)
    x1 = int(max(burun[0] - bas * 0.75, 0))
    x2 = int(min(burun[0] + bas * 0.75, w))
    y1 = int(max(burun[1] - bas * 1.0, 0))
    y2 = int(min(burun[1] + bas * 0.8, h))
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None
    # Yüzün kendisi: burun merkezli, genişliği kulaklar arası mesafe kadar
    yw = max(kulak_genisligi * 1.05, omuz_genisligi * 0.33, 10)
    yuz = (int(burun[0] - yw / 2), int(burun[1] - yw * 0.6), int(yw), int(yw * 1.2))
    return (x1, y1, x2, y2), yuz


def uzak_yuzden_cilt(islenmis, cizim):
    """Tam boy fotoğrafta yüz çok küçükse: başı poz noktalarıyla bul,
    kırp, 4 kata kadar büyüt (INTER_CUBIC) ve ten analizini o kırpıntıda yap."""
    bolge = bas_bolgesi(islenmis)
    if bolge is None:
        return None
    (x1, y1, x2, y2), (fx, fy, fw, fh) = bolge
    kirpinti = islenmis[y1:y2, x1:x2]
    kat = min(4.0, 480 / max(kirpinti.shape[:2]))
    kat = max(kat, 1.0)
    buyuk = cv2.resize(kirpinti, None, fx=kat, fy=kat, interpolation=cv2.INTER_CUBIC)
    buyuk_cizim = buyuk.copy()
    sonuc = cilt_analizi(buyuk, buyuk_cizim)
    if not sonuc.get("basarili"):
        # Haar büyütülmüş yüzü de bulamazsa: yüzün yerini poz noktalarından hesapla
        yuz_kutusu = ((fx - x1) * kat, (fy - y1) * kat, fw * kat, fh * kat)
        buyuk_cizim = buyuk.copy()
        sonuc = cilt_analizi(buyuk, buyuk_cizim, yuz_kutusu)
    if sonuc.get("basarili"):
        # Büyütülmüş çizimi küçültüp asıl fotoğraftaki yerine koy
        cizim[y1:y2, x1:x2] = cv2.resize(buyuk_cizim, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
        cv2.rectangle(cizim, (x1, y1), (x2, y2), (0, 200, 255), 2)
        sonuc["not"] = "Yüz uzakta olduğu için tam boy fotoğraftan kırpılıp büyütülerek analiz edildi."
    return sonuc
