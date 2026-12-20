# renk.py - Yakın yüz fotoğrafıyla gelişmiş renk analizi
# MediaPipe Face Landmarker (478 yüz noktası + iris) ve OpenCV ile:
#   1) Fotoğraf kalite kontrolü (bulanıklık, ışık)
#   2) Ten rengi (yanaklar + alın, YCrCb cilt maskesi, Lab, ITA)
#   3) Saç rengi (alın üstü bölge, K-means kümeleme)
#   4) Göz rengi (iris halkası)
#   5) Ten-saç kontrastı ve renk mevsimi
#   6) Sanal drapaj için oval yüz kesiti
import base64
from pathlib import Path

import cv2
import numpy as np

from skin import _ten_tonu, _alt_ton

MODEL_YOLU = str(Path(__file__).parent / "models" / "face_landmarker.task")

# MediaPipe yüz noktası numaraları
YUZ_OVALI = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]
SOL_YANAK, SAG_YANAK, ALIN, ALIN_UST = 50, 280, 151, 10
ALIN_SOL, ALIN_SAG = 103, 332
IRISLER = [(468, 469), (473, 474)]  # (iris merkezi, iris kenarı)

_bulucu = None


def _yuz_bulucu():
    """Modeli ilk kullanımda bir kere yükler."""
    global _bulucu
    if _bulucu is None:
        import mediapipe as mp
        secenekler = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_YOLU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
        )
        _bulucu = mp.tasks.vision.FaceLandmarker.create_from_options(secenekler)
    return _bulucu


def yuz_noktalari(goruntu):
    """478 yüz noktasını piksel koordinatı olarak döndürür (bulunamazsa None)."""
    import mediapipe as mp
    h, w = goruntu.shape[:2]
    rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)
    sonuc = _yuz_bulucu().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not sonuc.face_landmarks:
        return None
    return np.array([[n.x * w, n.y * h] for n in sonuc.face_landmarks[0]], dtype=np.float32)


# ---------------- Yardımcı fonksiyonlar ----------------

def _nokta(p):
    return int(round(p[0])), int(round(p[1]))


def _daire_pikselleri(goruntu, merkez, yaricap, ic_yaricap=0.0):
    """Bir daire (veya halka) içindeki pikselleri Nx3 BGR olarak döndürür."""
    maske = np.zeros(goruntu.shape[:2], np.uint8)
    cv2.circle(maske, _nokta(merkez), max(int(yaricap), 1), 255, -1)
    if ic_yaricap > 0:
        cv2.circle(maske, _nokta(merkez), int(ic_yaricap), 0, -1)
    return goruntu[maske > 0]


def _cilt_mi(pikseller):
    """YCrCb uzayında cilt rengi aralığındaki pikseller için True döndürür."""
    ycrcb = cv2.cvtColor(pikseller.reshape(-1, 1, 3), cv2.COLOR_BGR2YCrCb).reshape(-1, 3)
    return ((ycrcb[:, 1] >= 133) & (ycrcb[:, 1] <= 173) &
            (ycrcb[:, 2] >= 77) & (ycrcb[:, 2] <= 127))


def _lab(pikseller):
    """BGR pikselleri gerçek Lab değerlerine çevirir (L: 0-100)."""
    return cv2.cvtColor(pikseller.reshape(-1, 1, 3).astype(np.float32) / 255.0,
                        cv2.COLOR_BGR2Lab).reshape(-1, 3)


def _hex(bgr):
    b, g, r = [int(v) for v in bgr]
    return "#{:02X}{:02X}{:02X}".format(r, g, b)


def _base64(goruntu, uzanti=".jpg"):
    _, tampon = cv2.imencode(uzanti, goruntu)
    return base64.b64encode(tampon).decode("ascii")


# ---------------- Analiz adımları ----------------

def kalite_kontrol(goruntu, yuz_kutusu):
    """Yüz bölgesinde netlik (Laplacian varyansı) ve parlaklık ölçer."""
    x, y, w, h = yuz_kutusu
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    bolge = gri[max(y, 0):y + h, max(x, 0):x + w]
    if bolge.size == 0:
        bolge = gri
    keskinlik = float(cv2.Laplacian(bolge, cv2.CV_64F).var())
    parlaklik = float(bolge.mean())

    uyarilar = []
    if keskinlik < 40:
        uyarilar.append("Fotoğraf bulanık görünüyor, sonuç daha az güvenilir olabilir.")
    if parlaklik < 70:
        uyarilar.append("Fotoğraf karanlık. Gün ışığında, pencereye dönük çekmeyi dene.")
    elif parlaklik > 200:
        uyarilar.append("Fotoğraf çok parlak. Doğrudan güneş veya flaş kullanma.")
    if w < 120:
        uyarilar.append("Yüz küçük görünüyor. Daha yakından çekersen sonuç iyileşir.")
    isik = isik_rengi_sapmasi(goruntu)
    if isik["uyari"]:
        uyarilar.append(isik["uyari"])

    return {"keskinlik": round(keskinlik, 1), "parlaklik": round(parlaklik, 1), "uyarilar": uyarilar,
            "isik_sapmasi": isik}


def isik_rengi_sapmasi(goruntu):
    """Ortam ışığının rengini tahmin eder (Gray World varsayımı + CIELab).
    Bütün fotoğrafın ortalama rengi griye yakın olmalıdır; Lab'da a* (yeşil-kırmızı) ve
    b* (mavi-sarı) ortalamaları 0'dan belirgin şekilde saparsa ışık renklidir ve ten rengi
    olduğundan farklı ölçülebilir. OpenCV 8 bit Lab'da nötr değer 128'dir."""
    lab = cv2.cvtColor(goruntu, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    a = float(lab[:, 1].mean() - 128)
    b = float(lab[:, 2].mean() - 128)
    uyari = None
    if b > 14:
        uyari = "Işık sarı/turuncu (ampul ışığı gibi). Ten olduğundan sıcak ölçülebilir; gün ışığında tekrar çek."
    elif b < -10:
        uyari = "Işık mavi/soğuk (gölge, ekran ya da beyaz LED). Ten olduğundan soğuk ölçülebilir; gün ışığında tekrar çek."
    elif a > 12:
        uyari = "Işık pembe/kırmızı tonlu. Alt ton yanlış ölçülebilir; beyaz ışıkta tekrar çek."
    elif a < -8:
        uyari = "Işık yeşil tonlu (floresan lamba gibi). Ten rengi yanlış ölçülebilir; gün ışığında tekrar çek."
    return {"a": round(a, 1), "b": round(b, 1), "uyari": uyari}


def _cilt_analizi(goruntu, nk, yuz_genislik, cizim):
    yaricap = yuz_genislik * 0.07
    parcalar = []
    for i in (SOL_YANAK, SAG_YANAK, ALIN):
        parcalar.append(_daire_pikselleri(goruntu, nk[i], yaricap))
        cv2.circle(cizim, _nokta(nk[i]), int(yaricap), (0, 255, 0), 2)
    pikseller = np.concatenate(parcalar)

    cilt = _cilt_mi(pikseller)
    if cilt.sum() >= 50:
        pikseller = pikseller[cilt]

    L, a, b = [float(v) for v in np.median(_lab(pikseller), axis=0)]
    ita = float(np.degrees(np.arctan2(L - 50, b)))
    alt_ton, aci = _alt_ton(a, b)
    return {
        "ten_tonu": _ten_tonu(ita),
        "alt_ton": alt_ton,
        "ita": round(ita, 1),
        "renk_acisi": round(aci, 1),
        "renk_hex": _hex(np.median(pikseller, axis=0)),
        "L": round(L, 1),
        "lab": [round(L, 1), round(a, 1), round(b, 1)],
    }


def _sac_rengi_adi(L, a, b):
    if a > 14 and L > 28:
        return "Kızıl / bakır"
    if L < 22:
        return "Siyah"
    if L < 35:
        return "Koyu kahve"
    if L < 50:
        return "Kahverengi"
    if L < 65:
        return "Kumral / açık kahve"
    return "Sarı / açık"


def _sac_analizi(goruntu, nk, yuz_yukseklik, cilt_lab, cizim):
    H, W = goruntu.shape[:2]
    ust_y = nk[ALIN_UST][1]
    x1 = int(max(min(nk[ALIN_SOL][0], nk[ALIN_SAG][0]), 0))
    x2 = int(min(max(nk[ALIN_SOL][0], nk[ALIN_SAG][0]), W))
    y1 = int(max(ust_y - 0.22 * yuz_yukseklik, 0))
    y2 = int(max(ust_y - 0.03 * yuz_yukseklik, 0))
    if x2 - x1 < 10 or y2 - y1 < 5:
        return {"bulundu": False, "aciklama": "Saç bölgesi fotoğrafın dışında kalıyor."}

    cv2.rectangle(cizim, (x1, y1), (x2, y2), (255, 140, 0), 2)
    pikseller = goruntu[y1:y2, x1:x2].reshape(-1, 3)
    if len(pikseller) < 80:
        return {"bulundu": False, "aciklama": "Saç bölgesi çok küçük."}

    # K-means ile bölgeyi 2 renk kümesine ayır
    veri = pikseller.astype(np.float32)
    kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, etiketler, _ = cv2.kmeans(veri, 2, None, kriter, 3, cv2.KMEANS_PP_CENTERS)
    etiketler = etiketler.ravel()

    # Her kümenin Lab rengini ve tene uzaklığını (Delta E) hesapla
    kumeler = []
    for k in range(2):
        kp = pikseller[etiketler == k]
        if len(kp) == 0:
            continue
        lab = np.median(_lab(kp), axis=0)
        delta_e = float(np.linalg.norm(lab - cilt_lab))
        kumeler.append((len(kp), delta_e, kp, lab))
    kumeler.sort(key=lambda t: t[0], reverse=True)  # kalabalıktan aza

    # En kalabalık küme alın derisi ise (tene çok yakın) diğer kümeyi al
    secilen = kumeler[0]
    if secilen[1] < 12 and len(kumeler) > 1:
        secilen = kumeler[1]
    if secilen[1] < 12:
        return {"bulundu": False, "aciklama": "Saç net görünmüyor (başörtüsü, şapka veya kısa saç olabilir)."}

    _, delta_e, sac_pikselleri, (L, a, b) = secilen
    return {
        "bulundu": True,
        "renk_adi": _sac_rengi_adi(float(L), float(a), float(b)),
        "renk_hex": _hex(np.median(sac_pikselleri, axis=0)),
        "L": round(float(L), 1),
    }


def _goz_rengi_adi(L, a, b):
    if b < -2:
        return "Mavi / gri"
    if a < -2:
        return "Yeşil"
    if L < 30:
        return "Koyu kahve"
    if L < 45:
        return "Kahverengi"
    return "Ela / açık kahve"


def _goz_analizi(goruntu, nk, cizim):
    if len(nk) < 478:
        return {"bulundu": False}
    secilen = []
    for merkez_i, kenar_i in IRISLER:
        merkez = nk[merkez_i]
        r = float(np.linalg.norm(nk[kenar_i] - merkez))
        if r < 2:
            continue
        # Göz bebeğini (orta) dışarıda bırakan iris halkası
        pk = _daire_pikselleri(goruntu, merkez, r * 0.9, r * 0.35)
        lab = _lab(pk)
        uygun = (lab[:, 0] > 8) & (lab[:, 0] < 85)  # parlama ve kirpik gölgesini at
        secilen.append(pk[uygun])
        cv2.circle(cizim, _nokta(merkez), max(int(r), 2), (0, 255, 255), 1)

    if not secilen or sum(len(s) for s in secilen) < 12:
        return {"bulundu": False}
    pikseller = np.concatenate(secilen)
    L, a, b = [float(v) for v in np.median(_lab(pikseller), axis=0)]
    return {
        "bulundu": True,
        "renk_adi": _goz_rengi_adi(L, a, b),
        "renk_hex": _hex(np.median(pikseller, axis=0)),
        "L": round(L, 1),
    }


def _kontrast(cilt_L, sac):
    if not sac.get("bulundu"):
        return "Orta", None
    fark = abs(cilt_L - sac["L"])
    if fark > 45:
        return "Yüksek", round(fark, 1)
    if fark > 25:
        return "Orta", round(fark, 1)
    return "Düşük", round(fark, 1)


def mevsim_belirle(alt_ton, ita, kontrast):
    """Alt ton + ten derinliği + kontrast ile 4 mevsimden birini seçer."""
    if alt_ton == "Sıcak":
        return "İlkbahar" if ita > 41 else "Sonbahar"
    if alt_ton == "Soğuk":
        return "Kış" if (kontrast == "Yüksek" or ita <= 28) else "Yaz"
    if kontrast == "Yüksek":
        return "Kış"
    return "Yaz" if ita > 41 else "Sonbahar"


def yuz_kesiti(goruntu, nk, hedef_yukseklik=360):
    """Sanal drapaj için yüzü (saçla birlikte) oval ve kenarları yumuşak keser. Saydam PNG."""
    H, W = goruntu.shape[:2]
    x, y, w, h = cv2.boundingRect(nk[YUZ_OVALI].astype(np.int32))
    x1, x2 = max(int(x - 0.15 * w), 0), min(int(x + w + 0.15 * w), W)
    y1, y2 = max(int(y - 0.30 * h), 0), min(int(y + h + 0.08 * h), H)
    kesit = goruntu[y1:y2, x1:x2]
    kh, kw = kesit.shape[:2]

    maske = np.zeros((kh, kw), np.uint8)
    cv2.ellipse(maske, (kw // 2, kh // 2), (kw // 2 - 2, kh // 2 - 2), 0, 0, 360, 255, -1)
    maske = cv2.GaussianBlur(maske, (0, 0), sigmaX=max(kw, kh) * 0.02)

    bgra = cv2.cvtColor(kesit, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = maske
    oran = hedef_yukseklik / kh
    bgra = cv2.resize(bgra, (max(int(kw * oran), 1), hedef_yukseklik), interpolation=cv2.INTER_AREA)
    return _base64(bgra, ".png")


def _renk_seridi(cizim, ornekler):
    """Görüntünün altına Ten / Saç / Göz renk örneklerini ekler."""
    h, w = cizim.shape[:2]
    serit = np.full((80, w, 3), 245, np.uint8)
    x = 15
    for ad, hex_kod in ornekler:
        r, g, b = int(hex_kod[1:3], 16), int(hex_kod[3:5], 16), int(hex_kod[5:7], 16)
        cv2.rectangle(serit, (x, 15), (x + 50, 65), (b, g, r), -1)
        cv2.rectangle(serit, (x, 15), (x + 50, 65), (90, 90, 90), 1)
        cv2.putText(serit, ad, (x + 58, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 2)
        x += 150
    return np.vstack([cizim, serit])


def renk_analizi_noktalarla(goruntu, nk):
    """Yüz noktaları bilinen bir fotoğrafta tüm renk analizini yapar."""
    oval = nk[YUZ_OVALI].astype(np.int32)
    x, y, w, h = cv2.boundingRect(oval)
    if w < 40 or h < 40:
        return {"basarili": False, "hata": "Yüz çok küçük. Yüzünü kadraja yakın çek."}

    cizim = goruntu.copy()
    kalite = kalite_kontrol(goruntu, (x, y, w, h))
    cilt = _cilt_analizi(goruntu, nk, w, cizim)
    sac = _sac_analizi(goruntu, nk, h, np.array(cilt["lab"], np.float32), cizim)
    goz = _goz_analizi(goruntu, nk, cizim)
    kontrast, fark = _kontrast(cilt["L"], sac)
    mevsim = mevsim_belirle(cilt["alt_ton"], cilt["ita"], kontrast)

    aciklama = (f"Cildin {cilt['alt_ton'].lower()} alt tonlu ve {cilt['ten_tonu'].lower()} tonda. "
                f"Saç ile ten arasındaki kontrast {kontrast.lower()}. "
                f"Bu özellikler {mevsim} renk grubuna uyuyor.")

    cv2.polylines(cizim, [oval], True, (255, 255, 255), 2)
    ornekler = [("Ten", cilt["renk_hex"])]
    if sac.get("bulundu"):
        ornekler.append(("Sac", sac["renk_hex"]))
    if goz.get("bulundu"):
        ornekler.append(("Goz", goz["renk_hex"]))
    cizim = _renk_seridi(cizim, ornekler)

    return {
        "basarili": True,
        "hata": None,
        "kalite": kalite,
        "cilt": cilt,
        "sac": sac,
        "goz": goz,
        "kontrast": kontrast,
        "kontrast_farki": fark,
        "mevsim": mevsim,
        "aciklama": aciklama,
        "yuz_kesiti": yuz_kesiti(goruntu, nk),
        "islenmis_goruntu": _base64(cizim),
    }


def renk_analizi(goruntu):
    if not Path(MODEL_YOLU).exists():
        return {"basarili": False,
                "hata": "Yüz modeli bulunamadı. Sunucudaki models klasörüne face_landmarker.task dosyasını indir."}
    nk = yuz_noktalari(goruntu)
    if nk is None:
        return {"basarili": False,
                "hata": "Yüz bulunamadı. Yüzünün net ve önden göründüğü yakın bir fotoğraf dene."}
    return renk_analizi_noktalarla(goruntu, nk)
