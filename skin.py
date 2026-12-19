# skin.py - Cilt (ten rengi) analizi (OpenCV)
import cv2
import numpy as np

# OpenCV'nin hazır yüz bulucusu (Haar Cascade)
_yuz_bulucu = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def _hata(mesaj):
    return {"basarili": False, "hata": mesaj}


def _ten_tonu(ita):
    """ITA açısına göre ten tonu sınıfı (Chardon sınıflandırması)."""
    if ita > 55:
        return "Çok açık"
    if ita > 41:
        return "Açık"
    if ita > 28:
        return "Orta (buğday)"
    if ita > 10:
        return "Esmer"
    if ita > -30:
        return "Koyu esmer"
    return "Koyu"


def _alt_ton(a, b):
    """Lab uzayındaki renk açısı: sarıya yakınsa sıcak, pembeye yakınsa soğuk."""
    aci = float(np.degrees(np.arctan2(b, a)))
    if aci >= 58:
        return "Sıcak", aci
    if aci <= 50:
        return "Soğuk", aci
    return "Nötr", aci


def _mevsim(alt_ton, ita):
    acik = ita > 41
    if alt_ton == "Sıcak":
        return "İlkbahar" if acik else "Sonbahar"
    if alt_ton == "Soğuk":
        return "Yaz" if acik else "Kış"
    return "Yaz" if acik else "Sonbahar"


def cilt_analizi(goruntu, cizim, yuz_kutusu=None):
    """yuz_kutusu verilirse (x, y, w, h) Haar ile yüz aranmaz; o kutu kullanılır.
    (Uzak fotoğrafta yüzün yeri vücut noktalarından hesaplanıp buraya verilir.)"""
    if yuz_kutusu is not None:
        x, y, w, h = [int(v) for v in yuz_kutusu]
    else:
        # 1) Yüzü bul
        gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
        gri = cv2.equalizeHist(gri)
        yuzler = _yuz_bulucu.detectMultiScale(gri, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(yuzler) == 0:
            return _hata("Yüz bulunamadı. Yüzün net göründüğü bir fotoğraf deneyin.")
        x, y, w, h = [int(v) for v in max(yuzler, key=lambda r: r[2] * r[3])]

    # 2) Alın ve yanaklardan örnek bölgeler al (göz, dudak, saç karışmasın)
    bolgeler = [
        (0.30, 0.10, 0.70, 0.25),  # alın
        (0.15, 0.50, 0.35, 0.70),  # sol yanak
        (0.65, 0.50, 0.85, 0.70),  # sağ yanak
    ]
    parcalar = []
    for x1, y1, x2, y2 in bolgeler:
        px1, py1 = x + int(x1 * w), y + int(y1 * h)
        px2, py2 = x + int(x2 * w), y + int(y2 * h)
        roi = goruntu[py1:py2, px1:px2]
        if roi.size == 0:
            continue
        parcalar.append(roi.reshape(-1, 3))
        cv2.rectangle(cizim, (px1, py1), (px2, py2), (0, 255, 0), 1)
    if not parcalar:
        return _hata("Cilt bölgesi alınamadı.")
    pikseller = np.concatenate(parcalar).astype(np.uint8)

    # 3) YCrCb uzayında cilt maskesi: gölge, kaş, saç piksellerini at
    ycrcb = cv2.cvtColor(pikseller.reshape(-1, 1, 3), cv2.COLOR_BGR2YCrCb).reshape(-1, 3)
    cilt_mi = ((ycrcb[:, 1] >= 133) & (ycrcb[:, 1] <= 173) &
               (ycrcb[:, 2] >= 77) & (ycrcb[:, 2] <= 127))
    if cilt_mi.sum() >= 30:
        pikseller = pikseller[cilt_mi]

    # 4) Lab uzayına çevir ve ortanca rengi bul
    lab = cv2.cvtColor(pikseller.reshape(-1, 1, 3).astype(np.float32) / 255.0,
                       cv2.COLOR_BGR2Lab).reshape(-1, 3)
    L, a, b = [float(v) for v in np.median(lab, axis=0)]

    # 5) ITA açısı = arctan((L - 50) / b)
    ita = float(np.degrees(np.arctan2(L - 50, b)))
    alt_ton, aci = _alt_ton(a, b)
    ten = _ten_tonu(ita)
    mevsim = _mevsim(alt_ton, ita)

    mavi, yesil, kirmizi = [int(v) for v in np.median(pikseller, axis=0)]
    renk_hex = "#{:02X}{:02X}{:02X}".format(kirmizi, yesil, mavi)

    # 6) Çizim: yüz kutusu ve ten rengi örneği
    cv2.rectangle(cizim, (x, y), (x + w, y + h), (255, 0, 255), 2)
    ust = max(y - 40, 0)
    cv2.rectangle(cizim, (x, ust), (x + 30, ust + 30), (mavi, yesil, kirmizi), -1)
    cv2.rectangle(cizim, (x, ust), (x + 30, ust + 30), (255, 255, 255), 1)
    cv2.putText(cizim, f"ITA {ita:.0f}", (x + 36, ust + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

    return {
        "basarili": True,
        "hata": None,
        "ten_tonu": ten,
        "alt_ton": alt_ton,
        "mevsim": mevsim,
        "ita": round(ita, 1),
        "renk_acisi": round(aci, 1),
        "renk_hex": renk_hex,
        "lab": [round(L, 1), round(a, 1), round(b, 1)],
    }