# analiz_hatti.py - Güvenilir analiz hattı (canlı demo ve testler ortak kullanır)
"""
Etiketten önce ölçüm kalitesini garanti etmek için:
  1) kalite_raporu      : ışık, aşırı/az pozlama, bulanıklık, arka plan karmaşası
  2) yuz_cilt_maskesi   : yüz ovali; gözler, kaşlar, dudaklar ve saç çizgisi HARİÇ
  3) ten_olc            : beyaz dengesi sonrası LAB + HSV ile alt ton, derinlik, kontrast
  4) GovdeOrtalayici    : eğim düzeltme + mesafeden bağımsız oranlar + çoklu kare ortalaması
  5) guven_skoru        : kalite × kararlılık × karar sınırına uzaklık
"""
from collections import deque

import cv2
import numpy as np

# ---------------- MediaPipe yüz noktası grupları ----------------
SOL_GOZ = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
SAG_GOZ = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
SOL_KAS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
SAG_KAS = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
DUDAK = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
YUZ_OVALI = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]

# Vücut tipi karar eşikleri (body.py ile aynı)
OMUZ_KALCA_TOLERANS = 0.08
KUM_SAATI_BEL_ORANI = 0.78
ELMA_BEL_ORANI = 0.92


def _sinirla(x, a=0.0, b=1.0):
    return float(min(max(x, a), b))


# =====================================================================
# 1) Kalite kontrolü
# =====================================================================
def kalite_raporu(bgr, kisi_maskesi=None):
    """Analiz öncesi fotoğraf kalitesi. Her ölçüt 0-1 arası puan + Türkçe uyarı."""
    kucuk = cv2.resize(bgr, (320, int(320 * bgr.shape[0] / bgr.shape[1])))
    gri = cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY)

    parlaklik = float(gri.mean())
    asiri = float((gri > 245).mean())          # patlamış (beyaz) alan oranı
    karanlik = float((gri < 15).mean())         # simsiyah alan oranı
    netlik = float(cv2.Laplacian(gri, cv2.CV_64F).var())
    b, g, r = [float(v) for v in kucuk.reshape(-1, 3).mean(0)]
    renk_sapmasi = (max(b, g, r) - min(b, g, r)) / max(parlaklik, 1)

    # Arka plan karmaşası: kişi dışındaki alanda kenar yoğunluğu
    kenar = cv2.Canny(gri, 60, 150) > 0
    if kisi_maskesi is not None:
        m = cv2.resize((kisi_maskesi > 0.5).astype(np.uint8), (kucuk.shape[1], kucuk.shape[0])) > 0
        arka = kenar[~m] if (~m).sum() > 100 else kenar.ravel()
    else:
        arka = kenar.ravel()
    karmasa = float(arka.mean())

    puan_isik = _sinirla(1 - abs(parlaklik - 135) / 95) * _sinirla(1 - 4 * max(asiri - 0.03, 0))
    puan_net = _sinirla((netlik - 15) / 120)
    puan_arka = _sinirla(1 - (karmasa - 0.05) / 0.15)
    puan_renk = _sinirla(1 - (renk_sapmasi - 0.10) / 0.35)

    uyarilar = []
    if parlaklik < 70 or karanlik > 0.25:
        uyarilar.append("Ortam karanlık")
    elif parlaklik > 200 or asiri > 0.15:
        uyarilar.append("Işık çok sert / arkadan geliyor")
    if puan_net < 0.35:
        uyarilar.append("Görüntü bulanık")
    if puan_arka < 0.4:
        uyarilar.append("Arka plan karmaşık")
    if puan_renk < 0.4:
        uyarilar.append("Işık renkli (sarı/mavi)")

    genel = 0.4 * puan_isik + 0.3 * puan_net + 0.15 * puan_arka + 0.15 * puan_renk
    return {
        "isik": round(puan_isik, 2), "netlik": round(puan_net, 2),
        "arka_plan": round(puan_arka, 2), "renk_dengesi": round(puan_renk, 2),
        "genel": round(genel, 2), "parlaklik": round(parlaklik, 1),
        "laplacian": round(netlik, 1), "uyarilar": uyarilar,
    }


def gri_dunya(bgr, haric=None, guc=1.0):
    """Gray World beyaz dengesi.
    haric: ortalamaya katılmayacak alan (ör. yüz). Yüz kareyi kaplıyorsa klasik Gray World
    teni griye çeker; bu yüzden ışık rengi yüz DIŞINDAKİ alandan tahmin edilir.
    guc: 0 = düzeltme yok, 1 = tam düzeltme."""
    g = bgr.astype(np.float32)
    pikseller = g[haric == 0] if haric is not None and (haric == 0).sum() > 500 else g.reshape(-1, 3)
    ort = pikseller.mean(0) + 1e-6
    kazanc = 1 + guc * (ort.mean() / ort - 1)
    return np.clip(g * kazanc, 0, 255).astype(np.uint8)


# =====================================================================
# 2) Yüz cilt maskesi (saç, göz, kaş ve dudak hariç)
# =====================================================================
def yuz_cilt_maskesi(sekil, nk):
    h, w = sekil[:2]
    maske = np.zeros((h, w), np.uint8)
    oval = nk[YUZ_OVALI].astype(np.int32)
    cv2.fillPoly(maske, [oval], 255)

    x, y, yw, yh = cv2.boundingRect(oval)
    # Saç çizgisi: ovalin üst %18'i saç/kakül karışabilir, çıkar
    maske[: int(y + 0.18 * yh), :] = 0
    # Göz, kaş ve dudakları biraz genişleterek çıkar
    haric = np.zeros_like(maske)
    for grup in (SOL_GOZ, SAG_GOZ, SOL_KAS, SAG_KAS, DUDAK):
        cv2.fillPoly(haric, [cv2.convexHull(nk[grup].astype(np.int32))], 255)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, yw // 18) | 1,) * 2)
    haric = cv2.dilate(haric, cekirdek)
    maske[haric > 0] = 0
    # Kenarlardaki arka plan sızıntısına karşı ovali içten aşındır
    maske = cv2.erode(maske, cekirdek)
    return maske


# =====================================================================
# 3) Ten ölçümü: LAB + HSV
# =====================================================================
def _alt_ton_sinifi(aci):
    if aci >= 58:
        return "Sıcak"
    if aci <= 50:
        return "Soğuk"
    return "Nötr"


def ten_olc(bgr, maske, sac_L=None):
    """Maske içindeki cilt piksellerinden alt ton, derinlik ve kontrast ölçer."""
    # Beyaz dengesi: ışık rengini yüz dışındaki alandan tahmin et.
    # Yüz dışı alan azsa (çok yakın çekim) düzeltmeyi zayıflat.
    yuz_genis = cv2.dilate(maske, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    dis_oran = float((yuz_genis == 0).mean())
    dengeli = gri_dunya(bgr, haric=yuz_genis, guc=_sinirla((dis_oran - 0.2) * 1.5) * 0.8)
    pk = dengeli[maske > 0]
    if len(pk) < 150:
        return None

    # YCrCb ten aralığı dışını at (gölge, sakal, makyaj taşması)
    ycc = cv2.cvtColor(pk.reshape(-1, 1, 3), cv2.COLOR_BGR2YCrCb).reshape(-1, 3)
    cilt = (ycc[:, 1] >= 133) & (ycc[:, 1] <= 173) & (ycc[:, 2] >= 77) & (ycc[:, 2] <= 127)
    if cilt.sum() > 100:
        pk = pk[cilt]

    lab = cv2.cvtColor(pk.reshape(-1, 1, 3).astype(np.float32) / 255, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    # Parlama (en parlak %8) ve gölge (en koyu %12) piksellerini at
    alt, ust = np.percentile(lab[:, 0], [12, 92])
    secim = (lab[:, 0] >= alt) & (lab[:, 0] <= ust)
    lab, pk = lab[secim], pk[secim]
    hsv = cv2.cvtColor(pk.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)

    L, a, b = [float(v) for v in np.median(lab, axis=0)]
    aci = float(np.degrees(np.arctan2(b, a)))          # LAB renk açısı
    hsv_ton = float(np.median(hsv[:, 0])) * 2          # 0-360 derece
    doygunluk = float(np.median(hsv[:, 1])) / 255
    ita = float(np.degrees(np.arctan2(L - 50, b)))

    # Alt ton: LAB açısı ana ölçüt; HSV tonu ikinci görüş (sarıya yakın = sıcak)
    lab_sinif = _alt_ton_sinifi(aci)
    hsv_sinif = "Sıcak" if hsv_ton >= 22 else ("Soğuk" if hsv_ton <= 12 else "Nötr")
    alt_ton = lab_sinif
    uyum = lab_sinif == hsv_sinif
    # Karar sınırına uzaklık (derece): 50 ve 58'den ne kadar uzakta?
    sinir_payi = min(abs(aci - 50), abs(aci - 58)) if lab_sinif != "Nötr" else min(aci - 50, 58 - aci)
    dagilim = float(np.std(lab[:, 1:]))

    kontrast = None
    if sac_L is not None:
        fark = abs(L - sac_L)
        kontrast = ("Yüksek" if fark > 45 else "Orta" if fark > 25 else "Düşük", round(fark, 1))

    guven = guven_skoru(
        kararlilik=_sinirla(1 - (dagilim - 4) / 10),
        sinir_payi=_sinirla(sinir_payi / 6, 0.2),
        ek=1.0 if uyum else 0.75,
    )
    return {
        "L": round(L, 1), "a": round(a, 1), "b": round(b, 1), "aci": round(aci, 1),
        "hsv_ton": round(hsv_ton, 1), "doygunluk": round(doygunluk, 2), "ita": round(ita, 1),
        "alt_ton": alt_ton, "lab_hsv_uyumu": uyum, "kontrast": kontrast,
        "piksel": int(len(pk)), "guven": guven,
        "renk_hex": "#{2:02X}{1:02X}{0:02X}".format(*[int(v) for v in np.median(pk, axis=0)]),
    }


def sac_parlakligi(bgr, nk):
    """Alın üstündeki şeritten saçın L* değeri (kontrast için)."""
    oval = nk[YUZ_OVALI].astype(np.int32)
    x, y, w, h = cv2.boundingRect(oval)
    y1, y2 = max(int(y - 0.18 * h), 0), max(int(y - 0.02 * h), 0)
    x1, x2 = max(int(x + 0.25 * w), 0), int(x + 0.75 * w)
    bolge = bgr[y1:y2, x1:x2]
    if bolge.size < 300:
        return None
    lab = cv2.cvtColor(bolge.astype(np.float32) / 255, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    return float(np.percentile(lab[:, 0], 35))


# =====================================================================
# 4) Vücut oranları: eğim düzeltme + çoklu kare ortalaması
# =====================================================================
def siniflandir(omuz_kalca, bel_kalca, bel_omuz):
    if bel_kalca >= ELMA_BEL_ORANI and bel_omuz >= ELMA_BEL_ORANI:
        return "Elma (Oval)"
    if abs(omuz_kalca - 1) <= OMUZ_KALCA_TOLERANS:
        return "Kum Saati" if bel_kalca <= KUM_SAATI_BEL_ORANI else "Dikdörtgen"
    return "Ters Üçgen" if omuz_kalca > 1 else "Armut (Üçgen)"


def karar_payi(omuz_kalca, bel_kalca, bel_omuz):
    """Ölçümün en yakın karar eşiğine uzaklığı (küçükse sonuç belirsiz)."""
    paylar = [abs(abs(omuz_kalca - 1) - OMUZ_KALCA_TOLERANS),
              abs(bel_kalca - KUM_SAATI_BEL_ORANI),
              abs(min(bel_kalca, bel_omuz) - ELMA_BEL_ORANI)]
    return min(paylar)


def egim_duzelt(maske, sol_omuz, sag_omuz):
    """Omuz çizgisini yataya getirecek şekilde maskeyi döndürür."""
    dx, dy = sag_omuz[0] - sol_omuz[0], sag_omuz[1] - sol_omuz[1]
    aci = float(np.degrees(np.arctan2(dy, dx)))
    if aci > 90:
        aci -= 180
    elif aci < -90:
        aci += 180
    merkez = tuple(((np.array(sol_omuz) + np.array(sag_omuz)) / 2).tolist())
    M = cv2.getRotationMatrix2D(merkez, aci, 1.0)
    h, w = maske.shape[:2]
    duz = cv2.warpAffine(maske, M, (w, h), flags=cv2.INTER_NEAREST)
    return duz, M, aci


def noktayi_donustur(M, p):
    return M @ np.array([p[0], p[1], 1.0])


class GovdeOrtalayici:
    """Son N karedeki oranları saklar; aykırı kareleri atıp ortanca ile karar verir."""

    def __init__(self, n=15):
        self.kayit = deque(maxlen=n)

    def sifirla(self):
        self.kayit.clear()

    def ekle(self, omuz, bel, kalca, egim):
        if min(omuz, bel, kalca) <= 0:
            return
        self.kayit.append((omuz / kalca, bel / kalca, bel / omuz, abs(egim)))

    def sonuc(self):
        if len(self.kayit) < 3:
            return None
        v = np.array(self.kayit)
        orta = np.median(v[:, :3], axis=0)
        mad = np.median(np.abs(v[:, :3] - orta), axis=0) + 1e-3
        temiz = v[np.all(np.abs(v[:, :3] - orta) <= 3 * mad, axis=1)]
        if len(temiz) < 3:
            temiz = v
        ok, bk, bo = np.median(temiz[:, :3], axis=0)
        sapma = float(np.std(temiz[:, :3], axis=0).max())
        tip = siniflandir(ok, bk, bo)
        guven = guven_skoru(
            kararlilik=_sinirla(1 - sapma / 0.06),
            sinir_payi=_sinirla(karar_payi(ok, bk, bo) / 0.05, 0.2),
            ek=_sinirla(len(temiz) / self.kayit.maxlen, 0.3) * _sinirla(1 - (temiz[:, 3].mean() - 3) / 15, 0.5),
        )
        return {"tip": tip, "omuz_kalca": float(ok), "bel_kalca": float(bk), "bel_omuz": float(bo),
                "kare": int(len(temiz)), "sapma": sapma, "guven": guven}


# =====================================================================
# 5) Güven skoru
# =====================================================================
def guven_skoru(kararlilik, sinir_payi, ek=1.0, kalite=1.0):
    """0-1 arası. 0,55 altı 'belirsiz' sayılır."""
    return round(_sinirla(kararlilik ** 0.5 * sinir_payi ** 0.5 * ek * (0.5 + 0.5 * kalite)), 2)


def guven_etiketi(g):
    if g >= 0.75:
        return "Yüksek"
    if g >= 0.55:
        return "Orta"
    return "Belirsiz"
