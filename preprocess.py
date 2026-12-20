# preprocess.py - Görüntü ön işleme adımları (OpenCV)
import base64
import cv2
import numpy as np


def boyutlandir(goruntu, max_kenar=1080):
    """Fotoğrafın uzun kenarını en fazla 1080 piksel yapar (hız için)."""
    h, w = goruntu.shape[:2]
    oran = max_kenar / max(h, w)
    if oran < 1:
        goruntu = cv2.resize(goruntu, (int(w * oran), int(h * oran)), interpolation=cv2.INTER_AREA)
    return goruntu


def gri_dunya_beyaz_dengesi(goruntu):
    """Gray World algoritması: Ortamın ışık rengini dengeler.
    Varsayım: Bir fotoğrafın renk ortalaması gri olmalıdır."""
    g = goruntu.astype(np.float32)
    ort_b = max(g[:, :, 0].mean(), 1e-6)
    ort_g = max(g[:, :, 1].mean(), 1e-6)
    ort_r = max(g[:, :, 2].mean(), 1e-6)
    gri = (ort_b + ort_g + ort_r) / 3
    g[:, :, 0] *= gri / ort_b
    g[:, :, 1] *= gri / ort_g
    g[:, :, 2] *= gri / ort_r
    return np.clip(g, 0, 255).astype(np.uint8)


def gurultu_azalt(goruntu):
    """Hafif Gauss bulanıklığı ile gürültüyü azaltır."""
    return cv2.GaussianBlur(goruntu, (3, 3), 0)


def dusuk_kontrast_mi(goruntu, esik=40):
    """Parlaklık kanalının standart sapması düşükse ya da görüntü karanlıksa True."""
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    return float(gri.std()) < esik or float(gri.mean()) < 70


def clahe_uygula(goruntu, clip_limit=2.0, izgara=(8, 8)):
    """CLAHE (Hafta 10): görüntüyü 8x8 ızgaraya bölüp her parçada ayrı kontrast ayarı yapar.
    Renkler bozulmasın diye yalnızca Lab uzayının L (parlaklık) kanalına uygulanır."""
    lab = cv2.cvtColor(goruntu, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    L = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=izgara).apply(L)
    return cv2.cvtColor(cv2.merge([L, a, b]), cv2.COLOR_LAB2BGR)


def on_isle(goruntu):
    """Tüm ön işleme adımlarını sırayla uygular."""
    goruntu = boyutlandir(goruntu)
    goruntu = gri_dunya_beyaz_dengesi(goruntu)
    goruntu = gurultu_azalt(goruntu)
    return goruntu


def base64_yap(goruntu):
    """Görüntüyü telefona gönderebilmek için metne (base64) çevirir."""
    _, tampon = cv2.imencode(".jpg", goruntu, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(tampon).decode("ascii")