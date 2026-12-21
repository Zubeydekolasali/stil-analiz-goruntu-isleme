# main.py - Stil Analiz sunucusu
import traceback
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import numpy as np
import cv2

from preprocess import on_isle, boyutlandir, base64_yap, gurultu_azalt
from body import vucut_analizi, uzak_yuzden_cilt
from skin import cilt_analizi
from renk import renk_analizi
from oneri_motoru import VERI, stil_raporu, olcuden_vucut_tipi, rehber
import kesfet

app = FastAPI(title="Stil Analiz API")

# Kombin örnek fotoğrafları (gerçek insanlar, Unsplash lisanslı): /kombin-foto/kum_saati_1.jpg
app.mount("/kombin-foto", StaticFiles(directory=str(Path(__file__).parent / "kombin_fotolar")), name="kombin-foto")
# Keşfet trend fotoğrafları (Unsplash lisanslı manken ve podyum fotoğrafları): /kesfet-foto/likit-saten.jpg
# Kullanıcı fotoğrafları hiçbir zaman bu klasörlere yazılmaz; yalnızca bellekte işlenir.
app.mount("/kesfet-foto", StaticFiles(directory=str(Path(__file__).parent / "kesfet_fotolar")), name="kesfet-foto")
# Küratörlü görünüm (mevsim x durum) ve rehber kartı fotoğrafları
app.mount("/gorunum-foto", StaticFiles(directory=str(Path(__file__).parent / "gorunum_fotolar")), name="gorunum-foto")
app.mount("/rehber-foto", StaticFiles(directory=str(Path(__file__).parent / "rehber_fotolar")), name="rehber-foto")

# Gizlilik: Fotoğraflar yalnızca bellekte işlenir, diske kaydedilmez ve
# analiz bittikten sonra silinir.

GECERLI_MODLAR = ("hepsi", "vucut", "cilt")


EN_BUYUK_DOSYA = 10 * 1024 * 1024   # 10 MB üstü fotoğraf kabul edilmez (güvenlik)


async def _fotograf_oku(file: UploadFile):
    veri = await file.read()
    if len(veri) == 0:
        raise HTTPException(status_code=400, detail="Gönderilen dosya boş.")
    if len(veri) > EN_BUYUK_DOSYA:
        raise HTTPException(status_code=413, detail="Fotoğraf 10 MB'den büyük olamaz.")
    goruntu = cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR)
    if goruntu is None:
        raise HTTPException(status_code=400, detail="Gönderilen dosya bir fotoğraf değil.")
    return goruntu


@app.get("/health")
def health():
    return {"durum": "calisiyor"}


# ---------------- Görüntü işleme uç noktaları ----------------

@app.post("/analyze")
async def analyze(file: UploadFile = File(...), yuz: Optional[UploadFile] = File(None), mod: str = "hepsi"):
    """Tam boy fotoğraf analizi. mod: 'hepsi', 'vucut' veya 'cilt'.
    yuz (isteğe bağlı): ten analizi için ayrıca gönderilen yakın yüz fotoğrafı.
    Böylece vücut uzaktan, ten yakından çekilmiş fotoğraftan ölçülür."""
    if mod not in GECERLI_MODLAR:
        raise HTTPException(status_code=400, detail="Gecersiz mod. hepsi, vucut veya cilt olmali.")

    goruntu = await _fotograf_oku(file)
    yuz_goruntu = await _fotograf_oku(yuz) if yuz is not None else None
    yuz_cizim_b64 = None
    try:
        islenmis = on_isle(goruntu)
        cizim = islenmis.copy()
        vucut = vucut_analizi(islenmis, cizim) if mod in ("hepsi", "vucut") else None

        cilt = None
        if mod in ("hepsi", "cilt"):
            if yuz_goruntu is not None:
                # Yakın yüz fotoğrafı: Gray World uygulanmaz (yüz kareyi kapladığı için ten griye kayar)
                yuz_islenmis = gurultu_azalt(boyutlandir(yuz_goruntu))
                yuz_cizim = yuz_islenmis.copy()
                cilt = cilt_analizi(yuz_islenmis, yuz_cizim)
                if cilt.get("basarili"):
                    cilt["not"] = "Ten rengi ayrıca gönderilen yakın yüz fotoğrafından ölçüldü."
                    yuz_cizim_b64 = base64_yap(yuz_cizim)
            if cilt is None or not cilt.get("basarili"):
                cilt = cilt_analizi(islenmis, cizim)
            if not cilt.get("basarili"):
                uzak = uzak_yuzden_cilt(islenmis, cizim)
                if uzak is not None and uzak.get("basarili"):
                    cilt = uzak
                else:
                    cilt["hata"] = ("Yüz çok küçük ya da net değil. Ten analizi için "
                                    "'Yüz fotoğrafı ekle' ile yakın bir yüz fotoğrafı da seç.")
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500,
                            detail="Analiz sırasında sunucuda bir hata oluştu. Başka bir fotoğrafla tekrar dene.")

    yukseklik, genislik = islenmis.shape[:2]
    return {
        "mesaj": "Analiz tamamlandi",
        "mod": mod,
        "genislik": genislik,
        "yukseklik": yukseklik,
        "vucut": vucut,
        "cilt": cilt,
        "islenmis_goruntu": base64_yap(cizim),
        "yuz_goruntu": yuz_cizim_b64,
    }


@app.post("/renk-analizi")
async def renk_analizi_uc(file: UploadFile = File(...)):
    """Yakın yüz fotoğrafıyla gelişmiş renk analizi (ten, saç, göz, kontrast, mevsim).
    Not: Yüz fotoğrafın çoğunu kapladığı için Gray World beyaz dengesi burada
    uygulanmaz; aksi halde ten rengi griye çekilir."""
    goruntu = await _fotograf_oku(file)
    try:
        return renk_analizi(boyutlandir(goruntu))
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500,
                            detail="Renk analizi sırasında sunucuda bir hata oluştu. Başka bir fotoğrafla tekrar dene.")


# ---------------- Stil öneri uç noktaları ----------------

class RaporIstegi(BaseModel):
    tip: Optional[str] = None
    mevsim: Optional[str] = None
    premium: bool = False
    # Kullanıcı tercihleri (isteğe bağlı)
    etek_istemiyor: bool = False
    kacinilan_renkler: List[str] = []
    cinsiyet: Optional[str] = None      # "kadin", "erkek" ya da boş
    boy: Optional[float] = None         # santimetre
    kontrast: Optional[str] = None      # renk analizindeki kontrast: Düşük / Orta / Yüksek


class OlcuIstegi(BaseModel):
    gogus: float
    bel: float
    kalca: float
    cinsiyet: Optional[str] = None      # "kadin", "erkek" ya da boş
    boy: Optional[float] = None         # santimetre


@app.post("/rapor")
def rapor_uc(istek: RaporIstegi):
    """Vücut tipi ve renk mevsimine göre kişisel stil raporu ve kombinler."""
    if istek.cinsiyet not in (None, "kadin", "erkek"):
        raise HTTPException(status_code=400, detail="Cinsiyet 'kadin' ya da 'erkek' olmalı.")
    return stil_raporu(istek.tip, istek.mevsim, istek.premium,
                       istek.etek_istemiyor, istek.kacinilan_renkler, istek.cinsiyet, istek.boy,
                       istek.kontrast)


@app.post("/olcu")
def olcu_uc(istek: OlcuIstegi):
    """Santimetre ölçülerinden vücut tipi hesaplar."""
    try:
        return olcuden_vucut_tipi(istek.gogus, istek.bel, istek.kalca, istek.cinsiyet, istek.boy)
    except ValueError as hata:
        raise HTTPException(status_code=400, detail=str(hata))


@app.get("/rehber")
def rehber_uc():
    """Rehber ekranı: tüm vücut tipleri ve renk mevsimleri."""
    return rehber()


# ---------------- Keşfet: trendler, mevsimine uyarla, haber başlıkları, rehber modülleri ----------------

@app.get("/kesfet")
def kesfet_uc(cinsiyet: Optional[str] = None):
    """Trend arşivi ve her trend fotoğrafının görüntü işleme analizi (renkler, kontrast, kesim, doku)."""
    return kesfet.trendler(cinsiyet)


@app.get("/kesfet/uyarla/{kimlik}")
def kesfet_uyarla_uc(kimlik: str, mevsim: str):
    """'Bu görünümü kendi mevsimine uyarla': trend renklerini kişinin paletindeki en yakın renklere çevirir."""
    try:
        return kesfet.mevsime_uyarla(kimlik, mevsim, VERI)
    except KeyError as hata:
        raise HTTPException(status_code=404, detail=str(hata.args[0]))
    except ValueError as hata:
        raise HTTPException(status_code=400, detail=str(hata))


@app.get("/kesfet/haberler")
def kesfet_haberler_uc():
    """Moda sitelerinden güncel haber başlıkları (yalnızca başlık ve bağlantı)."""
    return kesfet.haber_basliklari()


@app.get("/kesfet/rehber")
def kesfet_rehber_uc(cinsiyet: Optional[str] = None):
    """Seçilebilir rehber modülleri (makyaj ailesi, sakal-yüz dengesi, çerçeve, yaka, bakım...)."""
    return kesfet.rehber_modulleri(cinsiyet)
