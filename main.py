# main.py - Stil Analiz sunucusu
import traceback
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import numpy as np
import cv2

from preprocess import on_isle, boyutlandir, base64_yap
from body import vucut_analizi
from skin import cilt_analizi
from renk import renk_analizi
from oneri_motoru import stil_raporu, olcuden_vucut_tipi, rehber

app = FastAPI(title="Stil Analiz API")

# Gizlilik: Fotoğraflar yalnızca bellekte işlenir, diske kaydedilmez ve
# analiz bittikten sonra silinir.

GECERLI_MODLAR = ("hepsi", "vucut", "cilt")


async def _fotograf_oku(file: UploadFile):
    veri = await file.read()
    goruntu = cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR)
    if goruntu is None:
        raise HTTPException(status_code=400, detail="Gönderilen dosya bir fotoğraf değil.")
    return goruntu


@app.get("/health")
def health():
    return {"durum": "calisiyor"}


# ---------------- Görüntü işleme uç noktaları ----------------

@app.post("/analyze")
async def analyze(file: UploadFile = File(...), mod: str = "hepsi"):
    """Tam boy fotoğraf analizi. mod: 'hepsi', 'vucut' veya 'cilt'"""
    if mod not in GECERLI_MODLAR:
        raise HTTPException(status_code=400, detail="Gecersiz mod. hepsi, vucut veya cilt olmali.")

    goruntu = await _fotograf_oku(file)
    try:
        islenmis = on_isle(goruntu)
        cizim = islenmis.copy()
        vucut = vucut_analizi(islenmis, cizim) if mod in ("hepsi", "vucut") else None
        cilt = cilt_analizi(islenmis, cizim) if mod in ("hepsi", "cilt") else None
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500,
                            detail="Vücut analizi sırasında sunucuda bir hata oluştu. Başka bir fotoğrafla tekrar dene.")

    yukseklik, genislik = islenmis.shape[:2]
    return {
        "mesaj": "Analiz tamamlandi",
        "mod": mod,
        "genislik": genislik,
        "yukseklik": yukseklik,
        "vucut": vucut,
        "cilt": cilt,
        "islenmis_goruntu": base64_yap(cizim),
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


class OlcuIstegi(BaseModel):
    gogus: float
    bel: float
    kalca: float


@app.post("/rapor")
def rapor_uc(istek: RaporIstegi):
    """Vücut tipi ve renk mevsimine göre kişisel stil raporu ve kombinler."""
    return stil_raporu(istek.tip, istek.mevsim, istek.premium)


@app.post("/olcu")
def olcu_uc(istek: OlcuIstegi):
    """Santimetre ölçülerinden vücut tipi hesaplar."""
    try:
        return olcuden_vucut_tipi(istek.gogus, istek.bel, istek.kalca)
    except ValueError as hata:
        raise HTTPException(status_code=400, detail=str(hata))


@app.get("/rehber")
def rehber_uc():
    """Rehber ekranı: tüm vücut tipleri ve renk mevsimleri."""
    return rehber()
