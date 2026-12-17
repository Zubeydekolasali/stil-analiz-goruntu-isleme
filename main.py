# main.py - Stil Analiz sunucusu
from fastapi import FastAPI, UploadFile, File, HTTPException
import numpy as np
import cv2

from preprocess import on_isle, base64_yap

app = FastAPI(title="Stil Analiz API")


@app.get("/health")
def health():
    return {"durum": "calisiyor"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    veri = await file.read()
    dizi = np.frombuffer(veri, np.uint8)
    goruntu = cv2.imdecode(dizi, cv2.IMREAD_COLOR)

    if goruntu is None:
        raise HTTPException(status_code=400, detail="Gonderilen dosya bir fotograf degil.")

    # OpenCV ile ön işleme
    islenmis = on_isle(goruntu)
    yukseklik, genislik = islenmis.shape[:2]

    return {
        "mesaj": "Fotograf alindi ve on islendi",
        "genislik": genislik,
        "yukseklik": yukseklik,
        "islenmis_goruntu": base64_yap(islenmis),
    }