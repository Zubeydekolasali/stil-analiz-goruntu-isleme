# main.py - Stil Analiz sunucusu (ilk sürüm)
# Bu sunucu telefondan gelen fotoğrafı alır ve OpenCV ile açar.

from fastapi import FastAPI, UploadFile, File, HTTPException
import numpy as np
import cv2

# Sunucumuzu oluşturuyoruz
app = FastAPI(title="Stil Analiz API")


# 1) Sağlık kontrolü: "Sunucu çalışıyor mu?" sorusuna cevap verir
@app.get("/health")
def health():
    return {"durum": "calisiyor"}


# 2) Analiz: Telefon fotoğrafı buraya gönderecek
@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    # Gelen dosyayı bayt olarak oku
    veri = await file.read()

    # Baytları OpenCV'nin anlayacağı görüntüye çevir
    dizi = np.frombuffer(veri, np.uint8)
    goruntu = cv2.imdecode(dizi, cv2.IMREAD_COLOR)

    # Dosya fotoğraf değilse hata ver
    if goruntu is None:
        raise HTTPException(status_code=400, detail="Gonderilen dosya bir fotograf degil.")

    # Fotoğrafın boyutlarını al
    yukseklik, genislik = goruntu.shape[:2]

    return {
        "mesaj": "Fotograf basariyla alindi",
        "genislik": genislik,
        "yukseklik": yukseklik,
    }