# test_analiz.py - Sunucu olmadan analiz testi
# Kullanım: python test_analiz.py "fotograf_yolu.jpg"
import sys
import json
import cv2
import numpy as np

from preprocess import on_isle
from body import vucut_analizi
from skin import cilt_analizi

yol = sys.argv[1]
goruntu = cv2.imdecode(np.fromfile(yol, dtype=np.uint8), cv2.IMREAD_COLOR)
if goruntu is None:
    print("Fotograf okunamadi:", yol)
    sys.exit(1)

islenmis = on_isle(goruntu)
cizim = islenmis.copy()
sonuc = {
    "vucut": vucut_analizi(islenmis, cizim),
    "cilt": cilt_analizi(islenmis, cizim),
}
print(json.dumps(sonuc, ensure_ascii=False, indent=2))

cv2.imencode(".jpg", cizim)[1].tofile("test_sonuc.jpg")
print("Isaretli gorsel kaydedildi: test_sonuc.jpg")