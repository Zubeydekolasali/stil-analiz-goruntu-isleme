# test_renk.py - Yakın yüz fotoğrafıyla renk analizini sunucu olmadan dener
# Kullanım: python test_renk.py "fotograf_yolu.jpg"
import sys
import json
import base64
import cv2
import numpy as np

from preprocess import boyutlandir
from renk import renk_analizi

yol = sys.argv[1]
goruntu = cv2.imdecode(np.fromfile(yol, dtype=np.uint8), cv2.IMREAD_COLOR)
if goruntu is None:
    print("Fotograf okunamadi:", yol)
    sys.exit(1)

sonuc = renk_analizi(boyutlandir(goruntu))

gorsel = sonuc.pop("islenmis_goruntu", None)
kesit = sonuc.pop("yuz_kesiti", None)
print(json.dumps(sonuc, ensure_ascii=False, indent=2))

if gorsel:
    with open("renk_sonuc.jpg", "wb") as f:
        f.write(base64.b64decode(gorsel))
    print("Isaretli gorsel kaydedildi: renk_sonuc.jpg")
if kesit:
    with open("yuz_kesiti.png", "wb") as f:
        f.write(base64.b64decode(kesit))
    print("Drapaj icin yuz kesiti kaydedildi: yuz_kesiti.png")
