# test_hepsi.py - "İkisi birden" analizinin uzak ve yakın fotoğraflarla denenmesi
import glob
import cv2
from preprocess import on_isle
from body import vucut_analizi
from skin import cilt_analizi
from body import uzak_yuzden_cilt

for yol in sorted(glob.glob("ornek_fotolar/*.jpg")):
    g = on_isle(cv2.imread(yol))
    cizim = g.copy()
    v = vucut_analizi(g, cizim)
    c = cilt_analizi(g, cizim)
    yontem = "dogrudan"
    if not c.get("basarili"):
        u = uzak_yuzden_cilt(g, cizim)
        if u is not None:
            c, yontem = u, "kirpilmis yuz"
    print(f"{yol}: vucut={v.get('tip') or v.get('hata')} | ten={c.get('ten_tonu')} {c.get('mevsim')} ({yontem}) {c.get('hata') or ''}")
