# esik_karsilastirma.py - Sabit eşik (127) ile Otsu eşiklemenin karşılaştırılması
"""
Her tam boy örnek fotoğraf 9 koşulda (tekrarlanabilirlik_testi.py ile aynı) iki eşik
yöntemiyle analiz edilir. Ölçülen: kaç koşulda ölçüm yapılabildi, vücut tipi temel
koşuldakiyle ne sıklıkla aynı kaldı, omuz/kalça oranının sapması.
Çalıştırma: python esik_karsilastirma.py   ->  esik_karsilastirma.md
"""
import sys
from pathlib import Path

PROJE = Path(__file__).resolve().parent.parent   # proje ana klasörü (testler/ klasörünün bir üstü)
sys.path.insert(0, str(PROJE))

import glob
from pathlib import Path

import cv2
import numpy as np

import body
from preprocess import on_isle
from tekrarlanabilirlik_testi import kosullar

KLASOR = PROJE


def olc(img, yontem):
    body.ESIK_YONTEMI = yontem
    islenmis = on_isle(img)
    v = body.vucut_analizi(islenmis, islenmis.copy())
    return v if v.get("basarili") else None


def main():
    ozet = {"sabit": [], "otsu": []}
    satirlar = []
    for yol in sorted(glob.glob(str(KLASOR / "ornek_fotolar" / "vucut_*.jpg"))):
        g = cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR)
        for yontem in ("sabit", "otsu"):
            sonuc = {k: olc(img, yontem) for k, img in kosullar(g).items()}
            temel = sonuc["temel"]
            olculen = [s for s in sonuc.values() if s]
            tutarli = np.mean([s["tip"] == temel["tip"] for s in olculen]) if temel else 0.0
            sapma = float(np.std([s["omuz_kalca"] for s in olculen])) if olculen else float("nan")
            clahe = sum(1 for s in olculen if s.get("clahe_kullanildi"))
            ozet[yontem].append((len(olculen), tutarli, sapma))
            satirlar.append(f"| {Path(yol).name} | {yontem} | {temel['tip'] if temel else '-'} | "
                            f"{len(olculen)}/9 | %{tutarli * 100:.0f} | {sapma:.3f} | {clahe} |")
        print(Path(yol).name, "tamam")
    body.ESIK_YONTEMI = "otsu"

    rapor = ["# Sabit eşik ve Otsu eşikleme karşılaştırması", "",
             "Her fotoğraf 9 koşulda analiz edildi (temel, karanlık, parlak, sarı/mavi ışık, ±7° eğim, uzak, bulanık).", "",
             "| Yöntem | Ölçülebilen koşul | Vücut tipi tutarlılığı | omuz/kalça σ |", "|---|---|---|---|"]
    for y in ("sabit", "otsu"):
        v = ozet[y]
        rapor.append(f"| {y} | {np.mean([a for a, _, _ in v]):.1f}/9 | %{np.mean([b for _, b, _ in v]) * 100:.0f} | "
                     f"{np.nanmean([c for _, _, c in v]):.3f} |")
    rapor += ["", "| Fotoğraf | Yöntem | Temel tip | Ölçülen | Tutarlılık | σ | CLAHE kullanılan koşul |",
              "|---|---|---|---|---|---|---|", *satirlar]
    (KLASOR / "raporlar" / "esik_karsilastirma.md").write_text("\n".join(rapor) + "\n", encoding="utf-8")
    print("\n".join(rapor[:8]))


if __name__ == "__main__":
    main()
