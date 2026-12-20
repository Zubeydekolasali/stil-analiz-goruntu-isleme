# tekrarlanabilirlik_testi.py - Farklı ışık ve açılarda sonuç ne kadar tutarlı?
"""
Her örnek fotoğraf 9 farklı koşulda yeniden üretilir (karanlık, parlak, sarı ışık, mavi ışık,
±7° eğim, uzak çekim, bulanık) ve analiz tekrar edilir. Ölçülen:
  • Etiket tutarlılığı : değişik koşulda da aynı vücut tipi / alt ton çıkıyor mu? (%)
  • Ölçüm sapması      : oranların ve LAB renk açısının standart sapması
  • Eski ve yeni yöntem: maskesiz ten ölçümü (renk.py) ile maskeli + yüz dışı beyaz dengeli
                         ölçümün (analiz_hatti.py) karşılaştırması
Sonuç: test_raporu.md ve test_sonuclari.csv

Çalıştırma: python tekrarlanabilirlik_testi.py
"""
import sys
from pathlib import Path

PROJE = Path(__file__).resolve().parent.parent   # proje ana klasörü (testler/ klasörünün bir üstü)
sys.path.insert(0, str(PROJE))

import csv
import glob
from pathlib import Path

import cv2
import numpy as np

import analiz_hatti as AH
import body
import renk as R
from preprocess import boyutlandir, on_isle

KLASOR = PROJE


def kosullar(g):
    h, w = g.shape[:2]
    f = g.astype(np.float32)

    def don(aci):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), aci, 1.0)
        return cv2.warpAffine(g, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    uzak = cv2.resize(g, (int(w * 0.6), int(h * 0.6)))
    tuval = cv2.copyMakeBorder(uzak, (h - uzak.shape[0]) // 2, h - uzak.shape[0] - (h - uzak.shape[0]) // 2,
                               (w - uzak.shape[1]) // 2, w - uzak.shape[1] - (w - uzak.shape[1]) // 2,
                               cv2.BORDER_REPLICATE)
    return {
        "temel": g,
        "karanlik": np.clip(f * 0.6, 0, 255).astype(np.uint8),
        "parlak": np.clip(f * 1.3 + 10, 0, 255).astype(np.uint8),
        "sari_isik": np.clip(f * np.array([0.82, 1.0, 1.15]), 0, 255).astype(np.uint8),
        "mavi_isik": np.clip(f * np.array([1.15, 1.0, 0.85]), 0, 255).astype(np.uint8),
        "egik_sol": don(7),
        "egik_sag": don(-7),
        "uzak": tuval,
        "bulanik": cv2.GaussianBlur(g, (0, 0), 2.2),
    }


def vucut_olc(goruntu):
    islenmis = on_isle(goruntu)
    v = body.vucut_analizi(islenmis, islenmis.copy())
    return v if v.get("basarili") else None


def ten_olc_iki_yontem(goruntu):
    g = boyutlandir(goruntu)
    nk = R.yuz_noktalari(g)
    if nk is None:
        return None, None
    x, y, w, h = cv2.boundingRect(nk[R.YUZ_OVALI].astype(np.int32))
    eski = R._cilt_analizi(g, nk, w, g.copy())                       # maskesiz, beyaz dengesiz
    yeni = AH.ten_olc(g, AH.yuz_cilt_maskesi(g.shape, nk), AH.sac_parlakligi(g, nk))
    return eski, yeni


def main():
    satirlar = []
    ozet_vucut, ozet_eski, ozet_yeni = [], [], []
    for yol in sorted(glob.glob(str(KLASOR / "ornek_fotolar" / "*.jpg"))):
        ad = Path(yol).name
        g = cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR)
        sonuclar = {k: {} for k in kosullar(g)}
        for kosul, img in kosullar(g).items():
            kalite = AH.kalite_raporu(img)["genel"]
            v = vucut_olc(img) if ad.startswith("vucut") else None
            eski, yeni = ten_olc_iki_yontem(img)
            sonuclar[kosul] = {"v": v, "eski": eski, "yeni": yeni}
            satirlar.append({
                "foto": ad, "kosul": kosul, "kalite": kalite,
                "vucut_tipi": v["tip"] if v else "", "omuz_kalca": v["omuz_kalca"] if v else "",
                "eski_alt_ton": eski["alt_ton"] if eski else "", "eski_aci": eski["renk_acisi"] if eski else "",
                "yeni_alt_ton": yeni["alt_ton"] if yeni else "", "yeni_aci": yeni["aci"] if yeni else "",
                "yeni_guven": yeni["guven"] if yeni else "",
            })

        temel = sonuclar["temel"]
        if temel["v"]:
            tipler = [s["v"]["tip"] for s in sonuclar.values() if s["v"]]
            oranlar = [s["v"]["omuz_kalca"] for s in sonuclar.values() if s["v"]]
            ozet_vucut.append((ad, np.mean([t == temel["v"]["tip"] for t in tipler]), np.std(oranlar), len(tipler)))
        for anahtar, hedef, aci_ad in (("eski", ozet_eski, "renk_acisi"), ("yeni", ozet_yeni, "aci")):
            if temel[anahtar]:
                tonlar = [s[anahtar]["alt_ton"] for s in sonuclar.values() if s[anahtar]]
                acilar = [s[anahtar][aci_ad] for s in sonuclar.values() if s[anahtar]]
                hedef.append((ad, np.mean([t == temel[anahtar]["alt_ton"] for t in tonlar]), np.std(acilar)))
        print(f"{ad}: tamam")

    with open(KLASOR / "raporlar" / "test_sonuclari.csv", "w", newline="", encoding="utf-8-sig") as f:
        yaz = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        yaz.writeheader()
        yaz.writerows(satirlar)

    def ort(liste, i):
        return np.mean([x[i] for x in liste]) * (100 if i == 1 else 1) if liste else float("nan")

    rapor = ["# Tekrarlanabilirlik Testi", "",
             "Her fotoğraf 9 koşulda analiz edildi: temel, karanlık, parlak, sarı ışık, mavi ışık, "
             "+7° eğim, −7° eğim, uzak çekim, bulanık.", "",
             "## Özet", "",
             "| Ölçüm | Etiket tutarlılığı | Ölçüm sapması |", "|---|---|---|",
             f"| Vücut tipi | %{ort(ozet_vucut, 1):.0f} | omuz/kalça σ = {ort(ozet_vucut, 2):.3f} |",
             f"| Alt ton – eski yöntem (maskesiz) | %{ort(ozet_eski, 1):.0f} | renk açısı σ = {ort(ozet_eski, 2):.1f}° |",
             f"| Alt ton – yeni yöntem (maskeli + beyaz dengesi) | %{ort(ozet_yeni, 1):.0f} | renk açısı σ = {ort(ozet_yeni, 2):.1f}° |",
             "", "## Fotoğraf bazında", "", "| Fotoğraf | Ölçüm | Tutarlılık | Sapma |", "|---|---|---|---|"]
    for ad, t, s, n in ozet_vucut:
        rapor.append(f"| {ad} | Vücut tipi ({n}/9 koşulda ölçüldü) | %{t * 100:.0f} | {s:.3f} |")
    for (ad, t1, s1), (_, t2, s2) in zip(ozet_eski, ozet_yeni):
        rapor.append(f"| {ad} | Alt ton eski → yeni | %{t1 * 100:.0f} → %{t2 * 100:.0f} | {s1:.1f}° → {s2:.1f}° |")
    (KLASOR / "raporlar" / "test_raporu.md").write_text("\n".join(rapor) + "\n", encoding="utf-8")
    print("\n".join(rapor[:12]))


if __name__ == "__main__":
    main()
