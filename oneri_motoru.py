# oneri_motoru.py - Kural tabanlı stil öneri motoru
# Vücut tipi + renk mevsimi bilgisinden kişisel stil raporu ve kombinler üretir.
import json
import re
from pathlib import Path

VERI = json.loads((Path(__file__).parent / "oneriler.json").read_text(encoding="utf-8"))
ROLLER = ("acik", "koyu", "vurgu", "notr")
UCRETSIZ_KOMBIN_SAYISI = 2


def olcuden_vucut_tipi(gogus, bel, kalca):
    """Kullanıcının girdiği santimetre ölçülerinden vücut tipini hesaplar."""
    if min(gogus, bel, kalca) <= 0:
        raise ValueError("Ölçüler sıfırdan büyük olmalı.")
    bel_kalca = bel / kalca

    if bel_kalca >= 0.85 and bel >= gogus * 0.9:
        tip = "Elma (Oval)"
    elif abs(gogus - kalca) <= 5 and (kalca - bel) >= 20 and (gogus - bel) >= 20:
        tip = "Kum Saati"
    elif gogus - kalca > 5:
        tip = "Ters Üçgen"
    elif kalca - gogus > 5:
        tip = "Armut (Üçgen)"
    else:
        tip = "Dikdörtgen"

    return {
        "tip": tip,
        "bel_kalca": round(bel_kalca, 2),
        "gogus_kalca_farki": round(gogus - kalca, 1),
    }


def _renkleri_rollere_ayir(palet):
    return {rol: [r for r in palet if r["rol"] == rol] for rol in ROLLER}


# Her kombin için gerçek bir insanın giydiği örnek fotoğraf: kombin_fotolar/<tip>_<sira>.jpg
FOTO_KLASORU = Path(__file__).parent / "kombin_fotolar"
TIP_DOSYA_ADI = {
    "Kum Saati": "kum_saati",
    "Armut (Üçgen)": "armut",
    "Ters Üçgen": "ters_ucgen",
    "Dikdörtgen": "dikdortgen",
    "Elma (Oval)": "elma",
}


def kombin_fotosu(tip, sira):
    """Kombinin örnek fotoğrafının sunucudaki adresi (yoksa None)."""
    ad = f"{TIP_DOSYA_ADI.get(tip, '')}_{sira + 1}.jpg"
    return f"kombin-foto/{ad}" if (FOTO_KLASORU / ad).exists() else None


def kombin_uret(tip, mevsim, kacinilan_renkler=()):
    """Vücut tipine uygun kombin şablonlarını kişinin renk paletiyle doldurur.
    kacinilan_renkler: kullanıcının istemediği renk adları; bir rolde (açık, koyu, vurgu, nötr)
    hiç renk kalmazsa o rol paletteki istenen diğer renklerle doldurulur."""
    tip_bilgi = VERI["vucut_tipleri"].get(tip)
    mevsim_bilgi = VERI["mevsimler"].get(mevsim)
    if tip_bilgi is None or mevsim_bilgi is None:
        return []

    rol_renkleri = _renkleri_rollere_ayir(mevsim_bilgi["palet"])
    if kacinilan_renkler:
        kalan = [r for r in mevsim_bilgi["palet"] if r["ad"] not in set(kacinilan_renkler)]
        if kalan:   # hepsi istenmiyorsa tercih uygulanamaz, palet aynen kullanılır
            istenen = _renkleri_rollere_ayir(kalan)
            rol_renkleri = {rol: istenen[rol] or kalan for rol in ROLLER}
    kombinler = []
    for sira, sablon in enumerate(tip_bilgi["kombinler"]):
        parcalar = []
        for parca in ("ust", "alt", "ayakkabi"):
            metin = sablon[parca]
            rol = re.search(r"\{(\w+)\}", metin).group(1)
            adaylar = rol_renkleri[rol]
            renk = adaylar[sira % len(adaylar)]  # her kombinde farklı renk
            parcalar.append({
                "tur": parca,
                "metin": metin.replace("{" + rol + "}", renk["ad"]),
                "renk_adi": renk["ad"],
                "hex": renk["hex"],
                "sekil": sablon["sekil"].get(parca, "ayakkabi"),
            })
        kombinler.append({"baslik": sablon["baslik"], "parcalar": parcalar,
                          "foto": kombin_fotosu(tip, sira)})
    return kombinler


def stil_raporu(tip=None, mevsim=None, premium=False, etek_istemiyor=False, kacinilan_renkler=()):
    """Uygulamada gösterilecek tam rapor. Ücretsiz kullanıcıya ilk 2 kombin gösterilir.
    Kullanıcı tercihleri: etek_istemiyor (etekli kombinler çıkarılır),
    kacinilan_renkler (bu renkler kombinlerde kullanılmaz)."""
    rapor = {"vucut": None, "renk": None, "kombinler": [], "kilitli_kombin_sayisi": 0, "tercih_notu": None}

    if tip in VERI["vucut_tipleri"]:
        rapor["vucut"] = {"ad": tip, **VERI["vucut_tipleri"][tip]}
        rapor["vucut"].pop("kombinler", None)

    if mevsim in VERI["mevsimler"]:
        rapor["renk"] = {"ad": mevsim, **VERI["mevsimler"][mevsim]}

    if rapor["vucut"] and rapor["renk"]:
        tum_kombinler = kombin_uret(tip, mevsim, kacinilan_renkler)
        notlar = []
        if etek_istemiyor:
            once = len(tum_kombinler)
            tum_kombinler = [k for k in tum_kombinler
                             if not any(p["tur"] == "alt" and "etek" in p["metin"].lower() for p in k["parcalar"])]
            notlar.append(f"tercihin üzerine {once - len(tum_kombinler)} etekli kombin çıkarıldı")
        if kacinilan_renkler:
            notlar.append("istemediğin renkler kullanılmadı: " + ", ".join(kacinilan_renkler))
        if notlar:
            rapor["tercih_notu"] = "Kişisel tercihlerin uygulandı: " + "; ".join(notlar) + "."
        if premium:
            rapor["kombinler"] = tum_kombinler
        else:
            rapor["kombinler"] = tum_kombinler[:UCRETSIZ_KOMBIN_SAYISI]
            rapor["kilitli_kombin_sayisi"] = max(len(tum_kombinler) - UCRETSIZ_KOMBIN_SAYISI, 0)

    return rapor


def gerekceli_kurallar(tip, mevsim, omuz_kalca=None, bel_kalca=None, alt_ton=None, guven=None):
    """Etiketin yanında NEDEN'ini de veren kesim ve renk kuralları."""
    kurallar = []
    if guven is not None and guven < 0.55:
        kurallar.append("Not: Ölçüm güveni düşük; sonucu daha iyi ışıkta tekrar çekerek doğrula.")
    t = VERI["vucut_tipleri"].get(tip)
    if t:
        neden = ""
        if omuz_kalca is not None:
            fark = (omuz_kalca - 1) * 100
            if abs(fark) <= 8:
                neden = f"Omuz ve kalça genişliğin birbirine yakın (fark %{abs(fark):.0f})"
            elif fark > 0:
                neden = f"Omuzların kalçandan %{fark:.0f} geniş"
            else:
                neden = f"Kalçan omuzlarından %{-fark:.0f} geniş"
            if bel_kalca is not None:
                neden += f", bel/kalça oranın {bel_kalca:.2f}"
            neden += ". "
        kurallar.append(f"Kesim: {neden}Hedef: {t['hedef']}")
        ust = t["yakisanlar"].get("Üst", [])[:2]
        alt = t["yakisanlar"].get("Alt", [])[:2]
        if ust or alt:
            kurallar.append("Bu yüzden: " + ", ".join(ust + alt) + ".")
        if t.get("kacin"):
            kurallar.append("Kaçın: " + t["kacin"][0] + ".")
    m = VERI["mevsimler"].get(mevsim)
    if m:
        ton = f"Alt tonun {alt_ton.lower()}; " if alt_ton else ""
        kurallar.append(f"Renk: {ton}{mevsim} grubu. {m['tanim']}")
        kurallar.append(f"Metal: {m['metal']}. Kaçınılacak: " + ", ".join(r["ad"] for r in m["kacin"][:3]) + ".")
    return kurallar


def rehber():
    """Rehber ekranı için tüm vücut tipleri ve renk mevsimleri."""
    return {
        "vucut_tipleri": [{"ad": ad, **{k: v for k, v in b.items() if k != "kombinler"}}
                          for ad, b in VERI["vucut_tipleri"].items()],
        "mevsimler": [{"ad": ad, **b} for ad, b in VERI["mevsimler"].items()],
    }


if __name__ == "__main__":
    # Hızlı deneme: python oneri_motoru.py
    print(olcuden_vucut_tipi(90, 65, 95))
    rapor = stil_raporu("Armut (Üçgen)", "Sonbahar")
    for k in rapor["kombinler"]:
        print(k["baslik"], "->", " + ".join(p["metin"] for p in k["parcalar"]))
    print("Kilitli kombin:", rapor["kilitli_kombin_sayisi"])
