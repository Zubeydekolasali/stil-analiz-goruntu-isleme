# oneri_motoru.py - Kural tabanlı stil öneri motoru
# Vücut tipi + renk mevsimi bilgisinden kişisel stil raporu ve kombinler üretir.
import json
import re
from pathlib import Path

VERI = json.loads((Path(__file__).parent / "oneriler.json").read_text(encoding="utf-8"))
# Erkek kullanıcılar için ad, öneri ve kombin şablonları (anahtarlar VERI ile aynı)
VERI_ERKEK = json.loads((Path(__file__).parent / "oneriler_erkek.json").read_text(encoding="utf-8"))
CINSIYETLER = ("kadin", "erkek")
ROLLER = ("acik", "koyu", "vurgu", "notr")
UCRETSIZ_KOMBIN_SAYISI = 2


def olcuden_vucut_tipi(gogus, bel, kalca, cinsiyet=None, boy=None):
    """Kullanıcının girdiği santimetre ölçülerinden vücut tipini hesaplar.
    cinsiyet ('kadin' / 'erkek', isteğe bağlı): erkeklerde bel doğal olarak daha geniş olduğu için
    eşikler farklıdır. boy (cm, isteğe bağlı): boy grubu ve boya göre öneriler eklenir."""
    if min(gogus, bel, kalca) <= 0:
        raise ValueError("Ölçüler sıfırdan büyük olmalı.")
    if cinsiyet is not None and cinsiyet not in CINSIYETLER:
        raise ValueError("Cinsiyet 'kadin' ya da 'erkek' olmalı.")
    if boy is not None and not 120 <= boy <= 230:
        raise ValueError("Boy 120 ile 230 cm arasında olmalı.")
    bel_kalca = bel / kalca

    if cinsiyet == "erkek":
        tip = _erkek_vucut_tipi(gogus, bel, kalca)
    elif bel_kalca >= 0.85 and bel >= gogus * 0.9:
        tip = "Elma (Oval)"
    elif abs(gogus - kalca) <= 5 and (kalca - bel) >= 20 and (gogus - bel) >= 20:
        tip = "Kum Saati"
    elif gogus - kalca > 5:
        tip = "Ters Üçgen"
    elif kalca - gogus > 5:
        tip = "Armut (Üçgen)"
    else:
        tip = "Dikdörtgen"

    sonuc = {
        "tip": tip,
        "bel_kalca": round(bel_kalca, 2),
        "gogus_kalca_farki": round(gogus - kalca, 1),
        "cinsiyet": cinsiyet,
        "gorunen_ad": gorunen_ad(tip, cinsiyet),
    }
    if boy is not None:
        sonuc.update(boy_bilgisi(boy, cinsiyet))
        oran = bel / boy                    # ölçü tutarlılık kontrolü (yanlış girişleri yakalar)
        if not 0.3 <= oran <= 0.75:
            sonuc["uyari"] = "Bel ölçün boyuna göre olağan dışı görünüyor; ölçüleri santimetre olarak kontrol et."
    return sonuc


def _erkek_vucut_tipi(gogus, bel, kalca):
    """Erkek vücut tipi: omuz/göğüs, bel ve kalça farklarına göre."""
    if bel >= gogus * 0.95 and bel >= kalca * 0.95:
        return "Elma (Oval)"            # Oval: bel göğüs ve kalçaya yakın ya da geniş
    if gogus - bel >= 20 and gogus - kalca > 5:
        return "Ters Üçgen"             # V: geniş göğüs, dar bel
    if kalca - gogus > 3:
        return "Armut (Üçgen)"          # Üçgen: kalça göğüsten geniş
    if gogus - bel >= 12:
        return "Kum Saati"              # Dengeli (Trapez): göğüs belden belirgin geniş
    return "Dikdörtgen"


def gorunen_ad(tip, cinsiyet=None):
    """Vücut tipinin ekranda gösterilecek adı (erkeklerde erkek sınıflandırma adları)."""
    if cinsiyet == "erkek" and tip in VERI_ERKEK["vucut_tipleri"]:
        return VERI_ERKEK["vucut_tipleri"][tip]["ad"]
    return tip


def boy_bilgisi(boy, cinsiyet=None):
    """Boy grubunu (kısa / orta / uzun) ve boya göre oran önerilerini döndürür.
    Sınırlar cinsiyete göre değişir; cinsiyet seçilmediyse ikisinin ortalaması kullanılır."""
    s = VERI_ERKEK["boy"]
    if cinsiyet in s:
        kisa, uzun = s[cinsiyet]["kisa"], s[cinsiyet]["uzun"]
    else:
        kisa = (s["kadin"]["kisa"] + s["erkek"]["kisa"]) / 2
        uzun = (s["kadin"]["uzun"] + s["erkek"]["uzun"]) / 2
    grup = "Kısa" if boy < kisa else ("Uzun" if boy >= uzun else "Orta")
    return {"boy": boy, "boy_grubu": grup, "boy_onerileri": VERI_ERKEK["boy_onerileri"][grup]}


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


def kombin_fotosu(tip, sira, cinsiyet=None):
    """Kombinin örnek fotoğrafının sunucudaki adresi (yoksa None)."""
    on_ek = "erkek_" if cinsiyet == "erkek" else ""
    ad = f"{on_ek}{TIP_DOSYA_ADI.get(tip, '')}_{sira + 1}.jpg"
    return f"kombin-foto/{ad}" if (FOTO_KLASORU / ad).exists() else None


def kombin_uret(tip, mevsim, kacinilan_renkler=(), cinsiyet=None):
    """Vücut tipine uygun kombin şablonlarını kişinin renk paletiyle doldurur.
    kacinilan_renkler: kullanıcının istemediği renk adları; bir rolde (açık, koyu, vurgu, nötr)
    hiç renk kalmazsa o rol paletteki istenen diğer renklerle doldurulur."""
    tip_bilgi = (VERI_ERKEK if cinsiyet == "erkek" else VERI)["vucut_tipleri"].get(tip)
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
                          "foto": kombin_fotosu(tip, sira, cinsiyet)})
    return kombinler


def stil_raporu(tip=None, mevsim=None, premium=False, etek_istemiyor=False, kacinilan_renkler=(),
                cinsiyet=None, boy=None):
    """Uygulamada gösterilecek tam rapor. Ücretsiz kullanıcıya ilk 2 kombin gösterilir.
    Kullanıcı tercihleri: etek_istemiyor (etekli kombinler çıkarılır),
    kacinilan_renkler (bu renkler kombinlerde kullanılmaz)."""
    rapor = {"vucut": None, "renk": None, "kombinler": [], "kilitli_kombin_sayisi": 0, "tercih_notu": None}

    if tip in VERI["vucut_tipleri"]:
        kaynak = VERI_ERKEK if cinsiyet == "erkek" else VERI
        rapor["vucut"] = {**kaynak["vucut_tipleri"][tip], "ad": tip, "gorunen_ad": gorunen_ad(tip, cinsiyet)}
        rapor["vucut"].pop("kombinler", None)
    if boy:
        rapor["boy"] = boy_bilgisi(boy, cinsiyet)

    if mevsim in VERI["mevsimler"]:
        rapor["renk"] = {"ad": mevsim, **VERI["mevsimler"][mevsim]}

    if rapor["vucut"] and rapor["renk"]:
        tum_kombinler = kombin_uret(tip, mevsim, kacinilan_renkler, cinsiyet)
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


def gerekceli_kurallar(tip, mevsim, omuz_kalca=None, bel_kalca=None, alt_ton=None, guven=None, cinsiyet=None):
    """Etiketin yanında NEDEN'ini de veren kesim ve renk kuralları."""
    kurallar = []
    if guven is not None and guven < 0.55:
        kurallar.append("Not: Ölçüm güveni düşük; sonucu daha iyi ışıkta tekrar çekerek doğrula.")
    t = (VERI_ERKEK if cinsiyet == "erkek" else VERI)["vucut_tipleri"].get(tip)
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
