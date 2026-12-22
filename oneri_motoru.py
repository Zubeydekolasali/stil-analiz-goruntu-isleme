# oneri_motoru.py - Kural tabanlı stil öneri motoru
# Vücut tipi + renk mevsimi bilgisinden kişisel stil raporu ve kombinler üretir.
import json
import re
from pathlib import Path

VERI = json.loads((Path(__file__).parent / "oneriler.json").read_text(encoding="utf-8"))
# Erkek kullanıcılar için ad, öneri ve kombin şablonları (anahtarlar VERI ile aynı)
VERI_ERKEK = json.loads((Path(__file__).parent / "oneriler_erkek.json").read_text(encoding="utf-8"))
CINSIYETLER = ("kadin", "erkek")
MAKYAJ_TAKI = json.loads((Path(__file__).parent / "makyaj_taki.json").read_text(encoding="utf-8"))
GORUNUMLER = json.loads((Path(__file__).parent / "gorunumler.json").read_text(encoding="utf-8"))
MEVSIM_DOSYA_ADI = {"Kış": "kis", "Yaz": "yaz", "İlkbahar": "ilkbahar", "Sonbahar": "sonbahar"}
ROLLER = ("acik", "koyu", "vurgu", "notr")
UCRETSIZ_KOMBIN_SAYISI = 1   # ücretsiz: 1 örnek kombin; gerisi Pro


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


# Her önerinin yanında gösterilen örnek fotoğraflar (rehber_fotolar/ornek, Unsplash)
ORNEK_FOTO = {b: f"rehber-foto/ornek/oneri_{d}.jpg" for b, d in (
    ("Ruj", "ruj"), ("Allık", "allik"), ("Far", "far"), ("Göz kalemi", "goz_kalemi"),
    ("altin", "taki_altin"), ("gumus", "taki_gumus"), ("Kontrast", "kontrast"),
    ("Aksesuar", "aksesuar"), ("Bakım", "bakim"))}
# Alt ton kartı: deri fotoğrafı yerine alt tonun renk karteli (gül, pembe, mürdüm, mavi + gümüş / şeftali, mercan + altın)
ALT_TON_KARTELI = {"Soğuk": "rehber-foto/ornek/kartel_soguk.jpg", "Sıcak": "rehber-foto/ornek/kartel_sicak.jpg"}
ALT_TON_NOTU = {
    "Soğuk": "Soğuk alt ton: gül, pembe, mürdüm ve mavi alt tonlu renkler; turuncu ve sarı alt tonlardan kaçın.",
    "Sıcak": "Sıcak alt ton: şeftali, mercan, terakota ve sarı alt tonlu renkler; buz pembe ve gri tonlardan kaçın.",
}


def _alt_ton(mevsim):
    return "Soğuk" if mevsim in ("Kış", "Yaz") else "Sıcak"


def makyaj_taki(mevsim, kontrast=None, tip=None, cinsiyet=None, boy=None):
    """Renk mevsimine göre makyaj ve takı önerileri; kontrast, vücut tipi ve boyla kişiselleştirilir.
    Kadın ya da belirtilmemiş profilde makyaj + takı, erkekte aksesuar + bakım notu döner."""
    m = MAKYAJ_TAKI["mevsimler"].get(mevsim)
    if m is None:
        return None
    sonuc = {"mevsim": mevsim, "metal": m["metal"], "taslar": m["taslar"], "notlar": [],
             "taki_foto": ORNEK_FOTO["altin" if m["metal"].lower().startswith(("altın", "altin")) else "gumus"],
             "alt_ton": {"ad": _alt_ton(mevsim), "metin": ALT_TON_NOTU[_alt_ton(mevsim)],
                         "foto": ALT_TON_KARTELI[_alt_ton(mevsim)]},
             "kontrast_notu": {"ad": kontrast or "Bilinmiyor",
                               "metin": MAKYAJ_TAKI["kontrast"].get(kontrast,
                                        "Kontrastını öğrenmek için yakın yüz fotoğrafıyla renk analizi yap."),
                               "foto": ORNEK_FOTO["Kontrast"]}}
    if cinsiyet == "erkek":
        sonuc["aksesuar_foto"] = ORNEK_FOTO["Aksesuar"]
        sonuc["bakim_foto"] = ORNEK_FOTO["Bakım"]
        sonuc["makyaj"] = None
        sonuc["aksesuar"] = MAKYAJ_TAKI["erkek_aksesuar"][mevsim]
        sonuc["notlar"].append(MAKYAJ_TAKI["erkek_bakim"])
        return sonuc
    sonuc["makyaj"] = [{"bolum": bolum, "renkler": renkler, "foto": ORNEK_FOTO.get(bolum)}
                       for bolum, renkler in m["makyaj"].items()]
    sonuc["fondoten"] = m["fondoten"]
    sonuc["inci"] = m["inci"]
    sonuc["aksesuar"] = None
    if kontrast in MAKYAJ_TAKI["kontrast"]:
        sonuc["notlar"].append(MAKYAJ_TAKI["kontrast"][kontrast])
    if tip in MAKYAJ_TAKI["vucut_takisi"]:
        sonuc["notlar"].append("Takı ve vücut tipi: " + MAKYAJ_TAKI["vucut_takisi"][tip])
    if boy:
        grup = boy_bilgisi(boy, cinsiyet)["boy_grubu"]
        sonuc["notlar"].append("Takı ölçeği: " + MAKYAJ_TAKI["boy_olcegi"][grup])
    return sonuc


def _hex_lab(hx):
    """#RRGGBB rengini CIELab'a çevirir (sRGB -> doğrusal RGB -> XYZ (D65) -> Lab)."""
    rgb = [int(hx[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    rgb = [((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in rgb]
    x = (0.4124 * rgb[0] + 0.3576 * rgb[1] + 0.1805 * rgb[2]) / 0.95047
    y = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    z = (0.0193 * rgb[0] + 0.1192 * rgb[1] + 0.9505 * rgb[2]) / 1.08883
    f = [t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116 for t in (x, y, z)]
    return (116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2]))


def uyum_puani(renkler, mevsim):
    """Görünümün renklerinin kişinin paletine ne kadar yakın olduğu (%50-99).
    Her renk için paletteki en yakın renge ΔE (CIE76) bulunur; ortalama uzaklık arttıkça puan düşer."""
    palet = [_hex_lab(r["hex"]) for r in VERI["mevsimler"][mevsim]["palet"]]
    uzakliklar = []
    for hx in renkler:
        lab = _hex_lab(hx)
        uzakliklar.append(min(sum((a - b) ** 2 for a, b in zip(lab, p)) ** 0.5 for p in palet))
    ortalama = sum(uzakliklar) / len(uzakliklar)
    return int(max(50, min(99, round(100 - 0.6 * ortalama))))


def gorunumler(mevsim, cinsiyet=None, kontrast=None):
    """Sonuç ekranının 'look-first' kartları: Günlük / Ofis / Gece görünümleri (makyaj, kombin,
    aksesuar, görsel, uyum puanı) ve 'Makyaj & Stil Detayı' ekranının içeriği."""
    if mevsim not in GORUNUMLER["detay"]:
        return None
    kitle = "erkek" if cinsiyet == "erkek" else "kadin"
    dosya = MEVSIM_DOSYA_ADI[mevsim]
    sekmeler = []
    for anahtar, ad in GORUNUMLER["sekmeler"]:
        g = GORUNUMLER[kitle][mevsim][anahtar]
        sekmeler.append({"anahtar": anahtar, "ad": ad, **{k: g[k] for k in ("makyaj", "kombin", "aksesuar", "gorunum")},
                         "renkler": g["renkler"], "uyum": uyum_puani(g["renkler"], mevsim),
                         "foto": f"gorunum-foto/{kitle}_{dosya}_{anahtar}.jpg"})
    d = GORUNUMLER["detay"][mevsim]
    m = VERI["mevsimler"][mevsim]
    alt_ton = "Sıcak" if mevsim in ("İlkbahar", "Sonbahar") else "Soğuk"
    if kitle == "erkek":
        e = GORUNUMLER["erkek_detay"]
        detay = {"baslik": e["baslik"], "foto": "gorunum-foto/detay_erkek.jpg",
                 "noktalar": [{"ad": "Yüz & Sakal", "metin": e["sakal"]}, {"ad": "Gözlük", "metin": e["gozluk"][mevsim]},
                              {"ad": "Saat & Metal", "metin": m["metal"]}, {"ad": "Ten", "metin": e["ten"]}]}
    else:
        detay = {"baslik": "Makyaj & Stil Detayı", "foto": f"gorunum-foto/detay_{dosya}.jpg",
                 "noktalar": [{"ad": "Dudak", "metin": d["dudak"]}, {"ad": "Gözler", "metin": d["gozler"]},
                              {"ad": "Takı", "metin": d["taki"]}, {"ad": "Ten", "metin": d["ten"]}]}
    detay.update({"rozet": (f"Kontrast: {kontrast} · " if kontrast else "") + f"{alt_ton} Alt Ton", "neden": d["neden"],
                  "uygun": d["uygun"], "kacin": d["kacin"],
                  "secenekler": [{"ad": "Günlük / Doğal Işıltı", "metin": d["gunluk"], "foto": sekmeler[0]["foto"]},
                                 {"ad": "Gece / Derin Kontrast", "metin": d["gece"], "foto": sekmeler[2]["foto"]}]})
    return {"mevsim": mevsim, "baslik": f"STİL & RENK ANALİZİ · {mevsim.upper()} MEVSİMİ", "sekmeler": sekmeler,
            "palet": m["palet"][:8], "metal": m["metal"], "kacin": [r["ad"] for r in m["kacin"][:3]],
            "neden": d["neden"], "detay": detay}


def stil_raporu(tip=None, mevsim=None, premium=False, etek_istemiyor=False, kacinilan_renkler=(),
                cinsiyet=None, boy=None, kontrast=None):
    """Uygulamada gösterilecek tam rapor. Ücretsiz kullanıcıya 1 örnek kombin gösterilir (gerisi Pro).
    Kullanıcı tercihleri: etek_istemiyor (etekli kombinler çıkarılır),
    kacinilan_renkler (bu renkler kombinlerde kullanılmaz)."""
    rapor = {"vucut": None, "renk": None, "kombinler": [], "kilitli_kombin_sayisi": 0, "tercih_notu": None}

    if tip in VERI["vucut_tipleri"]:
        kaynak = VERI_ERKEK if cinsiyet == "erkek" else VERI
        rapor["vucut"] = {**kaynak["vucut_tipleri"][tip], "ad": tip, "gorunen_ad": gorunen_ad(tip, cinsiyet)}
        rapor["vucut"].pop("kombinler", None)
        ornek = kombin_uret(tip, mevsim if mevsim in VERI["mevsimler"] else "Kış", (), cinsiyet)
        rapor["vucut"]["foto"] = next((k.get("foto") for k in ornek if k.get("foto")), None)
    if boy:
        rapor["boy"] = boy_bilgisi(boy, cinsiyet)

    if mevsim in VERI["mevsimler"]:
        rapor["renk"] = {"ad": mevsim, **VERI["mevsimler"][mevsim]}
        rapor["makyaj_taki"] = makyaj_taki(mevsim, kontrast, tip, cinsiyet, boy)
        rapor["gorunum"] = gorunumler(mevsim, cinsiyet, kontrast)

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
        rapor["toplam_kombin"] = len(tum_kombinler)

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
