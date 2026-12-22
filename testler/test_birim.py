# test_birim.py - Görüntü işleme fonksiyonlarının birim testleri
"""
Kamera, model veya sunucu gerektirmeyen testler. Hem doğru girişleri hem de hatalı
girişleri ve sınır değerlerini dener. Çalıştırma: python test_birim.py
"""
import sys
from pathlib import Path

PROJE = Path(__file__).resolve().parent.parent   # proje ana klasörü (testler/ klasörünün bir üstü)
sys.path.insert(0, str(PROJE))

import traceback

import cv2
import numpy as np

import analiz_hatti as AH
from oneri_motoru import VERI, gerekceli_kurallar, olcuden_vucut_tipi, stil_raporu
from preprocess import clahe_uygula, dusuk_kontrast_mi, gri_dunya_beyaz_dengesi
from ysa_vucut import kural_siniflandir, ysa_tahmin

TESTLER = []


def test(fonk):
    TESTLER.append(fonk)
    return fonk


# ---------------- Ölçüden vücut tipi ----------------
@test
def olcu_kum_saati():
    assert olcuden_vucut_tipi(90, 65, 92)["tip"] == "Kum Saati"


@test
def olcu_armut():
    assert olcuden_vucut_tipi(85, 70, 100)["tip"] == "Armut (Üçgen)"


@test
def olcu_ters_ucgen():
    assert olcuden_vucut_tipi(105, 80, 92)["tip"] == "Ters Üçgen"


@test
def olcu_elma():
    assert olcuden_vucut_tipi(95, 92, 98)["tip"] == "Elma (Oval)"


@test
def olcu_dikdortgen():
    assert olcuden_vucut_tipi(90, 78, 92)["tip"] == "Dikdörtgen"


@test
def olcu_sifir_reddedilir():
    try:
        olcuden_vucut_tipi(90, 0, 95)
    except ValueError:
        return
    raise AssertionError("Sıfır ölçü kabul edildi")


@test
def olcu_negatif_reddedilir():
    try:
        olcuden_vucut_tipi(-90, 70, 95)
    except ValueError:
        return
    raise AssertionError("Negatif ölçü kabul edildi")


# ---------------- Oranlardan vücut tipi (sınır değerleri) ----------------
@test
def oran_sinir_omuz_kalca_tolerans():
    # tolerans 0,08: %7 fark dengeli, %9 fark ters üçgen
    assert AH.siniflandir(1.07, 0.70, 0.70 / 1.07) == "Kum Saati"
    assert AH.siniflandir(1.09, 0.70, 0.70 / 1.09) == "Ters Üçgen"


@test
def oran_sinir_bel():
    assert AH.siniflandir(1.0, 0.78, 0.78) == "Kum Saati"
    assert AH.siniflandir(1.0, 0.79, 0.79) == "Dikdörtgen"


@test
def iki_siniflandirici_ayni():
    # analiz_hatti ve ysa_vucut aynı kuralı kullanmalı
    rng = np.random.default_rng(0)
    for _ in range(500):
        ok, bk = rng.uniform(0.75, 1.25), rng.uniform(0.6, 1.1)
        assert AH.siniflandir(ok, bk, bk / ok) == kural_siniflandir(ok, bk, bk / ok)


# ---------------- Ön işleme ----------------
@test
def gray_world_sapmayi_azaltir():
    g = np.full((100, 100, 3), (90, 120, 170), np.uint8)   # sarı-turuncu ışık (BGR)
    cikti = gri_dunya_beyaz_dengesi(g)
    assert np.ptp(cikti.reshape(-1, 3).mean(0)) < np.ptp(g.reshape(-1, 3).mean(0))


@test
def clahe_kontrasti_artirir():
    rng = np.random.default_rng(1)
    karanlik = (rng.integers(20, 50, (120, 120, 3))).astype(np.uint8)
    assert dusuk_kontrast_mi(karanlik)
    assert clahe_uygula(karanlik)[:, :, 0].std() > karanlik[:, :, 0].std()


@test
def clahe_boyutu_korur():
    g = np.zeros((77, 133, 3), np.uint8)
    assert clahe_uygula(g).shape == g.shape


# ---------------- Kalite kontrolü ----------------
@test
def kalite_karanligi_yakalar():
    assert "Ortam karanlık" in AH.kalite_raporu(np.full((240, 320, 3), 20, np.uint8))["uyarilar"]


@test
def kalite_bulanikligi_yakalar():
    rng = np.random.default_rng(2)
    net = rng.integers(0, 255, (240, 320, 3)).astype(np.uint8)
    bulanik = cv2.GaussianBlur(net, (0, 0), 8)
    assert AH.kalite_raporu(net)["netlik"] > AH.kalite_raporu(bulanik)["netlik"]


# ---------------- Yüz cilt maskesi ----------------
@test
def maske_gozleri_ve_dudagi_disarida_birakir():
    aci = np.linspace(0, 2 * np.pi, 478, endpoint=False)
    nk = np.stack([200 + 120 * np.cos(aci), 200 + 140 * np.sin(aci)], 1).astype(np.float32)
    for grup, merkez in ((AH.SOL_GOZ, (160, 170)), (AH.SAG_GOZ, (240, 170)), (AH.DUDAK, (200, 270))):
        nk[grup] = np.array(merkez) + 12 * np.stack([np.cos(aci[:len(grup)] * 20), np.sin(aci[:len(grup)] * 20)], 1)
    maske = AH.yuz_cilt_maskesi((400, 400, 3), nk)
    assert maske[170, 160] == 0 and maske[170, 240] == 0 and maske[270, 200] == 0   # göz ve dudak yok
    assert maske[220, 200] == 255                                                    # yanak/burun var
    assert maske[70, 200] == 0                                                       # saç çizgisi yok


# ---------------- Öneriler ----------------
@test
def rapor_bilinmeyen_tipte_bos():
    r = stil_raporu("Uzaylı", "Kış")
    assert r["vucut"] is None and r["kombinler"] == []


@test
def ucretsiz_kullanici_1_ornek_kombin_gorur():
    r = stil_raporu("Kum Saati", "Kış", premium=False)
    assert len(r["kombinler"]) == 1 and r["kilitli_kombin_sayisi"] == 3


@test
def gerekce_uretilir():
    k = gerekceli_kurallar("Armut (Üçgen)", "Sonbahar", 0.88, 0.74, "Sıcak", 0.9)
    assert any("Kalçan omuzlarından %12 geniş" in s for s in k)


# ---------------- Kullanıcı tercihleri ----------------
@test
def tercih_etek_istemeyene_etek_onerilmez():
    r = stil_raporu("Armut (Üçgen)", "Yaz", premium=True, etek_istemiyor=True)
    altlar = [p["metin"] for k in r["kombinler"] for p in k["parcalar"] if p["tur"] == "alt"]
    assert altlar and not any("etek" in a.lower() for a in altlar)
    assert r["tercih_notu"] and "etekli" in r["tercih_notu"]


@test
def tercih_kacinilan_renk_kullanilmaz():
    palet = [r["ad"] for r in VERI["mevsimler"]["Kış"]["palet"]]
    istenmeyen = palet[:2]
    r = stil_raporu("Kum Saati", "Kış", premium=True, kacinilan_renkler=istenmeyen)
    kullanilan = {p["renk_adi"] for k in r["kombinler"] for p in k["parcalar"]}
    assert r["kombinler"] and not (kullanilan & set(istenmeyen))


@test
def tercih_yoksa_rapor_degismez():
    assert stil_raporu("Kum Saati", "Kış", True) == stil_raporu("Kum Saati", "Kış", True, False, ())


# ---------------- YSA ----------------
@test
def ysa_net_ornekte_kuralla_ayni():
    sonuc = ysa_tahmin(1.20, 0.75)   # omuzlar çok geniş
    assert sonuc is not None, "ysa_agirliklar.npz yok: önce python ysa_vucut.py çalıştır"
    assert sonuc["tip"] == "Ters Üçgen" and sonuc["olasilik"] > 0.9


@test
def ysa_olasiliklar_toplami_bir():
    p = ysa_tahmin(1.0, 0.8)["olasiliklar"]
    assert abs(sum(p.values()) - 1) < 0.01



# ---------------- Cinsiyet ve boy ----------------
@test
def cinsiyet_verilmezse_eski_sonuc():
    assert olcuden_vucut_tipi(90, 65, 92)["tip"] == olcuden_vucut_tipi(90, 65, 92, None, None)["tip"]


@test
def erkek_v_tipi():
    s = olcuden_vucut_tipi(110, 85, 98, "erkek", 180)
    assert s["tip"] == "Ters Üçgen" and s["gorunen_ad"] == "Ters Üçgen (V)"


@test
def erkek_oval():
    assert olcuden_vucut_tipi(100, 102, 103, "erkek")["gorunen_ad"] == "Oval"


@test
def boy_grubu_cinsiyete_gore():
    assert olcuden_vucut_tipi(90, 70, 95, "kadin", 165)["boy_grubu"] == "Orta"
    assert olcuden_vucut_tipi(100, 85, 98, "erkek", 165)["boy_grubu"] == "Kısa"
    assert olcuden_vucut_tipi(100, 85, 98, "erkek", 190)["boy_grubu"] == "Uzun"


@test
def gecersiz_boy_ve_cinsiyet_reddedilir():
    for argumanlar in ((90, 70, 95, "kadin", 50), (90, 70, 95, "baska", 170)):
        try:
            olcuden_vucut_tipi(*argumanlar)
            raise AssertionError("hata vermeliydi")
        except ValueError:
            pass


@test
def tutarsiz_olcu_uyarisi():
    assert "uyari" in olcuden_vucut_tipi(90, 140, 95, "kadin", 160)


@test
def erkek_raporunda_erkek_kombin_ve_foto():
    r = stil_raporu("Ters Üçgen", "Kış", True, cinsiyet="erkek", boy=178)
    assert r["vucut"]["gorunen_ad"] == "Ters Üçgen (V)" and r["boy"]["boy_grubu"] == "Orta"
    assert r["kombinler"] and all(k["foto"].startswith("kombin-foto/erkek_") for k in r["kombinler"])
    assert not any("etek" in p["metin"].lower() for k in r["kombinler"] for p in k["parcalar"])


# ---------------- Keşfet ----------------
@test
def kesfet_trend_analizi_renk_ve_kesim():
    import kesfet
    d = kesfet.trendler()
    assert len(d["trendler"]) >= 10
    for t in d["trendler"]:
        a = t["analiz"]
        assert a["renkler"] and a["kontrast"] in ("Düşük", "Orta", "Yüksek") and a["kesim"] and a["kumas_dokusu"]


@test
def kesfet_kirmizi_trendde_kirmizi_bulunur():
    import kesfet
    t = next(x for x in kesfet.trendler()["trendler"] if x["kimlik"] == "derin-kirmizi")
    assert any(r["ad"] in ("kırmızı", "bordo", "turuncu") for r in t["analiz"]["renkler"])


@test
def kesfet_cinsiyet_filtresi():
    import kesfet
    erkek = kesfet.trendler("erkek")["trendler"]
    assert erkek and all(t["cinsiyet"] in ("erkek", "hepsi") for t in erkek)


@test
def mevsime_uyarla_palet_renkleri():
    import kesfet
    u = kesfet.mevsime_uyarla("kobalt-mavisi", "Kış", VERI)
    palet = {r["hex"] for r in VERI["mevsimler"]["Kış"]["palet"]}
    assert 0 <= u["uyum"] <= 100 and all(e["senin_rengin"]["hex"] in palet for e in u["eslesmeler"])


@test
def delta_e_ayni_renk_sifir():
    import kesfet
    lab = kesfet.bgr_lab((40, 80, 200))
    assert kesfet.delta_e(lab, lab) == 0 and kesfet.delta_e(kesfet.bgr_lab((0, 0, 0)), kesfet.bgr_lab((255, 255, 255))) > 90


@test
def isik_sapmasi_sari_isigi_yakalar():
    import renk
    sari = np.full((200, 200, 3), (90, 170, 210), np.uint8)       # BGR: sarı-turuncu ışık
    notr = np.full((200, 200, 3), (150, 150, 150), np.uint8)
    assert renk.isik_rengi_sapmasi(sari)["uyari"] and renk.isik_rengi_sapmasi(notr)["uyari"] is None


@test
def rehber_modulleri_cinsiyete_gore_filtrelenir():
    import kesfet
    e = kesfet.rehber_modulleri("erkek")["moduller"]
    k = kesfet.rehber_modulleri("kadin")["moduller"]
    assert e and all(x["cinsiyet"] in ("erkek", "hepsi") for x in e) and e[0]["cinsiyet"] == "erkek"
    assert k and all(x["cinsiyet"] in ("kadin", "hepsi") for x in k) and k[0]["cinsiyet"] == "kadin"


@test
def kesfet_kadin_secilince_erkek_trendi_yok():
    import kesfet
    k = kesfet.trendler("kadin")["trendler"]
    assert k and all(t["cinsiyet"] == "kadin" for t in k)


# ---------------- Makyaj ve takı ----------------
@test
def makyaj_taki_kadin():
    from oneri_motoru import makyaj_taki
    m = makyaj_taki("Kış", "Yüksek", "Ters Üçgen", "kadin", 165)
    bolumler = {x["bolum"] for x in m["makyaj"]}
    assert {"Ruj", "Allık", "Far", "Göz kalemi"} <= bolumler and "gümüş" in m["metal"].lower()
    assert any("Kontrastın yüksek" in n for n in m["notlar"]) and any("V çizen" in n for n in m["notlar"])
    assert any(n.startswith("Takı ölçeği") for n in m["notlar"]) and m["taslar"]


@test
def makyaj_taki_erkekte_aksesuar():
    from oneri_motoru import makyaj_taki
    m = makyaj_taki("Sonbahar", None, None, "erkek")
    assert m["makyaj"] is None and m["aksesuar"] and "altın" in m["metal"].lower()


@test
def raporda_makyaj_taki_var():
    r = stil_raporu("Kum Saati", "İlkbahar", kontrast="Düşük")
    assert r["makyaj_taki"]["makyaj"] and r["makyaj_taki"]["mevsim"] == "İlkbahar"



# ---------------- Look-first sonuç: görünümler ve detay ----------------
@test
def gorunumler_her_mevsim_ve_cinsiyette_tam():
    from oneri_motoru import gorunumler
    for mevsim in ("İlkbahar", "Yaz", "Sonbahar", "Kış"):
        for cinsiyet in ("kadin", "erkek", None):
            g = gorunumler(mevsim, cinsiyet, "Orta")
            assert [x["anahtar"] for x in g["sekmeler"]] == ["gunluk", "ofis", "gece"]
            for x in g["sekmeler"]:
                assert 50 <= x["uyum"] <= 99 and x["makyaj"] and x["kombin"] and x["aksesuar"]
                assert (PROJE / x["foto"].replace("gorunum-foto", "gorunum_fotolar")).exists(), x["foto"]
            assert len(g["detay"]["noktalar"]) == 4 and g["detay"]["uygun"] and g["detay"]["kacin"]
            assert (PROJE / g["detay"]["foto"].replace("gorunum-foto", "gorunum_fotolar")).exists()


@test
def uyum_puani_palet_renginde_yuksek_ters_renkte_dusuk():
    from oneri_motoru import uyum_puani
    kis = [r["hex"] for r in VERI["mevsimler"]["Kış"]["palet"][:3]]
    assert uyum_puani(kis, "Kış") >= 97
    assert uyum_puani(["#F28C28", "#D4A94E", "#C9965E"], "Kış") < uyum_puani(kis, "Kış")


@test
def rehber_modullerinde_foto_ve_kategori():
    import kesfet
    for m in kesfet.rehber_modulleri()["moduller"]:
        assert m["kategori"] and m["kisa"] and (PROJE / m["foto"].replace("rehber-foto", "rehber_fotolar")).exists()


@test
def her_oneride_ornek_foto_var():
    from oneri_motoru import makyaj_taki, stil_raporu
    yollar = []
    for mevsim in ("Kış", "Yaz", "İlkbahar", "Sonbahar"):
        k = makyaj_taki(mevsim, "Yüksek", "Kum Saati", "kadin", 165)
        yollar += [b["foto"] for b in k["makyaj"]] + [k["taki_foto"], k["alt_ton"]["foto"], k["kontrast_notu"]["foto"]]
        e = makyaj_taki(mevsim, None, None, "erkek")
        yollar += [e["aksesuar_foto"], e["bakim_foto"], e["taki_foto"]]
    yollar.append(stil_raporu("Kum Saati", "Kış")["vucut"]["foto"].replace("kombin-foto", "kombin_fotolar"))
    for y in yollar:
        assert (PROJE / y.replace("rehber-foto", "rehber_fotolar")).exists(), y
    assert makyaj_taki("Kış")["alt_ton"]["ad"] == "Soğuk" and makyaj_taki("Sonbahar")["alt_ton"]["ad"] == "Sıcak"


@test
def rehber_madde_bazli_her_maddenin_kendi_gorseli_var():
    import kesfet
    for m in kesfet.rehber_modulleri()["moduller"]:
        for b in m["bolumler"]:
            assert len(b["ogeler"]) == len(b["maddeler"]) > 0, b["baslik"]
            fotolar = [o["foto"] for o in b["ogeler"]]
            assert len(set(fotolar)) == len(fotolar), b["baslik"]          # bölümde ortak görsel yok
            for o in b["ogeler"]:
                assert o["baslik"] and o["aciklama"] and o["baslik"] != b["baslik"] or len(b["ogeler"]) == 1
                assert (PROJE / o["foto"].replace("rehber-foto", "rehber_fotolar")).exists(), o["foto"]


@test
def json_dosyalarindaki_hicbir_gorsel_yolu_kirik_degil():
    import json, re
    klasor = {"rehber-foto": "rehber_fotolar", "gorunum-foto": "gorunum_fotolar",
              "kombin-foto": "kombin_fotolar", "kesfet-foto": "kesfet_fotolar"}
    yollar = []
    for ad in ("rehber_modulleri.json", "gorunumler.json", "trendler.json", "oneriler.json", "oneriler_erkek.json"):
        metin = (PROJE / ad).read_text(encoding="utf-8")
        yollar += re.findall(r'"((?:rehber|gorunum|kombin|kesfet)-foto/[^"]+)"', metin)
    assert len(yollar) > 80
    eksik = [y for y in yollar if not (PROJE / (klasor[y.split("/")[0]] + y[y.index("/"):])).exists()]
    assert not eksik, eksik[:5]


@test
def rehberin_her_kuralinda_ornek_foto_var():
    import kesfet
    for m in kesfet.rehber_modulleri()["moduller"]:
        for b in m["bolumler"]:
            assert (PROJE / b["foto"].replace("rehber-foto", "rehber_fotolar")).exists(), b["foto"]


if __name__ == "__main__":
    gecen = 0
    for t in TESTLER:
        try:
            t()
            gecen += 1
            print(f"GEÇTİ  {t.__name__}")
        except Exception:
            print(f"KALDI  {t.__name__}")
            traceback.print_exc()
    print(f"\n{gecen}/{len(TESTLER)} test geçti")
