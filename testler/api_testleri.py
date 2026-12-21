# api_testleri.py - Çalışan sunucuya karşı API testleri (başarılı + hatalı girişler)
"""
Önce sunucuyu başlat (baslat.bat), sonra: python api_testleri.py
Her test beklenen HTTP kodunu ve cevabın içeriğini kontrol eder.
"""
import sys
from pathlib import Path

PROJE = Path(__file__).resolve().parent.parent   # proje ana klasörü (testler/ klasörünün bir üstü)
sys.path.insert(0, str(PROJE))

import json
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ADRES = "http://127.0.0.1:8000"
KLASOR = PROJE


def istek(yol, veri=None, json_govde=None, dosya=None, dosya_adi="foto.jpg", yontem=None):
    basliklar = {}
    if json_govde is not None:
        veri = json.dumps(json_govde).encode()
        basliklar["Content-Type"] = "application/json"
    if dosya is not None:
        sinir = uuid.uuid4().hex
        veri = (f"--{sinir}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{dosya_adi}\"\r\n"
                f"Content-Type: image/jpeg\r\n\r\n").encode() + dosya + f"\r\n--{sinir}--\r\n".encode()
        basliklar["Content-Type"] = f"multipart/form-data; boundary={sinir}"
    r = urllib.request.Request(ADRES + yol, data=veri, headers=basliklar, method=yontem)
    try:
        with urllib.request.urlopen(r, timeout=120) as c:
            return c.status, json.loads(c.read() or b"null")
    except urllib.error.HTTPError as h:
        govde = h.read()
        try:
            return h.code, json.loads(govde)
        except ValueError:
            return h.code, govde.decode(errors="ignore")


FOTO_VUCUT = (KLASOR / "ornek_fotolar" / "vucut_3.jpg").read_bytes()
FOTO_YUZ = (KLASOR / "ornek_fotolar" / "yuz_2.jpg").read_bytes()

TESTLER = [
    # (ad, fonksiyon, beklenen kod, ek kontrol)
    ("Sağlık kontrolü", lambda: istek("/health"), 200, lambda c: c["durum"] == "calisiyor"),
    ("Tam boy fotoğraf analizi", lambda: istek("/analyze?mod=vucut", dosya=FOTO_VUCUT), 200,
     lambda c: c["vucut"]["basarili"] and c["vucut"]["tip"]),
    ("YSA ikinci görüşü cevapta", lambda: istek("/analyze?mod=vucut", dosya=FOTO_VUCUT), 200,
     lambda c: c["vucut"].get("ysa") is not None),
    ("Yakın yüz renk analizi", lambda: istek("/renk-analizi", dosya=FOTO_YUZ), 200,
     lambda c: c["basarili"] and c["mevsim"]),
    ("Geçersiz mod reddedilir", lambda: istek("/analyze?mod=yanlis", dosya=FOTO_VUCUT), 400, None),
    ("Fotoğraf olmayan dosya reddedilir", lambda: istek("/analyze", dosya=b"bu bir metin dosyasi"), 400, None),
    ("Boş dosya reddedilir", lambda: istek("/analyze", dosya=b""), 400, None),
    ("10 MB üstü dosya reddedilir", lambda: istek("/analyze", dosya=b"\xff" * (11 * 1024 * 1024)), 413, None),
    ("Dosyasız istek reddedilir", lambda: istek("/analyze", veri=b"", yontem="POST"), 422, None),
    ("Fotoğrafta insan yoksa açıklayıcı hata", lambda: istek("/analyze?mod=vucut", dosya=_bos_jpeg()),
     200, lambda c: c["vucut"]["basarili"] is False and c["vucut"]["hata"]),
    ("Doğru ölçü", lambda: istek("/olcu", json_govde={"gogus": 90, "bel": 65, "kalca": 92}), 200,
     lambda c: c["tip"] == "Kum Saati"),
    ("Sıfır ölçü reddedilir", lambda: istek("/olcu", json_govde={"gogus": 90, "bel": 0, "kalca": 92}), 400, None),
    ("Negatif ölçü reddedilir", lambda: istek("/olcu", json_govde={"gogus": -90, "bel": 65, "kalca": 92}), 400, None),
    ("Eksik alan reddedilir", lambda: istek("/olcu", json_govde={"gogus": 90}), 422, None),
    ("Sayı yerine metin reddedilir", lambda: istek("/olcu", json_govde={"gogus": "doksan", "bel": 65, "kalca": 92}), 422, None),
    ("Rapor: bilinen tip ve mevsim", lambda: istek("/rapor", json_govde={"tip": "Kum Saati", "mevsim": "Kış"}), 200,
     lambda c: len(c["kombinler"]) == 1 and c["kilitli_kombin_sayisi"] == 3),
    ("Rapor: etek istemeyene etek önerilmez",
     lambda: istek("/rapor", json_govde={"tip": "Armut (Üçgen)", "mevsim": "Yaz", "premium": True, "etek_istemiyor": True}), 200,
     lambda c: c["kombinler"] and not any("etek" in p["metin"].lower() for k in c["kombinler"] for p in k["parcalar"] if p["tur"] == "alt")),
    ("Rapor: istenmeyen renk kullanılmaz",
     lambda: istek("/rapor", json_govde={"tip": "Kum Saati", "mevsim": "Kış", "premium": True, "kacinilan_renkler": ["Saf beyaz", "Siyah"]}), 200,
     lambda c: c["kombinler"] and not ({"Saf beyaz", "Siyah"} & {p["renk_adi"] for k in c["kombinler"] for p in k["parcalar"]})),
    ("Rapor: hatalı tercih tipi reddedilir",
     lambda: istek("/rapor", json_govde={"tip": "Kum Saati", "kacinilan_renkler": "Siyah"}), 422, None),
    ("Rapor: bilinmeyen tip boş döner", lambda: istek("/rapor", json_govde={"tip": "Uzaylı"}), 200,
     lambda c: c["vucut"] is None and c["kombinler"] == []),
    ("Rehber", lambda: istek("/rehber"), 200, lambda c: len(c["vucut_tipleri"]) == 5 and len(c["mevsimler"]) == 4),
    ("Kombin fotoğrafı", lambda: _durum("/kombin-foto/elma_1.jpg"), 200, None),
    ("Klasör dışına çıkma denemesi engellenir", lambda: _durum("/kombin-foto/..%2Fmain.py"), 404, None),
    ("Ölçü: erkek ve boy", lambda: istek("/olcu", json_govde={"gogus": 110, "bel": 85, "kalca": 98, "cinsiyet": "erkek", "boy": 182}), 200,
     lambda c: c["gorunen_ad"] == "Ters Üçgen (V)" and c["boy_grubu"] == "Orta" and c["boy_onerileri"]),
    ("Ölçü: geçersiz boy reddedilir", lambda: istek("/olcu", json_govde={"gogus": 90, "bel": 65, "kalca": 92, "boy": 20}), 400, None),
    ("Rapor: erkek kombinleri", lambda: istek("/rapor", json_govde={"tip": "Dikdörtgen", "mevsim": "Yaz", "cinsiyet": "erkek"}), 200,
     lambda c: c["kombinler"] and c["kombinler"][0]["foto"].startswith("kombin-foto/erkek_")),
    ("Rapor: geçersiz cinsiyet reddedilir", lambda: istek("/rapor", json_govde={"tip": "Dikdörtgen", "cinsiyet": "x"}), 400, None),
    ("Keşfet: trendler ve analiz", lambda: istek("/kesfet"), 200,
     lambda c: len(c["trendler"]) >= 10 and c["arsiv"] and c["trendler"][0]["analiz"]["renkler"]),
    ("Keşfet: erkek filtresi", lambda: istek("/kesfet?cinsiyet=erkek"), 200,
     lambda c: all(t["cinsiyet"] in ("erkek", "hepsi") for t in c["trendler"])),
    ("Keşfet: mevsimine uyarla", lambda: istek("/kesfet/uyarla/likit-saten?mevsim=Sonbahar"), 200,
     lambda c: c["eslesmeler"] and 0 <= c["uyum"] <= 100),
    ("Keşfet: bilinmeyen trend 404", lambda: istek("/kesfet/uyarla/yok?mevsim=K%C4%B1%C5%9F"), 404, None),
    ("Keşfet: geçersiz mevsim 400", lambda: istek("/kesfet/uyarla/likit-saten?mevsim=Bahar"), 400, None),
    ("Keşfet: trend fotoğrafı", lambda: _durum("/kesfet-foto/likit-saten.jpg"), 200, None),
    ("Keşfet: haber başlıkları cevap verir", lambda: istek("/kesfet/haberler"), 200, lambda c: "haberler" in c),
    ("Keşfet: kadın rehberinde erkek modülü yok", lambda: istek("/kesfet/rehber?cinsiyet=kadin"), 200,
     lambda c: c["moduller"] and all(m["cinsiyet"] in ("kadin", "hepsi") for m in c["moduller"])),
    ("Keşfet: kadın filtresinde yalnız kadın trendi", lambda: istek("/kesfet?cinsiyet=kadin"), 200,
     lambda c: c["trendler"] and all(t["cinsiyet"] == "kadin" for t in c["trendler"])),
    ("Rapor: makyaj ve takı önerileri", lambda: istek("/rapor", json_govde={"tip": "Kum Saati", "mevsim": "Yaz", "kontrast": "Orta"}), 200,
     lambda c: c["makyaj_taki"]["makyaj"] and c["makyaj_taki"]["taslar"] and c["makyaj_taki"]["notlar"]),
    ("Rapor: look-first görünümler (Günlük/Ofis/Gece)",
     lambda: istek("/rapor", json_govde={"tip": "Kum Saati", "mevsim": "Kış", "kontrast": "Yüksek"}), 200,
     lambda c: [s["ad"] for s in c["gorunum"]["sekmeler"]] == ["Günlük", "Ofis", "Gece"] and c["toplam_kombin"] == 4
     and c["gorunum"]["detay"]["rozet"].startswith("Kontrast: Yüksek")),
    ("Görünüm fotoğrafı", lambda: _durum("/gorunum-foto/kadin_kis_gunluk.jpg"), 200, None),
    ("Rehber kartı fotoğrafı", lambda: _durum("/rehber-foto/cerceve-oranlari.jpg"), 200, None),
    ("Rapor: erkekte makyaj yerine aksesuar", lambda: istek("/rapor", json_govde={"tip": "Dikdörtgen", "mevsim": "Yaz", "cinsiyet": "erkek"}), 200,
     lambda c: c["makyaj_taki"]["makyaj"] is None and c["makyaj_taki"]["aksesuar"]),
]


def _bos_jpeg():
    import cv2
    import numpy as np
    return cv2.imencode(".jpg", np.full((480, 640, 3), 200, np.uint8))[1].tobytes()


def _durum(yol):
    try:
        with urllib.request.urlopen(ADRES + yol, timeout=30) as c:
            return c.status, None
    except urllib.error.HTTPError as h:
        return h.code, None


if __name__ == "__main__":
    gecen = 0
    for ad, f, beklenen, kontrol in TESTLER:
        try:
            kod, cevap = f()
            ok = kod == beklenen and (kontrol is None or bool(kontrol(cevap)))
        except Exception as hata:
            kod, cevap, ok = "hata", str(hata), False
        gecen += ok
        print(f"{'GEÇTİ' if ok else 'KALDI'}  {ad}  (beklenen {beklenen}, gelen {kod})")
        if not ok:
            print("        cevap:", str(cevap)[:200])
    print(f"\n{gecen}/{len(TESTLER)} API testi geçti")
