# ysa_vucut.py - Vücut tipi için NumPy ile sıfırdan Yapay Sinir Ağı (Hafta 11)
"""
Hafta 11'deki Calculator_with_ANN örneğindeki yapı kullanıldı:
  ReLU aktivasyonu, Xavier/Glorot ağırlık başlatma, ileri yayılım (feed forward),
  geri yayılım (back propagation) ve gradyan inişi.
Fark: çıktı katmanı 5 sınıflı softmax (5 vücut tipi), hata fonksiyonu çapraz entropi.

Girdi (3 özellik): omuz/kalça, bel/kalça, bel/omuz oranları (mesafeden bağımsız)
Çıktı: 5 vücut tipinin olasılıkları -> en yüksek olan tahmin, olasılığı güven

ÖNEMLİ SINIRLILIK: Gerçek insanlardan toplanmış etiketli bir veri setimiz yok.
Eğitim verisi, oranların gerçekçi aralıklarından rastgele üretilip kural tabanlı
sınıflandırıcıyla etiketlendi. Yani YSA kuralları ÖĞRENİYOR; kurallardan daha doğru
olamaz. Kazancı: sınırdaki ölçümlerde olasılık (güven) vermesi ve ders içeriğinin
(Hafta 11) projede kullanılması. Bu, sunumda açıkça söylenmeli.

Çalıştırma: python ysa_vucut.py   (eğitir, ölçer, ysa_agirliklar.npz ve raporlar/ysa_raporu.md yazar)
"""
from pathlib import Path

import numpy as np

KLASOR = Path(__file__).parent
AGIRLIK_DOSYASI = KLASOR / "ysa_agirliklar.npz"
SINIFLAR = ["Kum Saati", "Armut (Üçgen)", "Ters Üçgen", "Dikdörtgen", "Elma (Oval)"]

# body.py ile aynı karar eşikleri
OMUZ_KALCA_TOLERANS, KUM_SAATI_BEL_ORANI, ELMA_BEL_ORANI = 0.08, 0.78, 0.92


def kural_siniflandir(omuz_kalca, bel_kalca, bel_omuz):
    """body.py'deki kural tabanlı sınıflandırıcının aynısı (etiket üretmek için)."""
    if bel_kalca >= ELMA_BEL_ORANI and bel_omuz >= ELMA_BEL_ORANI:
        return "Elma (Oval)"
    if abs(omuz_kalca - 1) <= OMUZ_KALCA_TOLERANS:
        return "Kum Saati" if bel_kalca <= KUM_SAATI_BEL_ORANI else "Dikdörtgen"
    return "Ters Üçgen" if omuz_kalca > 1 else "Armut (Üçgen)"


def veri_uret(n, tohum):
    """Gerçekçi aralıklarda oran örnekleri üretir ve kuralla etiketler."""
    rng = np.random.default_rng(tohum)
    omuz_kalca = rng.uniform(0.78, 1.25, n)
    bel_kalca = rng.uniform(0.62, 1.08, n)
    bel_omuz = bel_kalca / omuz_kalca
    X = np.stack([omuz_kalca, bel_kalca, bel_omuz], axis=1)
    y = np.array([SINIFLAR.index(kural_siniflandir(*x)) for x in X])
    return X, y


# ----------------- Hafta 11'deki yardımcı fonksiyonlar -----------------
def relu(x):
    return np.maximum(0, x)


def relu_turevi(x):
    return np.where(x > 0, 1, 0)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)   # sayısal taşmayı önler
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class VucutYSA:
    """Girdi(3) -> gizli katman(lar) ReLU -> çıktı(5) softmax"""

    def __init__(self, gizli=(16, 8), ogrenme_orani=0.05, tohum=42):
        rng = np.random.default_rng(tohum)
        boyutlar = [3, *gizli, len(SINIFLAR)]
        # Xavier/Glorot başlatma: varyans = 2 / (giriş + çıkış)
        self.W = [rng.normal(0, np.sqrt(2 / (a + b)), (a, b)) for a, b in zip(boyutlar[:-1], boyutlar[1:])]
        self.b = [np.zeros((1, b)) for b in boyutlar[1:]]
        self.lr = ogrenme_orani
        self.ort = np.zeros(3)
        self.std = np.ones(3)

    def _normalize(self, X):
        return (X - self.ort) / self.std

    def ileri(self, X):
        """Feed forward: her katmanın çıktısını saklar (geri yayılım için)."""
        self.a = [X]
        self.z = []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = self.a[-1] @ W + b
            self.z.append(z)
            self.a.append(softmax(z) if i == len(self.W) - 1 else relu(z))
        return self.a[-1]

    def geri(self, y_onehot):
        """Back propagation: softmax + çapraz entropinin türevi = tahmin - gerçek."""
        n = y_onehot.shape[0]
        delta = (self.a[-1] - y_onehot) / n
        for i in reversed(range(len(self.W))):
            dW = self.a[i].T @ delta
            db = delta.sum(axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.W[i].T) * relu_turevi(self.z[i - 1])
            self.W[i] -= self.lr * dW
            self.b[i] -= self.lr * db

    def egit(self, X, y, epoch=400, parti=64, tohum=0):
        self.ort, self.std = X.mean(0), X.std(0) + 1e-8
        Xn = self._normalize(X)
        Y = np.eye(len(SINIFLAR))[y]
        rng = np.random.default_rng(tohum)
        kayiplar = []
        for e in range(epoch):
            sira = rng.permutation(len(Xn))
            for s in range(0, len(Xn), parti):
                idx = sira[s:s + parti]
                self.ileri(Xn[idx])
                self.geri(Y[idx])
            p = self.ileri(Xn)
            kayiplar.append(float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))))
        return kayiplar

    def olasiliklar(self, X):
        return self.ileri(self._normalize(np.atleast_2d(X)))

    def tahmin(self, X):
        return self.olasiliklar(X).argmax(axis=1)

    def kaydet(self, yol=AGIRLIK_DOSYASI):
        veri = {f"W{i}": W for i, W in enumerate(self.W)}
        veri.update({f"b{i}": b for i, b in enumerate(self.b)})
        np.savez(yol, ort=self.ort, std=self.std, katman=len(self.W), **veri)

    @classmethod
    def yukle(cls, yol=AGIRLIK_DOSYASI):
        d = np.load(yol)
        m = cls.__new__(cls)
        n = int(d["katman"])
        m.W = [d[f"W{i}"] for i in range(n)]
        m.b = [d[f"b{i}"] for i in range(n)]
        m.ort, m.std, m.lr = d["ort"], d["std"], 0.0
        return m


_model = None


def ysa_tahmin(omuz_kalca, bel_kalca, bel_omuz=None):
    """API ve uygulamalar için: {'tip', 'olasilik', 'olasiliklar'} ya da model yoksa None."""
    global _model
    if _model is None:
        if not AGIRLIK_DOSYASI.exists():
            return None
        _model = VucutYSA.yukle()
    if bel_omuz is None:
        bel_omuz = bel_kalca / omuz_kalca
    p = _model.olasiliklar([omuz_kalca, bel_kalca, bel_omuz])[0]
    i = int(p.argmax())
    return {"tip": SINIFLAR[i], "olasilik": round(float(p[i]), 3),
            "olasiliklar": {s: round(float(v), 3) for s, v in zip(SINIFLAR, p)}}


# ----------------- Değerlendirme metrikleri -----------------
def karmasiklik_matrisi(gercek, tahmin, k=len(SINIFLAR)):
    m = np.zeros((k, k), int)
    for g, t in zip(gercek, tahmin):
        m[g, t] += 1
    return m


def metrikler(gercek, tahmin):
    m = karmasiklik_matrisi(gercek, tahmin)
    dogruluk = np.trace(m) / m.sum()
    kesinlik = np.diag(m) / np.maximum(m.sum(0), 1)
    duyarlilik = np.diag(m) / np.maximum(m.sum(1), 1)
    f1 = 2 * kesinlik * duyarlilik / np.maximum(kesinlik + duyarlilik, 1e-12)
    return {"dogruluk": float(dogruluk), "kesinlik": kesinlik, "duyarlilik": duyarlilik,
            "f1": f1, "makro_f1": float(f1.mean()), "matris": m}


def main():
    X_egitim, y_egitim = veri_uret(4000, tohum=1)
    X_test, y_test = veri_uret(1000, tohum=2)

    surumler = {"v1: tek gizli katman (8)": (8,), "v2: iki gizli katman (16, 8) – Hafta 11 yapısı": (16, 8)}
    sonuclar = {}
    for ad, gizli in surumler.items():
        model = VucutYSA(gizli=gizli)
        kayip = model.egit(X_egitim, y_egitim)
        tahmin = model.tahmin(X_test)
        sonuclar[ad] = (model, kayip, metrikler(y_test, tahmin))
        print(f"{ad}: doğruluk %{sonuclar[ad][2]['dogruluk'] * 100:.1f}, makro F1 {sonuclar[ad][2]['makro_f1']:.3f}")

    en_iyi_ad = max(sonuclar, key=lambda k: sonuclar[k][2]["makro_f1"])
    en_iyi = sonuclar[en_iyi_ad][0]
    en_iyi.kaydet()

    # Ölçüm gürültüsüne dayanıklılık: oranlara ±0,02 standart sapmalı gürültü
    rng = np.random.default_rng(3)
    X_gurultu = X_test.copy()
    X_gurultu[:, :2] += rng.normal(0, 0.02, (len(X_test), 2))
    X_gurultu[:, 2] = X_gurultu[:, 1] / X_gurultu[:, 0]
    kural_gurultu = np.array([SINIFLAR.index(kural_siniflandir(*x)) for x in X_gurultu])
    ysa_gurultu = en_iyi.tahmin(X_gurultu)
    olas = en_iyi.olasiliklar(X_gurultu).max(axis=1)
    yanlis = ysa_gurultu != y_test
    m_kural, m_ysa = metrikler(y_test, kural_gurultu), metrikler(y_test, ysa_gurultu)

    satir = ["# YSA ile Vücut Tipi – Değerlendirme Raporu", "",
             "Eğitim: 4000 örnek · Test: 1000 örnek (eğitimde hiç görülmemiş) · 400 epoch · öğrenme oranı 0,05.",
             "Etiketler kural tabanlı sınıflandırıcıdan geldiği için bu sonuçlar YSA'nın kuralları ne kadar iyi "
             "öğrendiğini gösterir; gerçek insanlarda doğruluk ölçülmemiştir.", "",
             "## Model sürümleri", "", "| Sürüm | Doğruluk | Makro F1 | Son kayıp |", "|---|---|---|---|"]
    for ad, (_, kayip, m) in sonuclar.items():
        satir.append(f"| {ad} | %{m['dogruluk'] * 100:.1f} | {m['makro_f1']:.3f} | {kayip[-1]:.4f} |")
    m = sonuclar[en_iyi_ad][2]
    satir += ["", f"Seçilen: **{en_iyi_ad}**", "", "## Sınıf bazında (seçilen model)", "",
              "| Sınıf | Kesinlik | Duyarlılık | F1 |", "|---|---|---|---|"]
    for i, s in enumerate(SINIFLAR):
        satir.append(f"| {s} | {m['kesinlik'][i]:.3f} | {m['duyarlilik'][i]:.3f} | {m['f1'][i]:.3f} |")
    satir += ["", "## Karmaşıklık matrisi (satır: gerçek, sütun: tahmin)", "",
              "| | " + " | ".join(SINIFLAR) + " |", "|---" * (len(SINIFLAR) + 1) + "|"]
    for i, s in enumerate(SINIFLAR):
        satir.append(f"| {s} | " + " | ".join(str(v) for v in m["matris"][i]) + " |")
    satir += ["", "## Ölçüm gürültüsü (oranlara σ = 0,02 eklendi)", "",
              "| Yöntem | Gürültüsüz etiketle uyum |", "|---|---|",
              f"| Kural tabanlı | %{m_kural['dogruluk'] * 100:.1f} |",
              f"| YSA | %{m_ysa['dogruluk'] * 100:.1f} |", "",
              f"YSA'nın yanlış tahminlerinde ortalama olasılık: {olas[yanlis].mean():.2f}; "
              f"doğru tahminlerinde: {olas[~yanlis].mean():.2f}. "
              "Fark küçük olduğu için YSA olasılığı tek başına güvenilir bir güven skoru sayılmaz; "
              "uygulamada kural sonucunun yanında ikinci görüş olarak gösterilir."]
    (KLASOR / "raporlar" / "ysa_raporu.md").write_text("\n".join(satir) + "\n", encoding="utf-8")
    print("\n".join(satir))


if __name__ == "__main__":
    main()
