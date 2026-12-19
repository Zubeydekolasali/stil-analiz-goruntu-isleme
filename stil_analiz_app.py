# stil_analiz_app.py - Stil Analiz masaüstü (Anaconda) uygulaması
"""
Mobil uygulamadaki bütün özelliklerin bilgisayar sürümü:
Ana sayfa · Vücut analizi (fotoğraf + ölçü) · Renk analizi · Stil raporu ve kombinler ·
Rehber · Premium (demo) — ve her analizde görüntü işleme adımlarının gösterimi.

Çalıştırma:
    conda activate stilanaliz
    streamlit run stil_analiz_app.py
"""
import base64
import glob
import os

import cv2
import numpy as np
import streamlit as st

import body
import renk as R
import skin
from oneri_motoru import VERI, olcuden_vucut_tipi, rehber, stil_raporu
from preprocess import boyutlandir, gri_dunya_beyaz_dengesi, gurultu_azalt, on_isle

st.set_page_config(page_title="Stil Analiz", page_icon="👗", layout="wide")

# ===================================================================
# Görünüm (marka renkleri ve yazı tipleri)
# ===================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;600&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label { font-family: 'Inter', sans-serif; }
h1, h2, h3, .serif { font-family: 'Playfair Display', serif !important; color: #562B1A !important; letter-spacing: .3px; }
.block-container { padding-top: 2rem; max-width: 1200px; }
.kart { background:#FAF7F2; border:1px solid #E3D8CC; border-radius:22px; padding:20px 22px; margin-bottom:14px; }
.hero { background:#562B1A; color:#FAF7F2; border-radius:24px; padding:30px 32px; margin-bottom:16px; }
.hero h2 { color:#FAF7F2 !important; margin:4px 0 8px 0; font-size:34px; }
.hero p { color:#EADBD0; margin:0; }
.ust { font-size:12px; letter-spacing:2.5px; color:#CB8A58; font-weight:600; }
.hero .ust { color:#F1DCC9; }
.buyuk { font-family:'Playfair Display', serif; font-size:30px; color:#562B1A; margin:2px 0 6px 0; }
.yumusak { color:#6E5A4E; font-size:14px; }
.etiket { display:inline-block; background:#F1DCC9; color:#562B1A; border-radius:999px; padding:5px 13px; font-size:13px; margin:3px 4px 3px 0; }
.serit { display:flex; gap:6px; margin:8px 0 18px 0; } .serit div { flex:1; height:6px; border-radius:9px; }
.renkler { display:flex; flex-wrap:wrap; gap:12px; margin:6px 0 10px 0; }
.renk { width:78px; text-align:center; font-size:12px; color:#6E5A4E; }
.nokta { width:48px; height:48px; border-radius:50%; margin:0 auto 6px auto; border:1px solid rgba(0,0,0,.12);
         display:flex; align-items:center; justify-content:center; color:#fff; font-size:18px; }
.kilit { background:#F1DCC9; border-radius:22px; padding:18px 22px; color:#562B1A; margin-bottom:12px; }
.gizlilik { background:#E9E4E0; border-radius:16px; padding:12px 16px; color:#6E5A4E; font-size:13px; margin-top:10px; }
.kombin { display:flex; gap:18px; align-items:center; }
.kombin svg { background:#EFE8DF; border-radius:16px; padding:8px; flex-shrink:0; }
.parca { display:flex; align-items:center; gap:8px; margin:6px 0; font-size:14px; color:#2E1A12; }
.parca span.d { width:13px; height:13px; border-radius:50%; display:inline-block; border:1px solid rgba(0,0,0,.15); }
.premium { background:#2B1610; color:#FAF7F2; border-radius:24px; padding:32px; }
.premium h2 { color:#FAF7F2 !important; }
.stButton > button { border-radius:999px; }
div[data-testid="stSidebar"] { background:#F5EFE8; }
</style>
""", unsafe_allow_html=True)

MARKA = ["#B1BDC0", "#B29F91", "#CB8A58", "#562B1A", "#627281"]
SERIT = '<div class="serit">' + "".join(f'<div style="background:{r}"></div>' for r in MARKA) + "</div>"
GIZLILIK = ('<div class="gizlilik">🔒 <b>Gizlilik:</b> Fotoğrafın yalnızca bu bilgisayarda, bellekte işlenir; '
            'hiçbir yere gönderilmez ve kaydedilmez.</div>')

# ===================================================================
# Oturum durumu (profil, sonuçlar, premium)
# ===================================================================
ss = st.session_state
for anahtar, deger in dict(
        sayfa="🏠 Ana Sayfa", premium=False, vucut_tipi=None, mevsim=None,
        vucut=None, cilt=None, analiz_gorseli=None, vucut_adimlari=None,
        olcu=None, renk=None, renk_gorseli=None, yuz_kesiti=None, renk_adimlari=None).items():
    ss.setdefault(anahtar, deger)

SAYFALAR = ["🏠 Ana Sayfa", "◎ Vücut Analizi", "◐ Renk Analizi", "❖ Rehber", "✦ Premium"]


def git(sayfa):
    ss.sayfa = sayfa


# ===================================================================
# Yardımcılar
# ===================================================================
def baytlardan_goruntu(veri):
    return cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR)


def dosyadan_goruntu(yol):
    return cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_COLOR)


def b64_goruntu(metin, bayrak=cv2.IMREAD_UNCHANGED):
    import base64
    return cv2.imdecode(np.frombuffer(base64.b64decode(metin), np.uint8), bayrak)


def resim(img, baslik=None):
    if img is None:
        return
    if img.ndim == 2:
        st.image(img, caption=baslik, use_container_width=True, clamp=True)
    elif img.shape[2] == 4:
        st.image(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA), caption=baslik, use_container_width=True)
    else:
        st.image(img, caption=baslik, channels="BGR", use_container_width=True)


def fotograf_sec(anahtar, ornek_deseni, aciklama):
    """Kamera, dosya yükleme veya örnek fotoğraftan bir görüntü döndürür."""
    kaynak = st.radio("Fotoğraf kaynağı", ["📷 Kamera", "📁 Dosya yükle", "🖼 Örnek fotoğraf"],
                      horizontal=True, key=f"{anahtar}_kaynak")
    goruntu = None
    if kaynak.startswith("📷"):
        foto = st.camera_input(aciklama, key=f"{anahtar}_kamera")
        if foto is not None:
            goruntu = baytlardan_goruntu(foto.getvalue())
    elif kaynak.startswith("📁"):
        foto = st.file_uploader("Bir fotoğraf seç (JPG / PNG)", type=["jpg", "jpeg", "png"], key=f"{anahtar}_dosya")
        if foto is not None:
            goruntu = baytlardan_goruntu(foto.getvalue())
    else:
        dosyalar = sorted(glob.glob(os.path.join("ornek_fotolar", ornek_deseni)))
        if not dosyalar:
            st.warning("ornek_fotolar klasöründe örnek fotoğraf bulunamadı.")
        else:
            secim = st.selectbox("Örnek fotoğraf", dosyalar, format_func=os.path.basename, key=f"{anahtar}_ornek")
            goruntu = dosyadan_goruntu(secim)
    return goruntu


def renk_kutulari(renkler, kacin=False):
    html = '<div class="renkler">'
    for r in renkler:
        isaret = "✕" if kacin else ""
        html += f'<div class="renk"><div class="nokta" style="background:{r["hex"]}">{isaret}</div>{r["ad"]}</div>'
    return html + "</div>"


def kiyafet_svg(parcalar):
    """Mobil uygulamadaki kıyafet çizimlerinin SVG karşılığı."""
    w, h = 84, 136
    sekiller = {
        "bluz": [(.38, .05), (.28, .08), (.15, .18), (.22, .24), (.31, .17), (.32, .41), (.68, .41), (.69, .17),
                 (.78, .24), (.85, .18), (.72, .08), (.62, .05), (.50, .13)],
        "kazak": [(.40, .05), (.27, .08), (.12, .36), (.20, .38), (.31, .18), (.32, .42), (.68, .42), (.69, .18),
                  (.80, .38), (.88, .36), (.73, .08), (.60, .05), (.50, .09)],
        "ceket": [(.40, .05), (.26, .08), (.11, .38), (.19, .40), (.30, .18), (.30, .47), (.70, .47), (.70, .18),
                  (.81, .40), (.89, .38), (.74, .08), (.60, .05), (.50, .24)],
        "a_etek": [(.33, .40), (.67, .40), (.84, .74), (.16, .74)],
        "kalem_etek": [(.32, .40), (.68, .40), (.66, .74), (.34, .74)],
        "pantolon": [(.32, .40), (.68, .40), (.66, .91), (.53, .91), (.50, .52), (.47, .91), (.34, .91)],
        "genis_pantolon": [(.32, .40), (.68, .40), (.77, .91), (.53, .91), (.50, .54), (.47, .91), (.23, .91)],
    }

    def poligon(ad, renk):
        noktalar = " ".join(f"{x * w:.1f},{y * h:.1f}" for x, y in sekiller.get(ad, sekiller["a_etek"]))
        return f'<polygon points="{noktalar}" fill="{renk}" stroke="rgba(0,0,0,.2)" stroke-width="1"/>'

    parca = {p["tur"]: p for p in parcalar}
    svg = f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">'
    alt, ust, ayak = parca.get("alt"), parca.get("ust"), parca.get("ayakkabi")
    if alt and alt["sekil"] not in ("pantolon", "genis_pantolon"):
        svg += f'<rect x="{.39 * w}" y="{.72 * h}" width="{.07 * w}" height="{.2 * h}" fill="#E9C9AE"/>'
        svg += f'<rect x="{.54 * w}" y="{.72 * h}" width="{.07 * w}" height="{.2 * h}" fill="#E9C9AE"/>'
    if alt:
        svg += poligon(alt["sekil"], alt["hex"])
    if ust:
        svg += poligon(ust["sekil"], ust["hex"])
    ayak_renk = ayak["hex"] if ayak else "#562B1A"
    svg += f'<ellipse cx="{.395 * w}" cy="{.94 * h}" rx="{.095 * w}" ry="{.03 * h}" fill="{ayak_renk}"/>'
    svg += f'<ellipse cx="{.605 * w}" cy="{.94 * h}" rx="{.095 * w}" ry="{.03 * h}" fill="{ayak_renk}"/>'
    return svg + "</svg>"


# ===================================================================
# Görüntü işleme adımlarını hesaplayan fonksiyonlar ("analiz adımları")
# ===================================================================
def vucut_adimlarini_hesapla(goruntu):
    import mediapipe as mp
    kucuk = boyutlandir(goruntu)
    dengeli = gri_dunya_beyaz_dengesi(kucuk)
    islenmis = gurultu_azalt(dengeli)
    adimlar = [("1) Orijinal (1080 px)", kucuk), ("2) Gray World beyaz dengesi", dengeli)]
    rgb = cv2.cvtColor(islenmis, cv2.COLOR_BGR2RGB)
    poz = body._poz_bulucu.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if poz.pose_landmarks and poz.segmentation_masks:
        h, w = islenmis.shape[:2]
        noktali = islenmis.copy()
        for n in poz.pose_landmarks[0]:
            cv2.circle(noktali, (int(n.x * w), int(n.y * h)), 5, (0, 0, 255), -1)
        maske = np.squeeze(poz.segmentation_masks[0].numpy_view())
        esikli = (maske > 0.5).astype(np.uint8) * 255
        cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        morf = cv2.morphologyEx(cv2.morphologyEx(esikli, cv2.MORPH_OPEN, cekirdek), cv2.MORPH_CLOSE, cekirdek)
        adimlar += [("3) 33 vücut noktası", noktali), ("4) Segmentasyon maskesi", (maske * 255).astype(np.uint8)),
                    ("5) Eşikleme (> 0,5)", esikli), ("6) Açma + kapama (morfoloji)", morf)]
    return adimlar


def renk_adimlarini_hesapla(goruntu):
    yuz = boyutlandir(goruntu)
    nk = R.yuz_noktalari(yuz)
    if nk is None:
        return []
    noktali = yuz.copy()
    for p in nk:
        cv2.circle(noktali, R._nokta(p), 1, (0, 255, 0), -1)
    oval = nk[R.YUZ_OVALI].astype(np.int32)
    cv2.polylines(noktali, [oval], True, (255, 255, 255), 2)
    x, y, yw, yh = cv2.boundingRect(oval)
    bolgeler = yuz.copy()
    for i in (R.SOL_YANAK, R.SAG_YANAK, R.ALIN):
        cv2.circle(bolgeler, R._nokta(nk[i]), int(yw * 0.07), (0, 255, 0), 3)
    ycrcb = cv2.cvtColor(yuz, cv2.COLOR_BGR2YCrCb)
    cilt_maskesi = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    gri = cv2.cvtColor(yuz, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.convertScaleAbs(cv2.Laplacian(gri, cv2.CV_64F))
    return [("1) 478 yüz noktası ve yüz ovali", noktali), ("2) Yanak ve alın örnek bölgeleri", bolgeler),
            ("3) YCrCb cilt maskesi", cilt_maskesi), ("4) Laplacian (netlik kontrolü)", laplacian)]


def adimlari_goster(adimlar, baslik):
    if not adimlar:
        return
    with st.expander(f"🔬 {baslik}", expanded=False):
        for i in range(0, len(adimlar), 3):
            sutunlar = st.columns(3)
            for sutun, (ad, img) in zip(sutunlar, adimlar[i:i + 3]):
                with sutun:
                    resim(img, ad)


def drapaj(kesit, hex_renk, boyut=240):
    r, g, b = int(hex_renk[1:3], 16), int(hex_renk[3:5], 16), int(hex_renk[5:7], 16)
    zemin = np.full((boyut, boyut, 3), (b, g, r), np.uint8)
    oran = min(boyut * 0.92 / kesit.shape[0], boyut * 0.92 / kesit.shape[1])
    k = cv2.resize(kesit, (int(kesit.shape[1] * oran), int(kesit.shape[0] * oran)))
    kh, kw = k.shape[:2]
    x0, y0 = (boyut - kw) // 2, boyut - kh
    alfa = k[:, :, 3:4] / 255.0
    bolge = zemin[y0:y0 + kh, x0:x0 + kw].astype(np.float32)
    zemin[y0:y0 + kh, x0:x0 + kw] = (k[:, :, :3] * alfa + bolge * (1 - alfa)).astype(np.uint8)
    mask = np.zeros((boyut, boyut), np.uint8)
    cv2.circle(mask, (boyut // 2, boyut // 2), boyut // 2, 255, -1)
    sonuc = np.full((boyut, boyut, 3), (242, 247, 250), np.uint8)
    sonuc[mask > 0] = zemin[mask > 0]
    return sonuc


# ===================================================================
# Kartlar ve stil raporu
# ===================================================================
def palet_karti(m):
    st.markdown(f"""<div class="kart"><div class="ust">RENK MEVSİMİ</div>
    <div class="buyuk">{m['simge']} {m['ad']}</div><div class="yumusak">{m['tanim']}</div>
    <p style="margin:14px 0 4px 0"><b>Paletin</b></p>{renk_kutulari(m['palet'])}
    <p style="margin:10px 0 4px 0"><b>Kaçınman gerekenler</b></p>{renk_kutulari(m['kacin'], kacin=True)}
    <span class="etiket">Takılar: {m['metal']}</span></div>""", unsafe_allow_html=True)


def vucut_rehber_karti(v):
    yakisanlar = "".join(
        f"<p style='margin:10px 0 2px 0'><b>{k}</b></p><ul style='margin:0'>" + "".join(f"<li>{x}</li>" for x in liste) + "</ul>"
        for k, liste in v["yakisanlar"].items())
    kacin = "".join(f"<li>{x}</li>" for x in v["kacin"])
    st.markdown(f"""<div class="kart"><div class="ust">VÜCUT TİPİ</div>
    <div class="buyuk">{v['simge']} {v['ad']}</div><div class="yumusak">{v['tanim']}</div>
    <div style="background:#F1DCC9;border-radius:16px;padding:12px 16px;margin:14px 0;color:#562B1A">
    <div class="ust" style="color:#562B1A">HEDEF</div>{v['hedef']}</div>
    <p style="margin:0"><b>✓ Sana yakışanlar</b></p>{yakisanlar}
    <p style="margin:12px 0 2px 0;color:#8A3A26"><b>✕ Kaçın</b></p><ul style='margin:0'>{kacin}</ul></div>""",
                unsafe_allow_html=True)


def kombin_karti(k):
    parcalar = "".join(f'<div class="parca"><span class="d" style="background:{p["hex"]}"></span>{p["metin"]}</div>'
                       for p in k["parcalar"])
    gorsel = kiyafet_svg(k['parcalar'])
    if k.get("foto"):
        # Gerçek bir insanın giydiği örnek kombin fotoğrafı (kombin_fotolar klasörü)
        yol = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kombin_fotolar", os.path.basename(k["foto"]))
        if os.path.exists(yol):
            with open(yol, "rb") as f:
                veri = base64.b64encode(f.read()).decode("ascii")
            gorsel = (f'<img src="data:image/jpeg;base64,{veri}" style="width:150px;height:220px;'
                      f'object-fit:cover;border-radius:16px;flex-shrink:0">')
    st.markdown(f"""<div class="kart"><div class="kombin">{gorsel}
    <div><div class="serif" style="font-size:20px;margin-bottom:6px">{k['baslik']}</div>{parcalar}</div></div></div>""",
                unsafe_allow_html=True)


def kilit_karti(baslik, aciklama, anahtar):
    st.markdown(f'<div class="kilit"><b>✦ {baslik}</b><br><span class="yumusak">{aciklama}</span></div>',
                unsafe_allow_html=True)
    st.button("Premium'a geç →", key=anahtar, on_click=git, args=("✦ Premium",))


def stil_raporu_goster(anahtar):
    if not ss.vucut_tipi and not ss.mevsim:
        return
    rapor = stil_raporu(ss.vucut_tipi, ss.mevsim, ss.premium)
    st.markdown("## ✦ Stil raporun")
    sol, sag = st.columns(2)
    with sol:
        if rapor["renk"]:
            palet_karti(rapor["renk"])
        else:
            st.info("Kombinlerini sana yakışan renklerle eşleştirmek için renk analizi yap.")
            st.button("Renk analizi yap →", key=f"{anahtar}_renkegit", on_click=git, args=("◐ Renk Analizi",))
    with sag:
        if rapor["vucut"]:
            vucut_rehber_karti(rapor["vucut"])
        else:
            st.info("Kombin önerileri için vücut tipini de öğren.")
            st.button("Vücut analizi yap →", key=f"{anahtar}_vucutegit", on_click=git, args=("◎ Vücut Analizi",))

    if rapor["kombinler"]:
        st.markdown("### Senin için seçtiğimiz kombinler")
        sutunlar = st.columns(2)
        for i, k in enumerate(rapor["kombinler"]):
            with sutunlar[i % 2]:
                kombin_karti(k)
    if rapor["kilitli_kombin_sayisi"] > 0 and not ss.premium:
        kilit_karti(f"+{rapor['kilitli_kombin_sayisi']} kombin daha", "Tüm kişisel kombinlerini Premium ile aç.",
                    f"{anahtar}_kilit")


# ===================================================================
# Kenar çubuğu
# ===================================================================
with st.sidebar:
    st.markdown('<div class="serif" style="font-size:28px;letter-spacing:3px">STİL ANALİZ</div>'
                '<div class="yumusak">Kişisel stilistin bilgisayarında</div>' + SERIT, unsafe_allow_html=True)
    st.radio("Menü", SAYFALAR, key="sayfa", label_visibility="collapsed")
    st.markdown("---")
    st.markdown(f"""<div class="ust">PROFİLİN</div>
    <p style="margin:6px 0 0 0" class="yumusak">Vücut tipi</p><b>{ss.vucut_tipi or "Henüz yok"}</b>
    <p style="margin:8px 0 0 0" class="yumusak">Renk mevsimi</p><b>{ss.mevsim or "Henüz yok"}</b>""",
                unsafe_allow_html=True)
    if ss.premium:
        st.markdown('<br><span class="etiket" style="background:#562B1A;color:#FAF7F2">✦ Premium üyesin</span>',
                    unsafe_allow_html=True)

sayfa = ss.sayfa

# ===================================================================
# ANA SAYFA
# ===================================================================
if sayfa == "🏠 Ana Sayfa":
    st.markdown('<div class="ust">HOŞ GELDİN</div><h1 style="letter-spacing:4px;margin-top:0">STİL ANALİZ</h1>'
                '<div class="yumusak">Vücut tipini ve sana yakışan renkleri keşfet.</div>' + SERIT,
                unsafe_allow_html=True)
    st.markdown("""<div class="hero"><div class="ust">KİŞİSEL STİL RAPORU</div><h2>Tam Stil Analizi</h2>
    <p>Tek bir tam boy fotoğrafla vücut tipini ve ten rengini birlikte analiz et, sana özel kombinleri gör.</p></div>""",
                unsafe_allow_html=True)
    st.button("Başla  →", type="primary", on_click=git, args=("◎ Vücut Analizi",))

    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown('<div class="kart"><div style="font-size:26px;color:#CB8A58">◎</div><b>Vücut Tipi Analizi</b>'
                    '<div class="yumusak">Fotoğrafınla ya da ölçülerinle</div></div>', unsafe_allow_html=True)
        st.button("Vücut analizi", key="kis_v", on_click=git, args=("◎ Vücut Analizi",), use_container_width=True)
    with s2:
        st.markdown('<div class="kart"><div style="font-size:26px;color:#CB8A58">◐</div><b>Renk Analizi</b>'
                    '<div class="yumusak">Ten, saç ve göz rengine göre</div></div>', unsafe_allow_html=True)
        st.button("Renk analizi", key="kis_r", on_click=git, args=("◐ Renk Analizi",), use_container_width=True)
    with s3:
        st.markdown('<div class="kart"><div style="font-size:26px;color:#CB8A58">❖</div><b>Rehber</b>'
                    '<div class="yumusak">Vücut tipleri ve renk mevsimleri</div></div>', unsafe_allow_html=True)
        st.button("Rehbere git", key="kis_g", on_click=git, args=("❖ Rehber",), use_container_width=True)

    st.markdown("### Profilin")
    p1, p2 = st.columns(2)
    with p1:
        st.markdown(f'<div class="kart"><div class="ust">VÜCUT TİPİ</div><div class="buyuk">{ss.vucut_tipi or "—"}</div></div>',
                    unsafe_allow_html=True)
        if not ss.vucut_tipi:
            st.button("Analiz et →", key="prof_v", on_click=git, args=("◎ Vücut Analizi",))
    with p2:
        st.markdown(f'<div class="kart"><div class="ust">RENK MEVSİMİ</div><div class="buyuk">{ss.mevsim or "—"}</div></div>',
                    unsafe_allow_html=True)
        if not ss.mevsim:
            st.button("Analiz et →", key="prof_r", on_click=git, args=("◐ Renk Analizi",))

    stil_raporu_goster("ana")
    if not ss.premium:
        kilit_karti("Stil Analiz Premium", "Sınırsız kombin, sanal drapaj ve detaylı rapor.", "ana_premium")

# ===================================================================
# VÜCUT ANALİZİ
# ===================================================================
elif sayfa == "◎ Vücut Analizi":
    st.markdown('<div class="ust">VÜCUT ANALİZİ</div><h1 style="margin-top:0">Vücut tipini keşfet</h1>',
                unsafe_allow_html=True)
    sekme_foto, sekme_olcu = st.tabs(["📷 Fotoğrafla", "📏 Ölçülerimle"])

    with sekme_foto:
        sol, sag = st.columns([1, 1])
        with sol:
            st.markdown('<div class="yumusak">Tam boy, önden ve kolların gövdeden hafif ayrı durduğu bir fotoğraf seç.</div>',
                        unsafe_allow_html=True)
            goruntu = fotograf_sec("vucut", "vucut_*.jpg", "Tam boy fotoğraf çek")
            mod = st.radio("Analiz modu", ["Tam analiz (vücut + ten)", "Sadece vücut", "Sadece ten"],
                           horizontal=True, key="vucut_mod")
            if goruntu is not None and st.button("🔍 Analiz et", type="primary", use_container_width=True):
                with st.spinner("Fotoğrafın analiz ediliyor…"):
                    islenmis = on_isle(goruntu)
                    cizim = islenmis.copy()
                    ss.vucut = body.vucut_analizi(islenmis, cizim) if mod != "Sadece ten" else None
                    ss.cilt = skin.cilt_analizi(islenmis, cizim) if mod != "Sadece vücut" else None
                    if ss.cilt is not None and not ss.cilt.get("basarili"):
                        # Uzak fotoğraf: başı kırp, büyüt ve teni orada ölç
                        uzak = body.uzak_yuzden_cilt(islenmis, cizim)
                        if uzak is not None and uzak.get("basarili"):
                            ss.cilt = uzak
                    ss.analiz_gorseli = cizim
                    ss.vucut_adimlari = vucut_adimlarini_hesapla(goruntu)
                    if ss.vucut and ss.vucut["basarili"]:
                        ss.vucut_tipi = ss.vucut["tip"]
                    if ss.cilt and ss.cilt["basarili"]:
                        ss.mevsim = ss.cilt["mevsim"]
                hatalar = [s["hata"] for s in (ss.vucut, ss.cilt) if s and not s["basarili"]]
                for h in hatalar:
                    st.error(h)
                if not hatalar:
                    st.success("Analiz tamamlandı. Sonucun profiline kaydedildi.")
            with st.expander("📐 Duruş ve çekim rehberi"):
                st.markdown("1. Kameraya önden bak, ayakların omuz genişliğinde dursun.\n"
                            "2. Kollarını gövdenden hafifçe ayır, ellerini beline koyma.\n"
                            "3. Vücuduna oturan kıyafetler seç; bol kıyafet ölçümü bozar.\n"
                            "4. Sade bir arka plan ve gün ışığı kullan, tam boy görün.")
            st.markdown(GIZLILIK, unsafe_allow_html=True)
        with sag:
            v, c = ss.vucut, ss.cilt
            if v and v["basarili"]:
                st.markdown(f"""<div class="hero"><div class="ust">VÜCUT TİPİN</div><h2>{v['tip']}</h2><p>{v['aciklama']}</p></div>
                <span class="etiket">Omuz / kalça: {v['omuz_kalca']}</span><span class="etiket">Bel / kalça: {v['bel_kalca']}</span>""",
                            unsafe_allow_html=True)
            if c and c["basarili"]:
                st.markdown(f"""<div class="kart" style="margin-top:12px"><div class="ust">TEN RENGİN</div>
                <div style="display:flex;gap:16px;align-items:center;margin-top:8px">
                <div class="nokta" style="background:{c['renk_hex']};width:56px;height:56px;margin:0"></div>
                <div><b>{c['ten_tonu']}</b><br><span class="yumusak">Alt ton: {c['alt_ton']} · Mevsim: {c['mevsim']}</span></div></div></div>""",
                            unsafe_allow_html=True)
            resim(ss.analiz_gorseli, "Analiz görseli: silüet, omuz / bel / kalça ölçümü")
        adimlari_goster(ss.vucut_adimlari, "Görüntü işleme adımları (vücut)")

    with sekme_olcu:
        st.markdown('<div class="yumusak">Mezurayı yere paralel tut. Göğsü en dolgun yerinden, beli en ince yerinden, '
                    'kalçayı en geniş yerinden ölç.</div>', unsafe_allow_html=True)
        o1, o2, o3 = st.columns(3)
        gogus = o1.text_input("Göğüs (cm)", placeholder="Örn: 90")
        bel = o2.text_input("Bel (cm)", placeholder="Örn: 70")
        kalca = o3.text_input("Kalça (cm)", placeholder="Örn: 98")

        def olcu_kontrol(ad, deger):
            if not deger.strip():
                return f"{ad}: bu alan boş bırakılamaz."
            try:
                sayi = float(deger.replace(",", "."))
            except ValueError:
                return f"{ad}: geçerli bir sayı gir."
            if sayi <= 0:
                return f"{ad}: ölçü sıfırdan büyük olmalı."
            if not 40 <= sayi <= 200:
                return f"{ad}: 40 ile 200 cm arasında bir değer gir."
            return None

        st.info("💡 İnce bir kıyafetle ölç, mezurayı sıkmadan ve gevşek bırakmadan tut, nefesini tutma.")
        if st.button("Vücut Tipimi Hesapla", type="primary", use_container_width=True):
            hatalar = [h for h in (olcu_kontrol("Göğüs", gogus), olcu_kontrol("Bel", bel), olcu_kontrol("Kalça", kalca)) if h]
            if hatalar:
                for h in hatalar:
                    st.error(h)
            else:
                ss.olcu = olcuden_vucut_tipi(*(float(x.replace(",", ".")) for x in (gogus, bel, kalca)))
                ss.vucut_tipi = ss.olcu["tip"]
                st.success("Hesaplandı. Sonucun profiline kaydedildi.")
        if ss.olcu:
            st.markdown(f"""<div class="hero"><div class="ust">VÜCUT TİPİN</div><h2>{ss.olcu['tip']}</h2></div>
            <span class="etiket">Bel / kalça: {ss.olcu['bel_kalca']}</span>
            <span class="etiket">Göğüs − kalça: {ss.olcu['gogus_kalca_farki']} cm</span>""", unsafe_allow_html=True)

    stil_raporu_goster("vucut")

# ===================================================================
# RENK ANALİZİ
# ===================================================================
elif sayfa == "◐ Renk Analizi":
    st.markdown('<div class="ust">RENK ANALİZİ</div><h1 style="margin-top:0">Sana yakışan renkleri bul</h1>'
                '<div class="yumusak">Ten, saç ve göz rengini analiz ederek renk mevsimini ve sana en çok yakışan '
                'renk paletini çıkarırız.</div>'
                '<span class="etiket">☀ Gün ışığı</span><span class="etiket">Makyajsız</span>'
                '<span class="etiket">Saçın görünsün</span>', unsafe_allow_html=True)
    sol, sag = st.columns([1, 1])
    with sol:
        goruntu = fotograf_sec("renk", "yuz_*.jpg", "Yüzünün yakın fotoğrafını çek")
        if goruntu is not None and st.button("🎨 Renklerimi analiz et", type="primary", use_container_width=True):
            with st.spinner("Renklerin analiz ediliyor…"):
                sonuc = R.renk_analizi(boyutlandir(goruntu))
            if not sonuc["basarili"]:
                st.error(sonuc["hata"])
            else:
                ss.renk_gorseli = b64_goruntu(sonuc.pop("islenmis_goruntu"), cv2.IMREAD_COLOR)
                ss.yuz_kesiti = b64_goruntu(sonuc.pop("yuz_kesiti"))
                ss.renk = sonuc
                ss.mevsim = sonuc["mevsim"]
                ss.renk_adimlari = renk_adimlarini_hesapla(goruntu)
                st.success("Analiz tamamlandı. Sonucun profiline kaydedildi.")
        with st.expander("📸 Nasıl çekilmeli?"):
            st.markdown("1. Pencereye dönük dur; doğrudan güneş veya flaş kullanma.\n"
                        "2. Yüzün kadrajın büyük kısmını kaplasın, önden bak.\n"
                        "3. Makyajsız ol ve saçının bir kısmı görünsün.\n"
                        "4. Renkli ışıklardan (sarı ampul, LED) uzak dur.")
        st.markdown(GIZLILIK, unsafe_allow_html=True)

    with sag:
        s = ss.renk
        if s:
            st.markdown(f'<div class="hero"><div class="ust">RENK MEVSİMİN</div><h2>{s["mevsim"]}</h2><p>{s["aciklama"]}</p></div>',
                        unsafe_allow_html=True)
            for uyari in s["kalite"]["uyarilar"]:
                st.warning(uyari)

            def ozellik(baslik, hex_kod, ad):
                renk = hex_kod or "#E6DDD2"
                return (f'<div class="renk" style="width:110px"><div class="nokta" style="background:{renk};width:58px;height:58px">'
                        f'</div><div class="ust" style="font-size:11px">{baslik}</div>{ad}</div>')

            sac, goz = s["sac"], s["goz"]
            st.markdown(f"""<div class="kart"><div class="ust">ÖZELLİKLERİN</div><div class="renkler" style="justify-content:space-around">
            {ozellik("TEN", s["cilt"]["renk_hex"], s["cilt"]["ten_tonu"])}
            {ozellik("SAÇ", sac.get("renk_hex") if sac.get("bulundu") else None, sac.get("renk_adi", "Görünmüyor") if sac.get("bulundu") else "Görünmüyor")}
            {ozellik("GÖZ", goz.get("renk_hex") if goz.get("bulundu") else None, goz.get("renk_adi", "Görünmüyor") if goz.get("bulundu") else "Görünmüyor")}
            </div><span class="etiket">Alt ton: {s["cilt"]["alt_ton"]}</span><span class="etiket">Kontrast: {s["kontrast"]}</span>
            <span class="etiket">ITA: {s["cilt"]["ita"]}°</span></div>""", unsafe_allow_html=True)
            resim(ss.renk_gorseli, "Yeşil: cilt bölgeleri · Mavi: saç · Sarı: iris · Alt şerit: ten / saç / göz")

    if ss.renk and ss.yuz_kesiti is not None:
        st.markdown("## Sanal drapaj")
        mevsim = VERI["mevsimler"][ss.renk["mevsim"]]
        if ss.premium:
            st.markdown('<div class="yumusak">Yüzün paletindeki renklerin önünde: ilk iki satır ışıltı verir, son satır soldurur.</div>',
                        unsafe_allow_html=True)
            ogeler = [(r, True) for r in mevsim["palet"][:6]] + [(r, False) for r in mevsim["kacin"][:3]]
            for i in range(0, len(ogeler), 3):
                sutunlar = st.columns(3)
                for sutun, (r, iyi) in zip(sutunlar, ogeler[i:i + 3]):
                    with sutun:
                        resim(drapaj(ss.yuz_kesiti, r["hex"]), f"{'✓ Işıltı verir' if iyi else '✕ Soldurur'} · {r['ad']}")
        else:
            kilit_karti("Sanal drapaj", "Yüzünü paletindeki renklerle yan yana gör.", "drapaj_kilit")

    adimlari_goster(ss.renk_adimlari, "Görüntü işleme adımları (renk)")
    stil_raporu_goster("renk")

# ===================================================================
# REHBER
# ===================================================================
elif sayfa == "❖ Rehber":
    st.markdown('<div class="ust">REHBER</div><h1 style="margin-top:0">Stilini tanı</h1>', unsafe_allow_html=True)
    veri = rehber()
    s_vucut, s_renk, s_kombin = st.tabs(["◎ Vücut tipleri", "◐ Renk mevsimleri", "✦ Kombin ipuçları"])
    with s_vucut:
        for v in veri["vucut_tipleri"]:
            with st.expander(f"{v['simge']}  {v['ad']}  —  {v['tanim']}"):
                vucut_rehber_karti(v)
    with s_renk:
        for m in veri["mevsimler"]:
            with st.expander(f"{m['simge']}  {m['ad']}  —  {m['tanim'][:60]}…"):
                palet_karti(m)
    with s_kombin:
        ipuclari = [
            ("⅓", "1/3 – 2/3 kuralı", ["Üst ve alt parçayı eşit bölme; biri kısa biri uzun olsun.",
                                       "Yüksek bel pantolon veya etekle üstü içeri sok.",
                                       "Kısa ceket + uzun elbise ya da uzun hırka + dar alt dene."]),
            ("▮", "Tek renk (monokrom)", ["Aynı rengin farklı tonlarını tepeden tırnağa kullan.",
                                          "Farklı dokular (triko, saten, deri) kombini zenginleştirir.",
                                          "Paletindeki nötr renklerle başlamak en kolayıdır."]),
            ("◧", "Renk bloklama", ["Paletinden iki ya da üç uyumlu rengi büyük parçalarla birleştir.",
                                    "Dikkat çekmek istediğin bölgeye canlı rengi koy.", "Aksesuarları sade tut."]),
            ("◌", "Bel vurgusu", ["İnce bir kemerle elbise veya ceketi belden topla.",
                                  "Kruvaze ve peplum kesimler beli doğal olarak işaretler.",
                                  "Elma tipinde bel yerine göğüs altını (empire) vurgula."]),
            ("✶", "Desen karıştırma", ["Bir büyük, bir küçük desen seç.", "İki deseni ortak bir renkle bağla.",
                                       "Desenli parçayı göstermek istediğin bölgede kullan."]),
            ("◆", "Aksesuar ve takı", ["Sıcak mevsimlerde altın, soğuk mevsimlerde gümüş takı seç.",
                                       "Paletindeki bir rengi şal, çanta ya da ayakkabıda tekrar et.",
                                       "Kolye boyunla dikkati yüze ve göğüs hattına çeker."]),
        ]
        for simge, baslik, maddeler in ipuclari:
            with st.expander(f"{simge}  {baslik}"):
                st.markdown("\n".join(f"{i}. {m}" for i, m in enumerate(maddeler, 1)))

# ===================================================================
# PREMIUM (demo)
# ===================================================================
elif sayfa == "✦ Premium":
    st.markdown("""<div class="premium"><div class="ust">STİL ANALİZ</div><h2 style="font-size:40px;margin:4px 0">✦ Premium</h2>
    <p style="color:#E8D9CF">Kişisel stilistin, her zaman yanında.</p>
    <p>✦ <b>Sınırsız kişisel kombin</b> — vücut tipine ve renklerine göre bütün kombinler<br>
    ✦ <b>Sanal renk drapajı</b> — yüzünü paletindeki renklerle yan yana gör<br>
    ✦ <b>Detaylı stil raporu</b> — yakışanlar, kaçınılacaklar ve takı önerileri<br>
    ✦ <b>Yeni özelliklere öncelik</b></p></div>""", unsafe_allow_html=True)
    st.write("")
    if ss.premium:
        st.success("✦ Premium üyesin. Tüm özellikler açık.")
        if st.button("Demo: Premium'u kapat"):
            ss.premium = False
            st.rerun()
    else:
        plan = st.radio("Plan seç", ["Yıllık · ₺399 / yıl (ayda ₺33'e gelir, en avantajlı)", "Aylık · ₺59 / ay"])
        onay = st.checkbox("Bunun bir okul projesi demosu olduğunu ve gerçek ödeme alınmayacağını biliyorum.")
        if st.button("Premium'a geç", type="primary", disabled=not onay):
            ss.premium = True
            st.balloons()
            st.rerun()
        st.caption("Bu bir okul projesidir. Ödeme simüle edilir, gerçek ücret alınmaz.")
