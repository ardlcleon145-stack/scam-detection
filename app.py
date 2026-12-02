"""
Dashboard Deteksi Pesan Penipuan SMS/WhatsApp Berbahasa Indonesia
dengan Penjelasan Kata Pemicu

Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import html
import json
import re
from collections import Counter
from pathlib import Path

import altair as alt
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from lime.lime_text import LimeTextExplainer
from wordcloud import WordCloud

from preprocessing import preprocess

# ----------------------------------------------------------------------------
# Konfigurasi
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent
DATA_CSV = BASE / "data" / "dataset_sms_spam_v1.csv"
DATA_CLEAN = BASE / "data" / "dataset_clean.csv"
MODEL_DIR = BASE / "model"

JUDUL = "Dashboard Deteksi Pesan Penipuan SMS/WhatsApp"
SUBJUDUL = "Berbahasa Indonesia dengan Penjelasan Kata Pemicu"

LABEL_MAP = {0: "Normal", 1: "Penipuan", 2: "Promo"}
ORDER = list(LABEL_MAP.values())
PENIPUAN = 1
WARNA = {"Normal": "#4C9F70", "Penipuan": "#D1495B", "Promo": "#E0A030"}
IKON = {"Normal": "✅", "Penipuan": "🚨", "Promo": "📢"}

CONTOH = {
    "— pilih contoh pesan —": "",
    "Hadiah undian": "SELAMAT!! No anda terpilih sbg pemenang undian BRI 2026 hadiah 1 unit mobil. "
                     "Info hub 0812-3456-7890 atau klik bit.ly/undian-bri",
    "Mama minta pulsa": "ma, tolong isiin pulsa 100rb ke nmr ini dulu ya, nanti mama ganti. jgn telp dulu lagi rapat",
    "Verifikasi bank": "Nasabah Yth, akun mobile banking anda diblokir. Segera verifikasi data anda di "
                       "www.bca-verifikasi.xyz sebelum 24 jam",
    "Transfer rekening": "tolong uangnya di kirim ke rekening ini aja, BRI a/n HASAN. REK: 3292-0101-9525-532. "
                         "sms aja klau sudah di kirim",
    "Promo operator": "Nikmati kuota 30GB hanya Rp50rb/30hr. Aktifkan sekarang di *363# atau aplikasi MyTelkomsel. S&K berlaku",
    "Pesan normal": "Bro nanti malam jadi ngerjain tugas kelompok di kos aku ga? jam 7 ya",
}

SARAN = {
    "Penipuan": [
        "Jangan klik link dan jangan instal file (.apk) dari pesan ini.",
        "Jangan transfer uang, isi pulsa, atau memberikan kode OTP/PIN.",
        "Hubungi langsung orang/instansi terkait lewat nomor resmi untuk memastikan.",
        "Laporkan nomor pengirim ke aduannomor.id (Kominfo) atau ke bank terkait.",
    ],
    "Promo": [
        "Pesan ini terlihat seperti promosi. Pastikan pengirimnya resmi (mis. nama operator/toko, bukan nomor pribadi).",
        "Tetap waspada bila diminta transfer atau mengisi data pribadi.",
    ],
    "Normal": [
        "Pesan ini terlihat seperti percakapan biasa.",
        "Tetap waspada bila belakangan diminta uang, kode OTP, atau mengklik link.",
    ],
}

st.set_page_config(page_title="Deteksi Pesan Penipuan", page_icon="🛡️", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      .hasil-card {border-radius: 12px; padding: 18px 22px; color: white; margin-bottom: 8px;}
      .hasil-card h2 {margin: 0; color: white; font-size: 1.8rem;}
      .hasil-card p {margin: 4px 0 0; font-size: 1.05rem; opacity: .95;}
      .pesan-sorot {line-height: 2.1; font-size: 1.05rem; padding: 14px 16px; border-radius: 10px;
                    border: 1px solid rgba(128,128,128,.3); background: rgba(128,128,128,.06);}
      .pesan-sorot span.kata {padding: 2px 4px; border-radius: 5px;}
      .legenda span {padding: 2px 8px; border-radius: 5px; margin-right: 8px; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Loader (di-cache supaya hanya dimuat sekali)
#
# Setiap cache diberi kunci "versi file" (waktu terakhir file diubah). Jika model.pkl,
# file JSON, atau dataset diganti (mis. setelah upload model baru ke GitHub), versinya
# berubah sehingga file otomatis dimuat ulang tanpa perlu Reboot app.
# ----------------------------------------------------------------------------
def versi_file(path: Path) -> int:
    return path.stat().st_mtime_ns if path.exists() else 0


@st.cache_resource(show_spinner="Memuat model…", max_entries=1)
def _load_model(versi: int):
    return joblib.load(MODEL_DIR / "model.pkl")


def load_model():
    return _load_model(versi_file(MODEL_DIR / "model.pkl"))


@st.cache_resource
def load_explainer():
    return LimeTextExplainer(class_names=ORDER, split_expression=r"\s+", bow=True, random_state=42)


@st.cache_data(max_entries=10)
def _load_json(nama: str, versi: int):
    path = MODEL_DIR / nama
    return json.loads(path.read_text()) if path.exists() else None


def load_json(nama: str):
    return _load_json(nama, versi_file(MODEL_DIR / nama))


def path_data() -> Path:
    # Pakai data hasil cleaning notebook v2 (data lama + baru) bila ada; jika tidak, dataset lama.
    return DATA_CLEAN if DATA_CLEAN.exists() else DATA_CSV


@st.cache_data(show_spinner="Memproses dataset…", max_entries=2)
def _load_data(path: Path, versi: int) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns={"Teks": "teks"})
    df = df[df["teks"].astype(str).str.strip() != ""].drop_duplicates("teks").reset_index(drop=True)
    df["kategori"] = df["label"].map(LABEL_MAP)
    df["teks_bersih"] = df["teks"].apply(preprocess)
    df["jml_kata"] = df["teks"].str.split().str.len()
    return df


def load_data() -> pd.DataFrame:
    p = path_data()
    return _load_data(p, versi_file(p))


@st.cache_data(show_spinner=False)
def _prediksi_dan_jelaskan(teks: str, versi_model: int, num_samples: int = 1000):
    model = load_model()
    proba = model.predict_proba([teks])[0]
    exp = load_explainer().explain_instance(
        teks, model.predict_proba, labels=[PENIPUAN], num_features=12, num_samples=num_samples
    )
    return proba, exp.as_list(label=PENIPUAN)


def prediksi_dan_jelaskan(teks: str):
    # versi model ikut jadi kunci cache, supaya hasil lama tidak dipakai setelah model diganti
    return _prediksi_dan_jelaskan(teks, versi_file(MODEL_DIR / "model.pkl"))


# Ketiga model hasil notebook v2, untuk perbandingan di halaman Cek Pesan
FILE_MODEL = {"SVM": "model_svm.pkl", "Logistic Regression": "model_lr.pkl", "Naive Bayes": "model_nb.pkl"}


@st.cache_resource(show_spinner="Memuat 3 model…", max_entries=3)
def _load_model_file(nama_file: str, versi: int):
    return joblib.load(MODEL_DIR / nama_file)


def load_semua_model() -> dict:
    return {nama: _load_model_file(f, versi_file(MODEL_DIR / f))
            for nama, f in FILE_MODEL.items() if (MODEL_DIR / f).exists()}


@st.cache_data(show_spinner=False)
def _banding_3_model(teks: str, versi: tuple) -> pd.DataFrame:
    baris = []
    for nama, m in load_semua_model().items():
        p = m.predict_proba([teks])[0]
        baris.append({"Model": nama, "Prediksi": ORDER[int(np.argmax(p))], "Keyakinan": float(p.max()),
                      **{f"P({k})": float(v) for k, v in zip(ORDER, p)}})
    return pd.DataFrame(baris)


def banding_3_model(teks: str) -> pd.DataFrame:
    return _banding_3_model(teks, tuple(versi_file(MODEL_DIR / f) for f in FILE_MODEL.values()))


def baca_sebelum_sesudah(js) -> pd.DataFrame | None:
    """metrics.json menyimpan tabel 'sebelum vs sesudah data baru' sebagai JSON dengan kolom bertingkat."""
    if not js:
        return None
    import ast
    d = json.loads(js) if isinstance(js, str) else js
    kolom = {ast.literal_eval(k): v for k, v in d.items()}
    model = kolom.pop(("Model", ""))
    df = pd.DataFrame({k: pd.Series(v) for k, v in kolom.items()})
    df.index = [model[i] for i in df.index]
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def sorot_html(teks: str, kata_pemicu: list[tuple[str, float]]) -> str:
    bobot = dict(kata_pemicu)
    maks = max((abs(w) for w in bobot.values()), default=1) or 1
    potongan = []
    for tok in re.split(r"(\s+)", teks):
        w = bobot.get(tok)
        if w is None or abs(w) < 0.01 * maks:
            potongan.append(html.escape(tok))
            continue
        a = 0.18 + 0.72 * abs(w) / maks
        warna = f"rgba(209,73,91,{a:.2f})" if w > 0 else f"rgba(76,159,112,{a:.2f})"
        potongan.append(
            f'<span class="kata" style="background:{warna}" title="bobot {w:+.3f}">{html.escape(tok)}</span>'
        )
    return f'<div class="pesan-sorot">{"".join(potongan)}</div>'


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ Deteksi Penipuan")
    halaman = st.radio(
        "Menu",
        ["🔍 Cek Pesan", "📊 Analisis Data", "📈 Performa Model"],
        label_visibility="collapsed",
    )
    st.divider()
    info = load_json("model_info.json")
    if info:
        st.caption(f"Model aktif: **{info['model']}**  \nscikit-learn {info['sklearn_version']}")
    st.caption(
        "Dashboard ini adalah alat bantu, bukan jaminan. "
        "Selalu verifikasi lewat saluran resmi sebelum mengirim uang atau data pribadi."
    )

if not (MODEL_DIR / "model.pkl").exists():
    st.error(
        "File `model/model.pkl` belum ada. Jalankan dulu notebook `notebook/training.ipynb` "
        "sampai langkah 7, lalu letakkan folder `model/` di sebelah `app.py`."
    )
    st.stop()


# ----------------------------------------------------------------------------
# Halaman 1: Cek Pesan
# ----------------------------------------------------------------------------
def halaman_cek_pesan():
    st.title("🔍 Cek Pesan")
    st.caption(f"{JUDUL} {SUBJUDUL}")
    st.write(
        "Tempel pesan SMS/WhatsApp yang mencurigakan. Sistem akan menebak apakah pesan itu "
        "**Normal**, **Penipuan**, atau **Promo**, dan menunjukkan **kata-kata pemicunya**."
    )

    def isi_contoh():
        st.session_state["pesan"] = CONTOH[st.session_state["pilih_contoh"]]

    st.selectbox("Atau coba contoh:", list(CONTOH), key="pilih_contoh", on_change=isi_contoh)
    teks = st.text_area(
        "Isi pesan", key="pesan", height=130,
        placeholder="Contoh: Selamat! Nomor anda memenangkan hadiah Rp 50jt, klik bit.ly/xxx",
    )
    cek = st.button("Cek Pesan", type="primary", use_container_width=True)

    if not cek:
        return
    teks = (teks or "").strip()
    if len(teks) < 5:
        st.warning("Pesan terlalu pendek. Tempel isi pesan yang ingin dicek.")
        return
    if not preprocess(teks):
        st.warning("Tidak ada kata yang bisa dianalisis (pesan hanya berisi angka/simbol/kata umum).")
        return

    with st.spinner("Menganalisis pesan dan mencari kata pemicu…"):
        proba, kata_pemicu = prediksi_dan_jelaskan(teks)

    label = ORDER[int(np.argmax(proba))]
    yakin = float(proba.max())

    st.divider()
    kiri, kanan = st.columns([1.1, 1])
    with kiri:
        st.markdown(
            f'<div class="hasil-card" style="background:{WARNA[label]}">'
            f"<h2>{IKON[label]} {label.upper()}</h2>"
            f"<p>Tingkat keyakinan: <b>{yakin:.0%}</b></p></div>",
            unsafe_allow_html=True,
        )
        if yakin < 0.6:
            st.info("Keyakinan model rendah: pesan ini mirip beberapa kelas sekaligus. Tetap berhati-hati.")
        st.markdown("**Saran:**")
        for s in SARAN[label]:
            st.markdown(f"- {s}")

    with kanan:
        st.markdown("**Peluang tiap kelas**")
        dfp = pd.DataFrame({"kelas": ORDER, "peluang": proba})
        chart = (
            alt.Chart(dfp)
            .mark_bar(cornerRadiusEnd=4, height=26)
            .encode(
                x=alt.X("peluang:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)),
                y=alt.Y("kelas:N", sort=ORDER, title=None),
                color=alt.Color("kelas:N", scale=alt.Scale(domain=ORDER, range=[WARNA[k] for k in ORDER]),
                                legend=None),
                tooltip=["kelas", alt.Tooltip("peluang:Q", format=".1%")],
            )
            .properties(height=140)
        )
        teks_bar = chart.mark_text(align="left", dx=4).encode(text=alt.Text("peluang:Q", format=".0%"),
                                                                color=alt.value("gray"))
        st.altair_chart(chart + teks_bar, use_container_width=True)

    banding = banding_3_model(teks)
    if len(banding) > 1:
        st.subheader("Perbandingan 3 model")
        aktif = info["model"] if info else ""
        tampil = banding.assign(Model=banding["Model"].map(lambda n: f"{n} ★" if n == aktif else n))
        st.dataframe(
            tampil.set_index("Model").style.format(
                {"Keyakinan": "{:.0%}", **{f"P({k})": "{:.0%}" for k in ORDER}}
            ).map(lambda v: f"color:{WARNA[v]};font-weight:bold" if v in WARNA else "", subset=["Prediksi"]),
            use_container_width=True,
        )
        if banding["Prediksi"].nunique() == 1:
            st.caption(f"Ketiga model sepakat: **{banding['Prediksi'].iloc[0]}**. "
                       f"★ = model yang dipakai untuk hasil di atas dan kata pemicu.")
        else:
            st.caption("Ketiga model **tidak sepakat**: pesan ini termasuk kasus sulit, tetap berhati-hati. "
                       "★ = model yang dipakai untuk hasil di atas dan kata pemicu.")

    st.subheader("Kata pemicu")
    st.markdown(
        '<div class="legenda">'
        '<span style="background:rgba(209,73,91,.8);color:white">mendorong ke Penipuan</span>'
        '<span style="background:rgba(76,159,112,.8);color:white">menjauhkan dari Penipuan</span>'
        "</div><br>",
        unsafe_allow_html=True,
    )
    st.markdown(sorot_html(teks, kata_pemicu), unsafe_allow_html=True)
    st.caption("Makin pekat warnanya, makin besar pengaruh kata tersebut. Arahkan kursor ke kata untuk melihat bobotnya.")

    dfk = pd.DataFrame(kata_pemicu, columns=["kata", "bobot"])
    dfk["arah"] = np.where(dfk["bobot"] > 0, "→ Penipuan", "→ bukan Penipuan")
    chart_k = (
        alt.Chart(dfk)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("bobot:Q", title="Bobot LIME terhadap kelas Penipuan"),
            y=alt.Y("kata:N", sort="-x", title=None,
                    axis=alt.Axis(labelOverlap=False, labelLimit=220, labelFontSize=13)),
            color=alt.Color("arah:N", scale=alt.Scale(domain=["→ Penipuan", "→ bukan Penipuan"],
                                                       range=[WARNA["Penipuan"], WARNA["Normal"]]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["kata", alt.Tooltip("bobot:Q", format="+.3f")],
        )
        .properties(height=max(180, 32 * len(dfk)))
    )
    st.altair_chart(chart_k, use_container_width=True)

    with st.expander("Bagaimana sistem ini bekerja?"):
        st.markdown(
            f"""
1. **Preprocessing**: pesan dibersihkan (huruf kecil, link → `<URL>`, nomor HP → `<PHONE>`,
   slang → kata baku, hapus kata umum, stemming). Hasil untuk pesan ini:
   `{preprocess(teks)}`
2. **Klasifikasi**: model *{info['model'] if info else ''}* dengan fitur TF-IDF menghitung peluang tiap kelas.
3. **Penjelasan (LIME)**: sistem menghapus kata secara acak ratusan kali dan melihat kata mana yang paling
   mengubah peluang "Penipuan". Kata itulah yang disorot.
"""
        )


# ----------------------------------------------------------------------------
# Halaman 2: Analisis Data
# ----------------------------------------------------------------------------
RE_URL = r"(?:https?://\S+|www\.\S+|\b[\w-]+\.(?:com|id|co|me|ly|net|org|info|xyz|site)\b\S*)"
RE_PHONE = r"(?:\+62|62|0)8[\d\-\s]{7,13}\d"


@st.cache_data
def frekuensi_ngram(teks_series: pd.Series, n: int, top: int = 15) -> pd.DataFrame:
    c = Counter()
    for t in teks_series:
        tok = t.split()
        c.update(" ".join(tok[i:i + n]) for i in range(len(tok) - n + 1))
    return pd.DataFrame(c.most_common(top), columns=["kata", "jumlah"])


@st.cache_data
def wordcloud_img(teks_series: pd.Series, warna: str):
    freq = Counter(w for t in teks_series for w in t.split())
    wc = WordCloud(width=600, height=360, background_color=None, mode="RGBA", max_words=80,
                   color_func=lambda *a, **k: warna, prefer_horizontal=0.9, random_state=42)
    return wc.generate_from_frequencies(freq).to_array()


def bar_h(df, x, y, warna, judul=None, fmt=None):
    enc_tip = [y, alt.Tooltip(f"{x}:Q", format=fmt) if fmt else x]
    return (
        alt.Chart(df, title=judul)
        .mark_bar(color=warna, cornerRadiusEnd=3)
        .encode(x=alt.X(f"{x}:Q", title=None),
                y=alt.Y(f"{y}:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
                tooltip=enc_tip)
        .properties(height=max(220, 26 * len(df)))
    )


def halaman_analisis_data():
    st.title("📊 Analisis Data")
    st.caption("Gambaran pola pesan di dataset yang dipakai untuk melatih model.")
    df = load_data()

    dist = df["kategori"].value_counts().reindex(ORDER)
    cols = st.columns(4)
    cols[0].metric("Total pesan", f"{len(df):,}")
    for c, k in zip(cols[1:], ORDER):
        c.metric(f"{IKON[k]} {k}  ({dist[k] / len(df):.0%})", f"{dist[k]:,}")

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Distribusi label")
        d = dist.reset_index()
        d.columns = ["kategori", "jumlah"]
        st.altair_chart(
            alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("kategori:N", sort=ORDER, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("jumlah:Q", title="Jumlah pesan"),
                color=alt.Color("kategori:N", scale=alt.Scale(domain=ORDER, range=[WARNA[k] for k in ORDER]),
                                legend=None),
                tooltip=["kategori", "jumlah"],
            ).properties(height=300),
            use_container_width=True,
        )
    with kanan:
        st.subheader("Ciri khas pesan")
        ciri = pd.DataFrame({
            "Ada link": df["teks"].str.contains(RE_URL, regex=True),
            "Ada nomor HP": df["teks"].str.contains(RE_PHONE, regex=True),
            "Ada nominal uang": df["teks"].str.contains(r"(?i)\b(?:rp\.?\s?\d|\d+\s?(?:jt|juta|rb|ribu)\b)", regex=True),
            "kategori": df["kategori"],
        })
        c = ciri.groupby("kategori").mean().reindex(ORDER).reset_index().melt("kategori", var_name="ciri",
                                                                             value_name="persen")
        st.altair_chart(
            alt.Chart(c).mark_bar().encode(
                x=alt.X("ciri:N", title=None, axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("kategori:N", sort=ORDER),
                y=alt.Y("persen:Q", axis=alt.Axis(format="%"), title="% pesan"),
                color=alt.Color("kategori:N", scale=alt.Scale(domain=ORDER, range=[WARNA[k] for k in ORDER]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["kategori", "ciri", alt.Tooltip("persen:Q", format=".1%")],
            ).properties(height=300),
            use_container_width=True,
        )
        st.caption("Nomor HP hampir hanya muncul di pesan penipuan, karena itu menjadi sinyal yang kuat bagi model.")

    st.subheader("Word cloud tiap kelas")
    st.caption("Dibuat dari teks hasil preprocessing. Makin besar kata, makin sering muncul.")
    for col, k in zip(st.columns(3), ORDER):
        with col:
            st.markdown(f"**{IKON[k]} {k}**")
            st.image(wordcloud_img(df.loc[df["kategori"] == k, "teks_bersih"], WARNA[k]),
                     use_container_width=True)

    st.subheader("Kata & frasa terbanyak di pesan Penipuan")
    penipuan = df.loc[df["kategori"] == "Penipuan", "teks_bersih"]
    a, b = st.columns(2)
    a.altair_chart(bar_h(frekuensi_ngram(penipuan, 1), "jumlah", "kata", WARNA["Penipuan"], "Kata (unigram)"),
                   use_container_width=True)
    b.altair_chart(bar_h(frekuensi_ngram(penipuan, 2), "jumlah", "kata", "#8E2C3B", "Frasa dua kata (bigram)"),
                   use_container_width=True)

    kp = load_json("kata_pemicu.json")
    if kp:
        st.subheader("Kata paling berpengaruh menurut model")
        st.caption(
            "Berbeda dari *paling sering*: ini kata yang paling **mendorong** model memutuskan \"Penipuan\" "
            "(agregasi LIME di data uji dan koefisien model)."
        )
        a, b = st.columns(2)
        lg = pd.DataFrame(kp["lime_global"]).head(15)
        a.altair_chart(bar_h(lg, "total_bobot", "kata", WARNA["Penipuan"], "Agregasi LIME", ".2f"),
                       use_container_width=True)
        kf = pd.DataFrame(kp["koefisien_penipuan"]).head(15)
        b.altair_chart(bar_h(kf, "bobot", "fitur", "#8E2C3B", "Koefisien model", ".2f"),
                       use_container_width=True)

    with st.expander("Lihat contoh data"):
        pilih = st.multiselect("Kelas", ORDER, default=ORDER)
        st.dataframe(df.loc[df["kategori"].isin(pilih), ["teks", "kategori", "teks_bersih"]],
                     use_container_width=True, hide_index=True)


# ----------------------------------------------------------------------------
# Halaman 3: Performa Model
# ----------------------------------------------------------------------------
def halaman_performa_model():
    st.title("📈 Performa Model")
    m = load_json("metrics.json")
    if not m:
        st.error("File `model/metrics.json` belum ada. Jalankan notebook sampai langkah 5.")
        return

    best = m["model_terpilih"]
    info_data = (f" Data latih & uji mencakup {m['n_data_baru']} pesan baru yang dikumpulkan sendiri."
                 if m.get("n_data_baru") else "")
    st.caption(f"Dievaluasi pada {m['n_test']} pesan uji yang tidak pernah dilihat model saat training "
               f"({m['n_train']} pesan latih).{info_data}")

    tabel = pd.DataFrame(m["tabel"]).set_index("Model")
    r = tabel.loc[best]
    c = st.columns(4)
    c[0].metric("Model terpilih", best)
    c[1].metric("Accuracy", f"{r['Accuracy']:.1%}")
    c[2].metric("F1 (macro)", f"{r['F1 (macro)']:.1%}")
    c[3].metric("Recall Penipuan", f"{r['Recall Penipuan']:.1%}",
                help="Dari semua pesan penipuan, berapa persen yang berhasil ditangkap.")

    st.subheader("Perbandingan model")
    st.dataframe(
        tabel.style.format("{:.3f}").highlight_max(axis=0, color="rgba(76,159,112,.35)"),
        use_container_width=True,
    )
    st.caption(
        "Model dipilih berdasarkan **Recall Penipuan** tertinggi (pesan penipuan yang lolos paling berbahaya), "
        "lalu F1-macro bila seri."
    )

    metrik = ["Accuracy", "F1 (macro)", "Precision Penipuan", "Recall Penipuan"]
    long = tabel[metrik].reset_index().melt("Model", var_name="metrik", value_name="nilai")
    lo = float(np.floor((long["nilai"].min() - 0.03) * 20) / 20)   # batas bawah sumbu, mis. 0.85
    long["dasar"] = lo
    batang = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("metrik:N", sort=metrik, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12)),
        xOffset=alt.XOffset("Model:N", sort=list(tabel.index)),
        y=alt.Y("nilai:Q", scale=alt.Scale(domain=[lo, 1]), title=None, axis=alt.Axis(format=".0%")),
        y2="dasar:Q",
        color=alt.Color("Model:N", scale=alt.Scale(domain=list(tabel.index),
                                                   range=["#3B6EA8", "#8FB3DE", "#C9C9C9"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Model", "metrik", alt.Tooltip("nilai:Q", format=".3f")],
    )
    label = batang.mark_text(dy=-7, fontSize=10, color="gray").encode(
        y="nilai:Q", text=alt.Text("nilai:Q", format=".2f"))
    st.altair_chart((batang + label).properties(height=320), use_container_width=True)
    st.caption(f"Sumbu tegak dimulai dari {lo:.0%} supaya selisih antar model terlihat jelas.")

    st.subheader("Confusion matrix")
    pilih = st.selectbox("Model", list(tabel.index), index=list(tabel.index).index(best))
    cm = np.array(m["confusion_matrix"][pilih])
    kiri, kanan = st.columns([1, 1])
    with kiri:
        dcm = pd.DataFrame(
            [(ORDER[i], ORDER[j], int(cm[i, j])) for i in range(3) for j in range(3)],
            columns=["Aktual", "Prediksi", "jumlah"],
        )
        base = alt.Chart(dcm).encode(
            x=alt.X("Prediksi:N", sort=ORDER, axis=alt.Axis(labelAngle=0, orient="top")),
            y=alt.Y("Aktual:N", sort=ORDER),
        )
        heat = base.mark_rect().encode(
            color=alt.Color("jumlah:Q", scale=alt.Scale(scheme="blues"), legend=None),
            tooltip=["Aktual", "Prediksi", "jumlah"],
        )
        angka = base.mark_text(fontSize=18, fontWeight="bold").encode(
            text="jumlah:Q",
            color=alt.condition(alt.datum.jumlah > cm.max() / 2, alt.value("white"), alt.value("black")),
        )
        st.altair_chart((heat + angka).properties(height=300), use_container_width=True)
    with kanan:
        st.markdown("**Cara membaca:** baris = kelas sebenarnya, kolom = tebakan model. "
                    "Angka di diagonal adalah tebakan yang **benar**.")
        salah = [(ORDER[i], ORDER[j], int(cm[i, j])) for i in range(3) for j in range(3) if i != j and cm[i, j]]
        salah.sort(key=lambda x: -x[2])
        st.markdown("**Kesalahan terbanyak:**")
        for a, p, n in salah[:4]:
            st.markdown(f"- {n} pesan **{a}** dikira **{p}**")
        lolos = int(cm[PENIPUAN].sum() - cm[PENIPUAN, PENIPUAN])
        st.warning(f"{lolos} dari {int(cm[PENIPUAN].sum())} pesan penipuan **lolos** (tidak terdeteksi) di data uji.")

    st.subheader(f"Detail per kelas: {pilih}")
    rep = m["classification_report"][pilih]
    st.dataframe(
        pd.DataFrame({k: rep[k] for k in ORDER}).T.rename(
            columns={"precision": "Precision", "recall": "Recall", "f1-score": "F1", "support": "Jumlah data uji"}
        ).style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}", "Jumlah data uji": "{:.0f}"}),
        use_container_width=True,
    )

    if m.get("cv"):
        st.subheader("Hasil 5-fold cross-validation (data latih)")
        cv = pd.DataFrame(m["cv"]).set_index("Model")
        st.dataframe(cv.style.format("{:.3f}", subset=[c for c in cv.columns if c != "Waktu tuning (dtk)"])
                     .format("{:.1f}", subset=[c for c in cv.columns if c == "Waktu tuning (dtk)"]),
                     use_container_width=True)
        st.caption("Nilai F1-macro tiap fold. Data latih dibagi 5; model dilatih di 4 bagian dan diuji di 1 bagian, "
                   "bergantian 5 kali. Std kecil berarti performa model stabil.")

    ss = baca_sebelum_sesudah(m.get("sebelum_sesudah"))
    if ss is not None:
        st.subheader("Pengaruh data baru")
        st.dataframe(ss.style.format("{:.3f}"), use_container_width=True)
        st.caption("Ketiga model dilatih ulang hanya dengan data lama, lalu diuji pada data uji yang sama. "
                   "Selisihnya menunjukkan manfaat menambah pesan modus terbaru.")
    if m.get("tabel_data_baru"):
        tb = pd.DataFrame(m["tabel_data_baru"]).set_index("Model")
        st.markdown("**Khusus data uji yang berasal dari dataset baru:**")
        st.dataframe(tb[["Accuracy", "F1 (macro)", "Recall Penipuan"]].style.format("{:.3f}"),
                     use_container_width=True)

    if m.get("cleaning_log"):
        with st.expander("Ringkasan cleaning data"):
            st.dataframe(pd.DataFrame(m["cleaning_log"]), use_container_width=True, hide_index=True)

    with st.expander("Arti metrik"):
        st.markdown(
            """
- **Accuracy**: persentase seluruh pesan yang ditebak benar.
- **Precision Penipuan**: dari pesan yang *dituduh* penipuan, berapa persen yang benar-benar penipuan.
  Rendah = banyak pesan biasa yang salah dicurigai.
- **Recall Penipuan**: dari semua pesan penipuan, berapa persen yang *tertangkap*.
  Rendah = banyak penipuan yang lolos. **Metrik paling penting di projek ini.**
- **F1**: rata-rata harmonis precision dan recall.
- **Macro**: rata-rata ketiga kelas dengan bobot sama, sehingga kelas kecil tetap diperhitungkan.
"""
        )
    if m.get("n_data_baru"):
        st.info(
            f"**Keterbatasan:** sebagian besar data berasal dari dataset publik sekitar 2015–2017. "
            f"Baru {m['n_data_baru']} pesan modus terbaru (APK, phishing, lowongan palsu, dll.) yang ditambahkan, "
            "sehingga modus baru mulai dikenali tetapi belum stabil. Data baru perlu terus ditambah."
        )
    else:
        st.info(
            "**Keterbatasan:** dataset berasal dari sekitar 2015–2017, sehingga modus baru seperti file APK "
            "kurir/undangan belum dikenali dengan baik. Model perlu dilatih ulang dengan contoh modus terbaru."
        )


# ----------------------------------------------------------------------------
if halaman.startswith("🔍"):
    halaman_cek_pesan()
elif halaman.startswith("📊"):
    halaman_analisis_data()
else:
    halaman_performa_model()
