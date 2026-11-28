"""
Preprocessing teks SMS/WhatsApp berbahasa Indonesia.

Dipakai bersama oleh notebook training dan dashboard Streamlit, supaya pesan yang
dicek pengguna diproses persis sama dengan data saat training.

Urutan langkah di preprocess(text):
    1. Case folding                  "GRATISSS!!"        -> "gratisss!!"
    2. URL   -> <URL>                "klik bit.ly/abc"   -> "klik <URL>"
    3. No HP -> <PHONE>              "hub 0812-3456-789" -> "hub <PHONE>"
    4. Hapus angka & simbol          "gratisss!!"        -> "gratisss"
    5. Huruf berulang dirapikan      "gratisss"          -> "gratis"
    6. Normalisasi slang             "sy", "tf"          -> "saya", "transfer"
    7. Hapus stopword                "yang", "dan", ...
    8. Stemming (Sastrawi)           "mendapatkan"       -> "dapat"
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

KAMUS_PATH = Path(__file__).resolve().parent / "data" / "kamus_slang.csv"

# Token khusus. Sementara memakai kata polos supaya tidak terhapus saat
# pembersihan simbol, lalu di akhir diubah ke bentuk <URL> / <PHONE>.
_PLACEHOLDER = {"xurlx": "<URL>", "xphonex": "<PHONE>"}
SPECIAL_TOKENS = list(_PLACEHOLDER.values())

# Pola regex untuk tokenizer TF-IDF & LIME agar <URL>/<PHONE> dianggap satu kata.
TOKEN_PATTERN = r"<\w+>|\b\w\w+\b"

RE_URL = re.compile(
    r"(?:https?://\S+"
    r"|www\.\S+"
    r"|\b[\w-]+(?:\.[\w-]+)*\.(?:com|id|co|me|ly|net|org|info|xyz|site|link|click|top|in|cc|io)\b(?:/\S*)?)"
)
RE_PHONE = re.compile(r"(?:\+62|\b62|\b0)\s?8[\d\-\s]{7,13}\d")
RE_NON_HURUF = re.compile(r"[^a-z\s]")
RE_ULANG = re.compile(r"([a-z])\1{2,}")          # 3+ huruf sama berurutan
RE_SPASI = re.compile(r"\s+")

# Koreksi kamus untuk konteks SMS/WA. Kamus slang umum (dari Twitter) memberi arti
# yang salah untuk kata-kata ini, misalnya "apk" -> "apakah", padahal di modus
# penipuan "apk" berarti file aplikasi Android.
SLANG_OVERRIDE = {
    "apk": "apk",
    "ma": "mama", "mah": "mama", "mam": "mama", "mak": "mama",
    "plg": "pelanggan", "yth": "yth",
    "cs": "customer service",
    "tf": "transfer", "trf": "transfer", "trnsfer": "transfer",
    "rek": "rekening", "norek": "nomor rekening",
    "wa": "whatsapp", "hp": "hp",
    "url": "url",
}

# Kata yang ada di daftar stopword Sastrawi tapi justru penting untuk deteksi
# penipuan ("selamat anda", "tolong kirim", "mama minta tolong", ...).
STOPWORD_KEEP = {"anda", "kami", "saya", "tolong", "harus", "tidak", "belum", "segera"}


@lru_cache(maxsize=1)
def _load_resources():
    kamus = pd.read_csv(KAMUS_PATH)
    slang = dict(zip(kamus["slang"], kamus["formal"]))
    slang.update(SLANG_OVERRIDE)
    stopwords = set(StopWordRemoverFactory().get_stop_words()) - STOPWORD_KEEP
    stemmer = StemmerFactory().create_stemmer()
    # Sastrawi menyimpan kamus kata dasar sebagai list (pencarian O(n) di ~30 ribu kata).
    # Diubah ke set agar pencarian O(1): hasil stemming sama, tetapi ~100x lebih cepat.
    inner = getattr(stemmer, "delegatedStemmer", stemmer)
    if hasattr(inner, "dictionary") and isinstance(inner.dictionary.words, list):
        inner.dictionary.words = set(inner.dictionary.words)
    return slang, stopwords, stemmer


@lru_cache(maxsize=50_000)
def _stem(word: str) -> str:
    return _load_resources()[2].stem(word)


def preprocess(text: str) -> str:
    """Bersihkan satu pesan dan kembalikan string token yang dipisah spasi."""
    if not isinstance(text, str):
        return ""
    slang, stopwords, _ = _load_resources()

    t = text.lower()                                   # 1. case folding
    t = RE_URL.sub(" xurlx ", t)                       # 2. URL
    t = RE_PHONE.sub(" xphonex ", t)                   # 3. nomor HP
    t = RE_NON_HURUF.sub(" ", t)                       # 4. angka & simbol
    t = RE_ULANG.sub(r"\1", t)                         # 5. "gratisss" -> "gratis"

    tokens = []
    for w in RE_SPASI.split(t.strip()):
        if not w:
            continue
        if w in _PLACEHOLDER:
            tokens.append(_PLACEHOLDER[w])
            continue
        for w2 in slang.get(w, w).split():             # 6. slang (bisa jadi >1 kata)
            if w2 in stopwords or len(w2) < 2:         # 7. stopword
                continue
            tokens.append(_stem(w2))                   # 8. stemming
    return " ".join(tokens)


def preprocess_steps(text: str) -> dict[str, str]:
    """Hasil tiap tahap. Dipakai notebook/laporan untuk menunjukkan contoh."""
    slang, stopwords, _ = _load_resources()
    out = {"asli": text}
    t = text.lower();                    out["case_folding"] = t
    t = RE_URL.sub(" <URL> ", t)
    t = RE_PHONE.sub(" <PHONE> ", t);    out["token_url_phone"] = RE_SPASI.sub(" ", t).strip()
    t = t.replace("<url>", "xurlx").replace("<URL>", "xurlx").replace("<PHONE>", "xphonex")
    t = RE_ULANG.sub(r"\1", RE_NON_HURUF.sub(" ", t))
    words = t.split();                   out["bersih_simbol"] = " ".join(_PLACEHOLDER.get(w, w) for w in words)
    words = [x for w in words for x in (w.split() if w in _PLACEHOLDER else slang.get(w, w).split())]
    out["normalisasi_slang"] = " ".join(_PLACEHOLDER.get(w, w) for w in words)
    words = [w for w in words if w in _PLACEHOLDER or (w not in stopwords and len(w) >= 2)]
    out["hapus_stopword"] = " ".join(_PLACEHOLDER.get(w, w) for w in words)
    out["stemming"] = preprocess(text)
    return out


if __name__ == "__main__":
    contoh = [
        "SELAMATTT!! Nomor anda mndpt hadiah Rp 50jt dr Shopee. Klik bit.ly/hadiah-ku utk verifikasi",
        "ma, isi dl pulsa 20 rb di nmr ini 085337784732",
        "Paket anda tertahan, cek resi di file Undangan.apk berikut",
        "sy otw kampus, nanti tf ya",
    ]
    for c in contoh:
        print(c, "\n  ->", preprocess(c), "\n")
