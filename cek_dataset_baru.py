"""
Pemeriksa data/dataset_baru.csv — jalankan setiap kali menambah pesan baru.

    python cek_dataset_baru.py

Yang dicek:
  - kolom wajib terisi (teks, label, modus, sumber, bukti)
  - label hanya 0/1/2 dan cocok dengan modus
  - duplikat (persis / hampir sama) di dalam data baru DAN terhadap dataset lama
  - file screenshot di folder bukti/ sudah ada
  - kemungkinan data pribadi yang belum disamarkan (nomor HP, nama)
  - progres terhadap target per modus
Hanya memakai library standar Python (tanpa pandas), jadi bisa jalan di laptop maupun Colab.
"""
import csv
import os
import re
import sys
from collections import Counter
from difflib import SequenceMatcher

BASE = os.path.dirname(os.path.abspath(__file__))
FILE_BARU = os.path.join(BASE, "data", "dataset_baru.csv")
FILE_LAMA = os.path.join(BASE, "data", "dataset_sms_spam_v1.csv")
NAMA_LABEL = {0: "Normal", 1: "Penipuan", 2: "Promo"}

# modus -> (label, target)
TARGET = {
    "APK": (1, 15),
    "Phishing/hoaks bank & instansi": (1, 10),
    "Hadiah/undian palsu": (1, 8),
    "Mengaku keluarga/kenalan": (1, 8),
    "Lowongan kerja palsu": (1, 8),
    "Pinjol/investasi/judi/pesugihan": (1, 6),
    "Minta kode OTP": (1, 5),
    "Pesan resmi (link aman)": (0, 0),
    "Chat berisi link aman": (0, 0),
    "Chat soal uang yang sah": (0, 0),
    "Chat keluarga/teman asli": (0, 0),
    "Promo operator": (2, 0),
    "Promo e-commerce": (2, 0),
    "Promo bank/e-wallet": (2, 0),
    "Promo merchant (iklan SMS operator)": (2, 0),
}
TARGET_LABEL = {0: 25, 1: 60, 2: 15}
KOLOM_WAJIB = ["teks", "label", "modus", "sumber", "bukti"]


def normal(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(t).lower())).strip()


def baca(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    rows = baca(FILE_BARU)
    masalah, peringatan = [], []

    for i, r in enumerate(rows, start=1):
        no = r.get("no") or i
        for k in KOLOM_WAJIB:
            if not (r.get(k) or "").strip():
                masalah.append(f"#{no}: kolom '{k}' kosong")
        try:
            lab = int(r["label"])
            if lab not in NAMA_LABEL:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            masalah.append(f"#{no}: label '{r.get('label')}' bukan 0/1/2")
            continue
        modus = (r.get("modus") or "").strip()
        if modus not in TARGET:
            peringatan.append(f"#{no}: modus '{modus}' tidak ada di daftar baku (cek ejaan)")
        elif TARGET[modus][0] != lab:
            masalah.append(f"#{no}: modus '{modus}' seharusnya label {TARGET[modus][0]}, tertulis {lab}")
        bukti = (r.get("bukti") or "").strip()
        if bukti and not os.path.exists(os.path.join(BASE, bukti)):
            peringatan.append(f"#{no}: screenshot '{bukti}' belum ada")
        if not (r.get("tanggal") or "").strip():
            peringatan.append(f"#{no}: tanggal kosong")
        teks = r.get("teks") or ""
        # nomor HP asli yang belum disamarkan (disamarkan = berakhir 0000 / berisi x)
        for hp in re.findall(r"(?:\+?62|0)8\d{7,11}", teks.replace("-", "").replace(" ", "")):
            if not hp.endswith("0000"):
                peringatan.append(f"#{no}: nomor {hp} — pastikan ini nomor penipu dari sumber publik, "
                                  "bukan nomor pribadi korban/teman (jika pribadi, ganti 4 digit akhir jadi 0000)")
        if len(teks.split()) < 3:
            masalah.append(f"#{no}: teks < 3 kata (akan dibuang saat cleaning)")

    # duplikat di dalam data baru
    norm = [normal(r.get("teks", "")) for r in rows]
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            rasio = SequenceMatcher(None, norm[a], norm[b]).ratio()
            if rasio > 0.9:
                peringatan.append(f"#{rows[a].get('no')} dan #{rows[b].get('no')} mirip {rasio:.0%} "
                                  "(boleh jika memang 2 pesan berbeda, mis. beda bank)")

    # duplikat terhadap dataset lama
    if os.path.exists(FILE_LAMA):
        lama = {normal(r.get("Teks") or r.get("teks") or "") for r in baca(FILE_LAMA)}
        for r, n in zip(rows, norm):
            if n in lama:
                masalah.append(f"#{r.get('no')}: sudah ada di dataset lama (duplikat)")

    # ringkasan
    lab_count = Counter(int(r["label"]) for r in rows if (r.get("label") or "").strip() in "012")
    mod_count = Counter((r.get("modus") or "").strip() for r in rows)
    print(f"Total pesan baru: {len(rows)} / target ±100\n")
    print("Per label:")
    for lab, tgt in TARGET_LABEL.items():
        n = lab_count.get(lab, 0)
        print(f"  {lab} {NAMA_LABEL[lab]:<9} {n:>3} / {tgt:<3} kurang {max(tgt - n, 0)}")
    print("\nPer modus penipuan:")
    for m, (lab, tgt) in TARGET.items():
        if lab == 1:
            n = mod_count.get(m, 0)
            print(f"  {m:<34} {n:>3} / {tgt:<3} kurang {max(tgt - n, 0)}")
    print("\nPer modus normal & promo:")
    for m, (lab, _) in TARGET.items():
        if lab != 1:
            print(f"  [{lab}] {m:<34} {mod_count.get(m, 0):>3}")

    print(f"\nMASALAH (harus diperbaiki): {len(masalah)}")
    for m in masalah:
        print("  ✗", m)
    print(f"\nPERINGATAN (cek manual): {len(peringatan)}")
    for p in peringatan:
        print("  !", p)
    return 1 if masalah else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
