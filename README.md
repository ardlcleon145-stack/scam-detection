# Dashboard Deteksi Pesan Penipuan SMS/WhatsApp Berbahasa Indonesia dengan Penjelasan Kata Pemicu

Mengklasifikasikan pesan SMS/WhatsApp menjadi **Normal**, **Penipuan**, atau **Promo**, lalu menyorot
**kata pemicu** tiap prediksi memakai LIME.

Dashboard online: https://scam-detection-9tdhbahdsh3vn4dwr9zdth.streamlit.app

## Struktur folder

```
scam-detection-main/
├── notebook/
│   ├── training.ipynb        ← versi 1 (arsip): EDA, preprocessing, training, evaluasi, LIME
│   └── training_v2.ipynb     ← versi 2 (dipakai): + data baru, cleaning, perbandingan 3 model
├── data/
│   ├── dataset_sms_spam_v1.csv   ← dataset lama (publik, ±2015–2017, 1.143 pesan)
│   ├── dataset_baru.csv          ← pesan terbaru yang dikumpulkan sendiri
│   ├── koreksi_label.csv         ← koreksi label hasil pemeriksaan manual (bagian 2.8 notebook v2)
│   └── kamus_slang.csv           ← kamus normalisasi slang (15.020 pasangan kata)
├── bukti/                    ← screenshot bukti tiap pesan di dataset_baru.csv (1.png, 2.png, ...)
├── model/                    ← hasil notebook: model.pkl, metrics.json, kata_pemicu.json, model_info.json
├── preprocessing.py          ← fungsi preprocess(), dipakai notebook & dashboard
├── app.py                    ← dashboard Streamlit (3 halaman)
└── requirements.txt
```

## Alur kerja

1. **Tambah data baru** ke `data/dataset_baru.csv`, satu baris per pesan:

   | kolom | isi |
   |---|---|
   | `no` | nomor urut (sama dengan nama file bukti) |
   | `teks` | isi pesan; data pribadi korban diganti `nama1`, `nama2`, ... |
   | `label` | 0 = Normal, 1 = Penipuan, 2 = Promo |
   | `modus` | jenis pesan, mis. *APK*, *Hadiah/undian palsu*, *Pesan resmi (link aman)* |
   | `sumber` | link artikel / asal pesan |
   | `tanggal` | tanggal sumber |
   | `bukti` | path screenshot, mis. `bukti/1.png` |
   | `catatan` | catatan perubahan (opsional) |

   Simpan screenshot-nya di folder `bukti/`.
2. **Jalankan `notebook/training_v2.ipynb`** di Google Colab (Runtime → Run all). Notebook ini:
   menggabungkan data lama + baru → cleaning → preprocessing → split 80/20 → training 3 model
   (Naive Bayes, Logistic Regression, SVM) → perbandingan (termasuk sebelum vs sesudah data baru) →
   LIME → menyimpan hasil ke folder `model/`.
3. **Cek `model/model_info.json`**: versi `sklearn_version` harus sama dengan baris `scikit-learn==` di
   `requirements.txt`.
4. **Upload ulang** folder `model/` (dan `data/`) ke GitHub. Streamlit Cloud otomatis memakai model terbaru.

## Menjalankan dashboard di komputer sendiri

Butuh Python 3.10–3.13.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`.

## Deploy ke Streamlit Community Cloud (gratis)

1. Upload seluruh isi folder ini ke repository GitHub (boleh publik), termasuk folder `model/`.
2. Buka https://share.streamlit.io, login dengan GitHub, klik **Create app**.
3. Pilih repository-nya, isi **Main file path** dengan `app.py`, lalu klik **Deploy**.

## Catatan

- Isi folder `model/` adalah hasil **notebook versi 2** (data lama + 22 pesan baru, setelah cleaning;
  scikit-learn 1.6.1): SVM terpilih, akurasi 94,4%, recall penipuan 90,1% pada 232 pesan uji.
- Dashboard memuat ulang model secara otomatis setiap file di `model/` berubah, jadi setelah upload model
  baru ke GitHub tidak perlu *Reboot app*.
- Halaman **Cek Pesan** menampilkan prediksi ketiga model (`model_svm.pkl`, `model_lr.pkl`, `model_nb.pkl`)
  untuk pesan yang sama.
- Jangan mengarang pesan untuk `dataset_baru.csv`; setiap pesan harus punya sumber dan bukti.
