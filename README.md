# Dashboard Deteksi Pesan Penipuan SMS/WhatsApp Berbahasa Indonesia dengan Penjelasan Kata Pemicu

Mengklasifikasikan pesan SMS/WhatsApp menjadi **Normal**, **Penipuan**, atau **Promo**, lalu menyorot
**kata pemicu** tiap prediksi memakai LIME.

## Struktur folder

```
scam-detection/
├── notebook/training.ipynb   ← Bagian A: EDA, preprocessing, training, evaluasi, LIME, simpan model
├── data/
│   ├── dataset_sms_spam_v1.csv
│   └── kamus_slang.csv
├── model/                    ← hasil notebook (model.pkl, metrics.json, kata_pemicu.json, model_info.json)
├── preprocessing.py          ← fungsi preprocess(), dipakai notebook & dashboard
├── app.py                    ← Bagian B: dashboard Streamlit
└── requirements.txt
```

## Menjalankan dashboard di komputer sendiri

Butuh Python 3.10–3.13.

```bash
cd scam-detection
pip install -r requirements.txt
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`.

## Deploy ke Streamlit Community Cloud (gratis)

1. Upload seluruh folder `scam-detection/` ke repository GitHub (boleh publik).
   Pastikan folder `model/` hasil Colab ikut ter-upload.
2. Buka https://share.streamlit.io, login dengan GitHub, klik **Create app**.
3. Pilih repository-nya, isi **Main file path** dengan `app.py`, lalu klik **Deploy**.

## Catatan penting

- Versi `scikit-learn` di `requirements.txt` harus sama dengan `sklearn_version` di `model/model_info.json`.
- Setiap kali dataset diubah, jalankan ulang notebook supaya isi folder `model/` diperbarui.
