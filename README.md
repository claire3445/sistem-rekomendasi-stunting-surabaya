# Sistem Rekomendasi Paket Intervensi Stunting Berbasis Clustering
## (Karakteristik Wilayah Puskesmas, Kota Surabaya)

Sistem ini membantu **Dinas Kesehatan Kota Surabaya** memprioritaskan 63
wilayah kerja puskesmas berdasarkan karakteristik stunting dan lingkungan,
lalu merekomendasikan satu dari tiga paket intervensi.

## Struktur Project
```
project/
├── .streamlit/
│   └── config.toml                            # tema warna dashboard (KMS-inspired)
├── data/
│   ├── Dataset_Stunting_Surabaya_2024.xlsx    # data mentah (input)
│   └── clustered_data.csv                     # output pipeline (dibuat otomatis)
├── artifacts/                                 # model & metadata (dibuat otomatis)
│   ├── scaler.pkl
│   ├── kmeans.pkl
│   ├── pca.pkl
│   └── cluster_profiles.json
├── pipeline.py    # Preprocessing -> Feature Eng -> Normalisasi -> Clustering
├── app.py         # Dashboard Streamlit (visualisasi + rekomendasi)
└── requirements.txt
```

## Cara Menjalankan

1. Install dependensi:
   ```
   pip install -r requirements.txt
   ```

2. Jalankan pipeline (membentuk model & data ter-cluster):
   ```
   python pipeline.py
   ```
   Ini akan menghasilkan `data/clustered_data.csv` dan folder `artifacts/`.

3. Jalankan dashboard:
   ```
   streamlit run app.py
   ```

## Isi Dashboard (app.py)

- **Tab 1 — Ringkasan**: kartu ringkas (jumlah puskesmas, k, silhouette score),
  3 kartu paket intervensi berwarna sesuai prioritas, peringatan otomatis jika
  ada cluster dengan anggota <10, visualisasi PCA 2D, perbandingan jumlah
  wilayah & rata-rata fitur antar paket, dan detail tiap paket.
- **Tab 2 — Eksplorasi Wilayah**: filter per kecamatan, tabel data lengkap
  dengan label paket, dan detail per puskesmas (termasuk catatan definisi
  fitur sanitasi).
- **Tab 3 — Rekomendasi Wilayah Baru**: form input 4 indikator (manual atau
  contoh dari puskesmas yang ada) → sistem menormalisasi dengan scaler yang
  sama → mencari centroid cluster terdekat → menampilkan rekomendasi paket
  intervensi + tabel jarak ke semua centroid.
- **Tab 4 — Metodologi & Evaluasi**: alur metodologi 7 langkah, silhouette
  score, catatan data & limitasi, dan tabel sumber data per fitur.

## Tiga Paket Intervensi (Disepakati dengan Dosen Pembimbing)

Urutan = urutan prioritas, ditentukan dari ranking rata-rata
`prevalensi_stunting_pct` per cluster (rank tertinggi = prioritas 1):

1. **Intervensi Intensif - Pemulihan Motorik Dasar** — stunting tertinggi,
   fokus stimulasi motorik dasar + PMT tinggi protein + pemantauan intensif.
2. **Intervensi Menengah - Stimulasi Sensorik & Bahasa** — beban posyandu
   tinggi & sanitasi aman rendah, fokus penguatan kader + stimulasi
   sensorik/bahasa + akselerasi STBM.
3. **Intervensi Preventif - Penguatan Kognitif Dini** — profil paling
   stabil, fokus stimulasi kognitif dini + edukasi gizi rutin.

> ⚠️ Nama paket di atas **harus sama** dengan yang tertulis di laporan/poster
> hasil konsultasi dengan dosen. Jika nama paket direvisi lagi, ubah pada
> `package_templates` di `pipeline.py` (bagian `build_cluster_profiles`),
> lalu jalankan ulang `python pipeline.py`.

## Catatan Penting untuk Sidang/Bimbingan

- **k=3 divalidasi** via silhouette score (≈0.247) — wajar untuk data sosial
  riil, bukan ekstrem terpisah.
- **`pct_sanitasi_aman`** = kolom *"Akses Sanitasi Layak AMAN"* dari Tabel 81
  (tier *"safely managed sanitation"*, SDG 6.2) — bukan akses sanitasi layak
  dasar (yang di Surabaya rata-rata sudah mendekati 100% sehingga tanpa
  variasi). Sudah dijelaskan otomatis di dashboard (Tab 2 & Tab 4).
- **Cluster dengan anggota sedikit** (jika ada, <10 puskesmas) akan otomatis
  muncul sebagai peringatan di Tab 1 — sebutkan sebagai limitasi saat
  presentasi, bukan kesalahan teknis.
- Logika rekomendasi wilayah baru: normalisasi input dengan scaler yang sama
  → `kmeans.predict()` → cluster terdekat → ambil `nama_paket` &
  `deskripsi_paket` dari `cluster_profiles.json`.
- Jika ingin mengganti k, ubah variabel `K` di `pipeline.py` lalu jalankan
  ulang pipeline (artifacts & clustered_data.csv akan ter-update). Namun
  perlu diingat: jumlah paket intervensi sudah ditetapkan 3, jadi k=3 adalah
  pilihan yang defensible secara konten, bukan hanya secara statistik.
