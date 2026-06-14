"""
Pipeline: Preprocessing -> Feature Engineering -> Normalisasi -> Clustering K-Means
-> Identifikasi Karakteristik Cluster -> Simpan artefak untuk dashboard

Output:
- data/clustered_data.csv      (data + label cluster)
- artifacts/scaler.pkl          (StandardScaler terlatih)
- artifacts/kmeans.pkl           (model KMeans terlatih)
- artifacts/cluster_profiles.json (rata-rata fitur per cluster + nama & paket)
- artifacts/pca.pkl               (PCA 2D untuk visualisasi)
"""

import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Dataset_Stunting_Surabaya_2024.xlsx"
ARTIFACT_DIR = BASE_DIR / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

FEATURES = [
    "prevalensi_stunting_pct",
    "rasio_beban_posyandu",
    "pct_sanitasi_aman",
    "pct_pengelolaan_sampah_rt",
]

K = 3  # sesuai arahan dosen, divalidasi via silhouette score


def load_data() -> pd.DataFrame:
    df = pd.read_excel(DATA_PATH, sheet_name="Dataset_Stunting_Surabaya")
    # Kompatibel dengan dua versi nama kolom sanitasi (lama vs baru)
    df = df.rename(columns={"pct_sanitasi_layak": "pct_sanitasi_aman"}, errors="ignore")
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    return df


def feature_engineering(df: pd.DataFrame):
    X = df[FEATURES].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X, X_scaled, scaler


def run_clustering(X_scaled, k=K):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    return km, labels, sil


def build_cluster_profiles(df: pd.DataFrame, labels) -> dict:
    df = df.copy()
    df["cluster"] = labels
    profile_means = df.groupby("cluster")[FEATURES].mean()

    ranking = profile_means["prevalensi_stunting_pct"].sort_values(ascending=False)
    priority_order = list(ranking.index)

    # Tiga paket ini HARUS sama dengan nama yang sudah disepakati bersama dosen
    # pembimbing. Urutan list = urutan prioritas (rank 1 = paling mendesak),
    # ditentukan oleh ranking prevalensi_stunting_pct (sesuai fokus judul
    # "...Berbasis Clustering Karakteristik Wilayah" terhadap STUNTING).
    package_templates = [
        {
            "nama": "Intervensi Intensif - Pemulihan Motorik Dasar",
            "warna": "intensif",
            "deskripsi": (
                "Wilayah dengan prevalensi balita pendek (stunting) tertinggi. "
                "Defisit gizi kronis pada tahap ini umumnya sudah berdampak pada "
                "perkembangan motorik kasar/halus. Fokus intervensi: stimulasi "
                "motorik dasar terstruktur (tummy time, latihan duduk-merangkak-"
                "berjalan sesuai usia), pemberian makanan tambahan tinggi protein, "
                "pemantauan tumbuh kembang intensif (bulanan), serta rujukan ke "
                "puskesmas/fasilitas lanjutan untuk kasus stunting berat."
            ),
        },
        {
            "nama": "Intervensi Menengah - Stimulasi Sensorik & Bahasa",
            "warna": "menengah",
            "deskripsi": (
                "Wilayah dengan beban layanan posyandu per balita yang tinggi "
                "(rasio balita per posyandu aktif tinggi) dan akses sanitasi "
                "aman yang masih rendah, meski prevalensi stunting belum "
                "setinggi cluster prioritas pertama. Fokus intervensi: "
                "penguatan kapasitas kader posyandu (penambahan SDM/jadwal "
                "layanan agar tidak overload), modul stimulasi sensorik dan "
                "bahasa pada balita (permainan tekstur/suara, story-telling "
                "rutin), serta akselerasi program STBM untuk perbaikan akses "
                "sanitasi aman."
            ),
        },
        {
            "nama": "Intervensi Preventif - Penguatan Kognitif Dini",
            "warna": "preventif",
            "deskripsi": (
                "Wilayah dengan profil paling stabil: prevalensi stunting "
                "relatif rendah, beban posyandu terkendali, dan akses sanitasi "
                "aman relatif lebih baik dibanding cluster lain. Fokus "
                "intervensi: penguatan kognitif dini melalui kegiatan "
                "stimulasi dini terjadwal (bermain edukatif, membaca bersama), "
                "edukasi gizi rutin untuk ibu/pengasuh, serta menjaga peran "
                "posyandu sebagai sistem deteksi dini agar kondisi wilayah "
                "tidak memburuk."
            ),
        },
    ]

    profiles = {}
    for rank, cluster_id in enumerate(priority_order):
        profiles[str(cluster_id)] = {
            "cluster_id": int(cluster_id),
            "priority_rank": rank + 1,
            "n_wilayah": int((df["cluster"] == cluster_id).sum()),
            "mean_features": profile_means.loc[cluster_id].to_dict(),
            "nama_paket": package_templates[rank]["nama"],
            "warna_paket": package_templates[rank]["warna"],
            "deskripsi_paket": package_templates[rank]["deskripsi"],
        }
    return profiles


def main():
    df = load_data()
    X, X_scaled, scaler = feature_engineering(df)
    km, labels, sil = run_clustering(X_scaled)

    df_out = df.copy()
    df_out["cluster"] = labels

    profiles = build_cluster_profiles(df, labels)

    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(X_scaled)
    df_out["pca_x"] = pca_coords[:, 0]
    df_out["pca_y"] = pca_coords[:, 1]

    df_out.to_csv(BASE_DIR / "data" / "clustered_data.csv", index=False)

    with open(ARTIFACT_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(ARTIFACT_DIR / "kmeans.pkl", "wb") as f:
        pickle.dump(km, f)
    with open(ARTIFACT_DIR / "pca.pkl", "wb") as f:
        pickle.dump(pca, f)
    with open(ARTIFACT_DIR / "cluster_profiles.json", "w") as f:
        json.dump(
            {
                "silhouette_score": sil,
                "profiles": profiles,
                "features": FEATURES,
                "feature_notes": {
                    "pct_sanitasi_aman": (
                        "Persentase KK dengan akses sanitasi AMAN (jamban sehat "
                        "dengan pengelolaan limbah aman) - tier 'safely managed "
                        "sanitation' (SDG 6.2), Tabel 81 Profil Kesehatan Kota "
                        "Surabaya 2024. BUKAN persentase akses sanitasi layak "
                        "dasar (yang di Surabaya sudah mendekati 100%)."
                    )
                },
                "small_cluster_warning": {
                    str(cid): info["n_wilayah"]
                    for cid, info in profiles.items()
                    if info["n_wilayah"] < 10
                },
            },
            f,
            indent=2,
        )

    print(f"Selesai. Silhouette score k={K}: {sil:.4f}")
    print("Artefak tersimpan di:", ARTIFACT_DIR)
    print("Data ter-cluster tersimpan di: data/clustered_data.csv")


if __name__ == "__main__":
    main()
