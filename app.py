import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "clustered_data.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"

st.set_page_config(
    page_title="Rekomendasi Intervensi Stunting - Surabaya",
    page_icon="📋",
    layout="wide",
)

# ----------------------------------------------------------------------
# THEME — terinspirasi Kartu Menuju Sehat (KMS) Posyandu:
# kertas krem + sistem 3 warna (hijau/kuning/merah pada grafik tumbuh
# kembang balita) yang dipetakan ke 3 tingkat prioritas paket intervensi.
# ----------------------------------------------------------------------
PAKET_COLORS = {
    "intensif": "#C1442D",   # merah bata — prioritas tertinggi
    "menengah": "#DDA63A",   # kuning mustard — prioritas menengah
    "preventif": "#4C8C6B",  # hijau sage — prioritas terendah
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"]  {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #FBF3E7;
    color: #2E2A24;
}

h1, h2, h3 {
    font-family: 'Fraunces', serif !important;
    color: #2F4F44 !important;
    letter-spacing: -0.01em;
}

[data-testid="stHeader"] {
    background-color: rgba(0,0,0,0);
}

/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, #2F6B5E 0%, #3E8B7A 100%);
    color: #FBF3E7;
    padding: 1.6rem 2rem;
    border-radius: 14px;
    margin-bottom: 1.2rem;
    box-shadow: 0 4px 16px rgba(47,79,68,0.18);
}
.hero-banner h1 {
    color: #FBF3E7 !important;
    margin: 0;
    font-size: 1.9rem;
}
.hero-banner p {
    margin: 0.35rem 0 0 0;
    opacity: 0.92;
    font-size: 0.95rem;
}

/* KMS-style metric cards */
.kms-card {
    background: #FFFFFF;
    border: 1px solid #EADFCB;
    border-left: 8px solid #2F6B5E;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    box-shadow: 0 2px 6px rgba(46,42,36,0.05);
}
.kms-card .kms-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #8A7E6B;
    font-weight: 600;
}
.kms-card .kms-value {
    font-family: 'Fraunces', serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: #2E2A24;
    line-height: 1.2;
}

/* Paket badge */
.paket-badge {
    display: inline-block;
    padding: 0.18rem 0.7rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #FFFFFF;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-family: 'Fraunces', serif;
    font-size: 1rem;
}

/* Cluster card */
.cluster-card {
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
    color: #2E2A24;
}

hr {
    border-color: #EADFCB;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    with open(ARTIFACT_DIR / "cluster_profiles.json") as f:
        meta = json.load(f)
    with open(ARTIFACT_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(ARTIFACT_DIR / "kmeans.pkl", "rb") as f:
        kmeans = pickle.load(f)
    with open(ARTIFACT_DIR / "pca.pkl", "rb") as f:
        pca = pickle.load(f)
    return df, meta, scaler, kmeans, pca


df, meta, scaler, kmeans, pca = load_data()
FEATURES = meta["features"]
PROFILES = meta["profiles"]  # keyed by cluster_id (str)
SIL = meta["silhouette_score"]
FEATURE_NOTES = meta.get("feature_notes", {})
SMALL_CLUSTERS = meta.get("small_cluster_warning", {})

cluster_info = {int(k): v for k, v in PROFILES.items()}

df["nama_paket"] = df["cluster"].map(lambda c: cluster_info[c]["nama_paket"])
df["priority_rank"] = df["cluster"].map(lambda c: cluster_info[c]["priority_rank"])
df["warna_paket"] = df["cluster"].map(
    lambda c: PAKET_COLORS.get(cluster_info[c].get("warna_paket"), "#2F6B5E")
)

# Urutan & palet warna konsisten berdasarkan prioritas (bukan urutan cluster_id)
PAKET_ORDER = [
    cluster_info[cid]["nama_paket"]
    for cid in sorted(cluster_info, key=lambda c: cluster_info[c]["priority_rank"])
]
PAKET_COLOR_MAP = {
    cluster_info[cid]["nama_paket"]: PAKET_COLORS.get(
        cluster_info[cid].get("warna_paket"), "#2F6B5E"
    )
    for cid in cluster_info
}

FEATURE_LABELS = {
    "prevalensi_stunting_pct": "Prevalensi Balita Pendek / Stunting (%)",
    "rasio_beban_posyandu": "Rasio Beban Posyandu (balita per posyandu aktif)",
    "pct_sanitasi_aman": "Akses Sanitasi AMAN - Jamban Sehat (%)",
    "pct_pengelolaan_sampah_rt": "Pengelolaan Sampah RT - STBM (%)",
}


def paket_badge(nama_paket: str) -> str:
    color = PAKET_COLOR_MAP.get(nama_paket, "#2F6B5E")
    return f'<span class="paket-badge" style="background:{color}">{nama_paket}</span>'


# ----------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>🩺 Sistem Rekomendasi Paket Intervensi Stunting</h1>
        <p>Clustering K-Means atas karakteristik 63 puskesmas di Kota Surabaya —
        mendukung Dinas Kesehatan Kota Surabaya dalam memetakan prioritas wilayah
        dan menentukan paket intervensi yang sesuai.</p>
        <p style="margin-top:0.5rem; font-size:0.82rem; opacity:0.8;">
        Sumber data: Profil Kesehatan Kota Surabaya Tahun 2024 (Dinas Kesehatan
        Kota Surabaya) — Tabel 12, 47, 48, 81, 82.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊  Ringkasan",
        "🧭  Eksplorasi Wilayah",
        "🧩  Rekomendasi Wilayah Baru",
        "🔬  Metodologi & Evaluasi",
    ]
)

# ----------------------------------------------------------------------
# TAB 1: Ringkasan & Dashboard
# ----------------------------------------------------------------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Jumlah Puskesmas", f"{len(df)}"),
        (c2, "Jumlah Cluster (k)", f"{kmeans.n_clusters}"),
        (c3, "Silhouette Score", f"{SIL:.3f}"),
        (c4, "Unit Analisis", "Puskesmas, Kota Surabaya"),
    ]
    for col, label, value in cards:
        col.markdown(
            f"""<div class="kms-card">
                    <div class="kms-label">{label}</div>
                    <div class="kms-value">{value}</div>
                </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("")  # spacer
    st.subheader("Peta Prioritas Paket Intervensi")

    # Kompatibel dengan cluster_profiles.json versi lama (pct_sanitasi_layak)
    # maupun versi baru (pct_sanitasi_aman)
    def _get_sanitasi(mean_features: dict) -> float:
        return mean_features.get("pct_sanitasi_aman", mean_features.get("pct_sanitasi_layak", 0.0))

    summary_rows = []
    for cid, info in sorted(cluster_info.items(), key=lambda x: x[1]["priority_rank"]):
        summary_rows.append(
            {
                "Prioritas": info["priority_rank"],
                "Nama Paket": info["nama_paket"],
                "Jumlah Wilayah": info["n_wilayah"],
                "Rata-rata Stunting (%)": round(info["mean_features"]["prevalensi_stunting_pct"], 2),
                "Rata-rata Rasio Beban Posyandu": round(info["mean_features"]["rasio_beban_posyandu"], 1),
                "Rata-rata Sanitasi Aman (%)": round(_get_sanitasi(info["mean_features"]), 1),
                "Rata-rata Pengelolaan Sampah RT (%)": round(info["mean_features"]["pct_pengelolaan_sampah_rt"], 1),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    # Kartu paket: iterasi langsung dari cluster_info (lebih robust daripada iterrows)
    pcols = st.columns(3)
    sorted_clusters = sorted(cluster_info.items(), key=lambda x: x[1]["priority_rank"])
    for col, (cid, info) in zip(pcols, sorted_clusters):
        color = PAKET_COLOR_MAP.get(info["nama_paket"], "#2F6B5E")
        mf = info["mean_features"]
        with col:
            st.markdown(
                f"""
                <div class="cluster-card" style="background:{color}1A; border:1px solid {color}55;">
                    <div style="font-size:0.78rem; text-transform:uppercase; letter-spacing:0.06em; color:{color}; font-weight:700;">
                        Prioritas {info['priority_rank']}
                    </div>
                    <div style="font-family:'Fraunces',serif; font-size:1.05rem; font-weight:700; margin:0.2rem 0 0.5rem 0;">
                        {info['nama_paket']}
                    </div>
                    <div style="font-size:0.85rem; line-height:1.6;">
                        🏥 {info['n_wilayah']} puskesmas<br/>
                        📈 Stunting rata-rata: <b>{mf['prevalensi_stunting_pct']:.2f}%</b><br/>
                        🧑‍🤝‍🧑 Rasio beban posyandu: <b>{mf['rasio_beban_posyandu']:.1f}</b><br/>
                        🚰 Sanitasi aman: <b>{_get_sanitasi(mf):.1f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Peringatan cluster kecil (transparansi limitasi)
    if SMALL_CLUSTERS:
        for cid_str, n in SMALL_CLUSTERS.items():
            nama = cluster_info[int(cid_str)]["nama_paket"]
            st.warning(
                f"⚠️ Cluster **{nama}** hanya berisi **{n} puskesmas** "
                f"({n}/{len(df)} ≈ {n/len(df)*100:.1f}%). Profil rata-ratanya tetap "
                "valid secara statistik, namun perlu disebutkan sebagai catatan "
                "limitasi saat presentasi — interpretasinya harus hati-hati karena "
                "ukuran sampel kecil."
            )

    st.markdown("---")
    colA, colB = st.columns(2)

    with colA:
        st.subheader("Sebaran Puskesmas (PCA 2D)")
        fig_pca = px.scatter(
            df,
            x="pca_x",
            y="pca_y",
            color="nama_paket",
            category_orders={"nama_paket": PAKET_ORDER},
            color_discrete_map=PAKET_COLOR_MAP,
            hover_data=["kecamatan", "puskesmas"] + FEATURES,
            labels={"pca_x": "Komponen Utama 1", "pca_y": "Komponen Utama 2", "nama_paket": "Paket"},
        )
        fig_pca.update_traces(marker=dict(size=11, line=dict(width=1, color="white")))
        fig_pca.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="rgba(0,0,0,0)",
            font_family="Inter",
            legend=dict(orientation="h", yanchor="bottom", y=-0.35),
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    with colB:
        st.subheader("Jumlah Wilayah per Paket")
        fig_bar = px.bar(
            summary_df,
            x="Nama Paket",
            y="Jumlah Wilayah",
            color="Nama Paket",
            category_orders={"Nama Paket": PAKET_ORDER},
            color_discrete_map=PAKET_COLOR_MAP,
            text="Jumlah Wilayah",
        )
        fig_bar.update_layout(
            showlegend=False,
            xaxis_title=None,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="rgba(0,0,0,0)",
            font_family="Inter",
        )
        fig_bar.update_traces(textposition="outside")
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Perbandingan Rata-rata Fitur Antar Paket")
    melted = summary_df.melt(
        id_vars=["Prioritas", "Nama Paket"],
        value_vars=[
            "Rata-rata Stunting (%)",
            "Rata-rata Rasio Beban Posyandu",
            "Rata-rata Sanitasi Aman (%)",
            "Rata-rata Pengelolaan Sampah RT (%)",
        ],
        var_name="Fitur",
        value_name="Nilai",
    )
    fig_feat = px.bar(
        melted,
        x="Fitur",
        y="Nilai",
        color="Nama Paket",
        category_orders={"Nama Paket": PAKET_ORDER},
        color_discrete_map=PAKET_COLOR_MAP,
        barmode="group",
    )
    fig_feat.update_layout(
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="rgba(0,0,0,0)",
        font_family="Inter",
        legend=dict(orientation="h", yanchor="bottom", y=-0.4),
    )
    st.plotly_chart(fig_feat, use_container_width=True)
    st.caption(
        "Catatan: keempat fitur memiliki skala berbeda (persentase vs rasio), "
        "grafik ini untuk melihat pola relatif antar paket, bukan untuk "
        "dibandingkan langsung secara nilai absolut antar fitur."
    )

    st.markdown("---")
    st.subheader("Detail Tiap Paket Intervensi")
    for cid, info in sorted(cluster_info.items(), key=lambda x: x[1]["priority_rank"]):
        color = PAKET_COLOR_MAP[info["nama_paket"]]
        with st.expander(
            f"Prioritas {info['priority_rank']} — {info['nama_paket']} "
            f"({info['n_wilayah']} puskesmas)"
        ):
            st.markdown(paket_badge(info["nama_paket"]), unsafe_allow_html=True)
            st.write(info["deskripsi_paket"])
            wilayah_list = df[df["cluster"] == cid][
                ["kecamatan", "puskesmas"] + FEATURES
            ].reset_index(drop=True)
            wilayah_list = wilayah_list.rename(columns=FEATURE_LABELS)
            st.dataframe(wilayah_list, use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------
# TAB 2: Eksplorasi Wilayah
# ----------------------------------------------------------------------
with tab2:
    st.subheader("Cari & Bandingkan Wilayah")

    kecamatan_list = sorted(df["kecamatan"].unique())
    selected_kec = st.multiselect(
        "Filter berdasarkan Kecamatan", options=kecamatan_list
    )

    view_df = df.copy()
    if selected_kec:
        view_df = view_df[view_df["kecamatan"].isin(selected_kec)]

    display_cols = ["kecamatan", "puskesmas", "nama_paket"] + FEATURES
    st.dataframe(
        view_df[display_cols].rename(
            columns={**FEATURE_LABELS, "nama_paket": "Paket Rekomendasi"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("Detail Satu Puskesmas")
    selected_pkm = st.selectbox(
        "Pilih Puskesmas", options=sorted(df["puskesmas"].unique())
    )
    row = df[df["puskesmas"] == selected_pkm].iloc[0]
    cid = int(row["cluster"])
    info = cluster_info[cid]
    color = PAKET_COLOR_MAP[info["nama_paket"]]

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown(f"**Kecamatan:** {row['kecamatan']}")
        st.markdown(f"**Prioritas:** ke-{info['priority_rank']} dari {kmeans.n_clusters}")
        st.markdown("**Paket Rekomendasi:**")
        st.markdown(paket_badge(info["nama_paket"]), unsafe_allow_html=True)
        st.markdown("")
        st.markdown(
            f"""<div class="cluster-card" style="background:{color}1A; border:1px solid {color}55;">
                {info['deskripsi_paket']}
                </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        for feat in FEATURES:
            st.metric(FEATURE_LABELS[feat], f"{row[feat]:.2f}")
            if feat in FEATURE_NOTES:
                st.caption(FEATURE_NOTES[feat])

# ----------------------------------------------------------------------
# TAB 3: Rekomendasi Wilayah Baru
# ----------------------------------------------------------------------
with tab3:
    st.subheader("Dapatkan Rekomendasi Paket Intervensi")
    st.write(
        "Masukkan nilai 4 indikator wilayah (baru/hipotetis), atau pilih "
        "puskesmas yang sudah ada sebagai contoh nilai awal. Sistem akan "
        "menormalisasi input dengan scaler yang sama seperti saat training, "
        "lalu mencari **centroid cluster terdekat** dan memberikan rekomendasi "
        "paket intervensi."
    )

    mode = st.radio(
        "Sumber nilai awal",
        ["Isi manual", "Gunakan data puskesmas yang sudah ada sebagai contoh"],
        horizontal=True,
    )

    if mode == "Gunakan data puskesmas yang sudah ada sebagai contoh":
        example_pkm = st.selectbox(
            "Pilih contoh puskesmas", options=sorted(df["puskesmas"].unique()), key="example_pkm"
        )
        defaults = df[df["puskesmas"] == example_pkm].iloc[0]
    else:
        defaults = df[FEATURES].mean()

    with st.form("recommendation_form"):
        col1, col2 = st.columns(2)
        with col1:
            prevalensi = st.number_input(
                FEATURE_LABELS["prevalensi_stunting_pct"],
                min_value=0.0,
                max_value=100.0,
                value=float(defaults["prevalensi_stunting_pct"]),
                step=0.01,
                format="%.2f",
            )
            rasio_posyandu = st.number_input(
                FEATURE_LABELS["rasio_beban_posyandu"],
                min_value=0.0,
                value=float(defaults["rasio_beban_posyandu"]),
                step=0.1,
                format="%.2f",
            )
        with col2:
            sanitasi = st.number_input(
                FEATURE_LABELS["pct_sanitasi_aman"],
                min_value=0.0,
                max_value=100.0,
                value=float(defaults["pct_sanitasi_aman"]),
                step=0.1,
                format="%.2f",
            )
            sampah = st.number_input(
                FEATURE_LABELS["pct_pengelolaan_sampah_rt"],
                min_value=0.0,
                max_value=100.0,
                value=float(defaults["pct_pengelolaan_sampah_rt"]),
                step=0.1,
                format="%.2f",
            )
        if "pct_sanitasi_aman" in FEATURE_NOTES:
            st.caption("ℹ️ " + FEATURE_NOTES["pct_sanitasi_aman"])

        submitted = st.form_submit_button("🔍 Dapatkan Rekomendasi")

    if submitted:
        input_vec = np.array([[prevalensi, rasio_posyandu, sanitasi, sampah]])
        input_scaled = scaler.transform(input_vec)
        pred_cluster = int(kmeans.predict(input_scaled)[0])
        info = cluster_info[pred_cluster]
        color = PAKET_COLOR_MAP[info["nama_paket"]]

        distances = kmeans.transform(input_scaled)[0]
        dist_df = pd.DataFrame(
            {
                "Cluster": list(range(len(distances))),
                "Nama Paket": [cluster_info[c]["nama_paket"] for c in range(len(distances))],
                "Prioritas": [cluster_info[c]["priority_rank"] for c in range(len(distances))],
                "Jarak ke Centroid": distances.round(3),
            }
        ).sort_values("Jarak ke Centroid")

        st.markdown(
            f"""<div class="cluster-card" style="background:{color}1A; border:1px solid {color}55;">
                <div style="font-size:0.78rem; text-transform:uppercase; letter-spacing:0.06em; color:{color}; font-weight:700;">
                    Hasil Rekomendasi — Prioritas {info['priority_rank']} dari {kmeans.n_clusters}
                </div>
                <div style="font-family:'Fraunces',serif; font-size:1.3rem; font-weight:700; margin:0.2rem 0 0.6rem 0;">
                    {info['nama_paket']}
                </div>
                <div style="font-size:0.9rem; line-height:1.6;">{info['deskripsi_paket']}</div>
            </div>""",
            unsafe_allow_html=True,
        )

        st.markdown("")
        st.subheader("Detail Kedekatan dengan Setiap Cluster")
        st.dataframe(dist_df, use_container_width=True, hide_index=True)
        st.caption(
            "Semakin kecil jarak, semakin mirip karakteristik wilayah input "
            "dengan profil rata-rata cluster tersebut. Wilayah baru tidak "
            "mengubah posisi centroid (model tidak dilatih ulang)."
        )

# ----------------------------------------------------------------------
# TAB 4: Metodologi & Evaluasi
# ----------------------------------------------------------------------
with tab4:
    st.subheader("Alur Metodologi")
    st.markdown(
        """
        1. **Pengumpulan & Preprocessing Data** — 63 puskesmas Kota Surabaya,
           dari Profil Kesehatan Kota Surabaya 2024 (Dinas Kesehatan Kota
           Surabaya), tidak ada missing value.
        2. **Feature Engineering & Normalisasi** — 4 fitur final (prevalensi
           stunting, rasio beban posyandu, akses sanitasi aman, pengelolaan
           sampah rumah tangga) dinormalisasi dengan `StandardScaler`.
        3. **Clustering K-Means** — k=3 (sesuai jumlah paket intervensi yang
           tersedia), dievaluasi dengan silhouette score.
        4. **Identifikasi Karakteristik Cluster** — rata-rata fitur per
           cluster dianalisis untuk menentukan profil & tingkat prioritas.
        5. **Penentuan Paket Intervensi** — cluster diurutkan berdasarkan
           rata-rata prevalensi stunting (fokus utama judul penelitian),
           lalu dipetakan ke 3 paket intervensi yang telah disepakati.
        6. **Rekomendasi untuk Wilayah Baru** — input fitur baru dinormalisasi
           dengan scaler yang sama, lalu dicari cluster (centroid) terdekat
           via jarak Euclidean.
        7. **Evaluasi & Interpretasi** — silhouette score + visualisasi PCA 2D.
        """
    )

    st.subheader("Evaluasi Model")
    ec1, ec2 = st.columns(2)
    with ec1:
        st.markdown(
            f"""<div class="kms-card">
                    <div class="kms-label">Silhouette Score (k=3)</div>
                    <div class="kms-value">{SIL:.4f}</div>
                </div>""",
            unsafe_allow_html=True,
        )
    with ec2:
        st.markdown(
            f"""<div class="kms-card">
                    <div class="kms-label">Jumlah Wilayah</div>
                    <div class="kms-value">{len(df)} puskesmas</div>
                </div>""",
            unsafe_allow_html=True,
        )

    st.write("")
    st.write(
        "Silhouette score ≈ 0.25 menunjukkan struktur cluster cukup terbentuk "
        "namun antar cluster tidak terpisah ekstrem — hal yang wajar untuk "
        "data kesehatan masyarakat riil, karena karakteristik antarwilayah "
        "umumnya bersifat kontinu (tidak ada batas tajam antara wilayah "
        "'rawan' dan 'aman')."
    )

    st.markdown("---")
    st.subheader("Catatan Data & Limitasi")
    st.markdown(
        """
        - **Definisi `pct_sanitasi_aman`**: kolom ini diambil dari kolom
          *"Akses Sanitasi Layak AMAN"* pada Tabel 81 (tier *"safely managed
          sanitation"* sesuai SDG 6.2) — bukan akses sanitasi layak dasar
          (yang di Kota Surabaya rata-rata sudah mendekati 100%, sehingga
          tidak punya variasi untuk clustering). Tier "aman" inilah yang
          memiliki variasi (≈1%–41%) dan relevan untuk membedakan
          karakteristik antarwilayah.
        - **Unit analisis** adalah *wilayah kerja puskesmas* (63 unit) di
          Kota Surabaya — bukan kabupaten/kota se-Jawa Timur. Rekomendasi
          sistem ini bersifat **intra-kota**: membantu Dinas Kesehatan Kota
          Surabaya memprioritaskan alokasi sumber daya antar-puskesmas dalam
          satu yurisdiksi.
        - **Ukuran cluster tidak seimbang** (lihat peringatan di tab
          Ringkasan jika ada cluster dengan <10 anggota). Ini bukan
          kesalahan teknis, melainkan refleksi kondisi riil: wilayah dengan
          stunting sangat tinggi memang relatif sedikit dibanding wilayah
          dengan kondisi stabil.
        """
    )

    st.subheader("Sumber Data per Fitur")
    st.table(
        pd.DataFrame(
            {
                "Kolom": [FEATURE_LABELS[f] for f in FEATURES],
                "Sumber Tabel (Profil Kesehatan Surabaya 2024)": [
                    "Tabel 48 - Persentase Balita Pendek (TB/U)",
                    "Dihitung: Tabel 47 (jumlah balita) / Tabel 12 (posyandu aktif)",
                    "Tabel 81 - Akses Sanitasi Layak AMAN (Jamban Sehat, tier safely managed)",
                    "Tabel 82 (STBM) - Pengelolaan Sampah Rumah Tangga (PSRT)",
                ],
            }
        )
    )
