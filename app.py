import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Konfigurasi Halaman
st.set_page_config(
    page_title="Segmentasi Pelanggan Ritel | K-Means",
    page_icon="🛍️",
    layout="wide"
)

# Load Model & Scaler hasil training Google Colab
@st.cache_resource
def load_assets():
    model = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_assets()

# Pemetaan 5 Segmen berdasarkan Centroid Model K-Means (K=5)
SEGMENT_INFO = {
    0: {
        "nama": "Klaster 0 — Pelanggan Selektif (High Income, Low Spending)",
        "karakter": "Memiliki daya beli sangat tinggi (rata-rata pendapatan ~$161.274/tahun), namun frekuensi dan nilai belanjanya masih rendah (skor rata-rata 23,05).",
        "strategi": "Berikan promo bundling eksklusif, penawaran produk premium/edisi terbatas, serta edukasi katalog produk baru untuk meningkatkan minat belanja.",
        "warna": "#3B82F6"
    },
    1: {
        "nama": "Klaster 1 — Pelanggan Impulsif / Pemburu Diskon (Low Income, High Spending)",
        "karakter": "Pendapatan tahunan tergolong rendah-menengah (rata-rata ~$59.289/tahun), tetapi sangat aktif berbelanja (skor rata-rata 78,50).",
        "strategi": "Targetkan kampanye Flash Sale, voucher diskon musiman, promo beli 1 gratis 1, dan penawaran harga spesial.",
        "warna": "#F59E0B"
    },
    2: {
        "nama": "Klaster 2 — Pelanggan Reguler (Medium Income, Medium Spending)",
        "karakter": "Memiliki pendapatan menengah (rata-rata ~$108.436/tahun) dengan tingkat belanja yang stabil dan seimbang (skor rata-rata 50,30).",
        "strategi": "Pertahankan retensi melalui program poin belanja rutin, diskon akhir pekan, dan rekomendasi produk harian.",
        "warna": "#10B981"
    },
    3: {
        "nama": "Klaster 3 — Pelanggan VIP / Loyal (High Income, High Spending)",
        "karakter": "Segmen paling bernilai dengan pendapatan tinggi (rata-rata ~$160.480/tahun) sekaligus tingkat belanja sangat tinggi (skor rata-rata 77,79).",
        "strategi": "Prioritaskan untuk program VIP Membership, akses awal peluncuran produk baru, hadiah loyalitas eksklusif, dan layanan personal.",
        "warna": "#8B5CF6"
    },
    4: {
        "nama": "Klaster 4 — Pelanggan Hemat (Low Income, Low Spending)",
        "karakter": "Pendapatan tahunan rendah-menengah (rata-rata ~$59.434/tahun) dan sangat berhati-hati dalam pengeluaran (skor rata-rata 22,51).",
        "strategi": "Tawarkan voucher cashback, diskon produk kebutuhan pokok, dan paket hemat ekonomis.",
        "warna": "#6B7280"
    }
}

# Header Aplikasi
st.title("🛍️ Sistem Segmentasi Pelanggan Ritel (K-Means Clustering)")
st.markdown(
    "Aplikasi berbasis Machine Learning untuk mengelompokkan profil pelanggan dan menentukan strategi promosi yang tepat sasaran."
)
st.divider()

# Sidebar Input Data Pelanggan
st.sidebar.header("📋 Input Profil Pelanggan Baru")
nama_pelanggan = st.sidebar.text_input("Nama / ID Pelanggan (Opsional)", value="Pelanggan-001")
usia = st.sidebar.number_input("Usia (Tahun)", min_value=18, max_value=90, value=32)
annual_income = st.sidebar.slider(
    "Pendapatan Tahunan / Annual Income ($)",
    min_value=15000, max_value=200000, value=120000, step=1000
)
spending_score = st.sidebar.slider(
    "Skor Belanja / Spending Score (1 - 100)",
    min_value=1, max_value=100, value=75, step=1
)

prediksi_btn = st.sidebar.button("🔍 Prediksi Segmen Pelanggan", type="primary", use_container_width=True)

# Proses Prediksi
input_data = np.array([[annual_income, spending_score]])
input_scaled = scaler.transform(input_data)
cluster_pred = int(model.predict(input_scaled)[0])
hasil = SEGMENT_INFO[cluster_pred]

# Tampilan Utama (2 Kolom)
col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("🎯 Hasil Analisis Segmentasi")
    st.info(f"**Subjek:** {nama_pelanggan} (Usia: {usia} tahun) | **Pendapatan:** ${annual_income:,} | **Skor Belanja:** {spending_score}/100")

    st.markdown(f"### {hasil['nama']}")
    st.markdown(f"**Karakteristik Segmen:**\n{hasil['karakter']}")
    st.success(f"**💡 Rekomendasi Strategi Promosi:**\n\n{hasil['strategi']}")

    # Tabel Referensi 5 Centroid
    with st.expander("📊 Lihat Tabel Referensi Pusat 5 Klaster (Centroids)"):
        centroids_orig = scaler.inverse_transform(model.cluster_centers_)
        ref_df = pd.DataFrame({
            "Klaster": [f"Klaster {i}" for i in range(5)],
            "Kategori Segmen": [
                "Pelanggan Selektif",
                "Pelanggan Impulsif",
                "Pelanggan Reguler",
                "Pelanggan VIP / Loyal",
                "Pelanggan Hemat"
            ],
            "Rata-rata Income ($)": [f"${c[0]:,.2f}" for c in centroids_orig],
            "Rata-rata Spending Score": [round(c[1], 2) for c in centroids_orig]
        })
        st.dataframe(ref_df, use_container_width=True, hide_index=True)

with col2:
    st.subheader("📍 Posisi Pelanggan pada Peta Klaster")
    centroids_orig = scaler.inverse_transform(model.cluster_centers_)

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#3B82F6", "#F59E0B", "#10B981", "#8B5CF6", "#6B7280"]
    labels = [
        "Klaster 0 (Selektif)",
        "Klaster 1 (Impulsif)",
        "Klaster 2 (Reguler)",
        "Klaster 3 (VIP)",
        "Klaster 4 (Hemat)"
    ]

    for i in range(5):
        ax.scatter(
            centroids_orig[i, 0], centroids_orig[i, 1],
            c=colors[i], s=260, marker="o", alpha=0.85, edgecolors="black", label=labels[i]
        )

    # Titik Posisi Pelanggan Input
    ax.scatter(
        annual_income, spending_score,
        c="red", s=320, marker="*", edgecolors="black", linewidth=1.2,
        label=f"Input ({nama_pelanggan})", zorder=5
    )

    ax.set_xlim(10000, 210000)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Annual Income ($)")
    ax.set_ylabel("Spending Score (1 - 100)")
    ax.set_title("Pemetaan Input Pelanggan terhadap 5 Pusat Segmen")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8)
    st.pyplot(fig)
