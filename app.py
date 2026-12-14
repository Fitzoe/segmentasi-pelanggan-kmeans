import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Konfigurasi Halaman (Full-width, tanpa sidebar agar tampil seperti web aplikasi penuh)
st.set_page_config(
    page_title="Segmentasi Pelanggan Ritel — K-Means Clustering",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Load Model & Scaler hasil training Google Colab
@st.cache_resource
def load_assets():
    model = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_assets()
centroids_orig = scaler.inverse_transform(model.cluster_centers_)

# Inisialisasi State Form (Default: Belum diisi / Reset, persis seperti referensi)
if "form_active" not in st.session_state:
    st.session_state.form_active = False
if "gender" not in st.session_state:
    st.session_state.gender = None
if "usia" not in st.session_state:
    st.session_state.usia = 18
if "member" not in st.session_state:
    st.session_state.member = "-- Pilih Status Member --"
if "frekuensi" not in st.session_state:
    st.session_state.frekuensi = None
if "income" not in st.session_state:
    st.session_state.income = 20000
if "spending" not in st.session_state:
    st.session_state.spending = 1
if "kategori" not in st.session_state:
    st.session_state.kategori = "None (Belum Dipilih)"

def activate_form():
    st.session_state.form_active = True

def reset_form():
    st.session_state.form_active = False
    st.session_state.gender = None
    st.session_state.usia = 18
    st.session_state.member = "-- Pilih Status Member --"
    st.session_state.frekuensi = None
    st.session_state.income = 20000
    st.session_state.spending = 1
    st.session_state.kategori = "None (Belum Dipilih)"

# Data Profil 5 Segmen Pelanggan (Berdasarkan Centroid K-Means K=5)
SEGMENT_DATA = {
    0: {
        "nama": "Klaster 0 — Pelanggan Selektif",
        "tag": "Pendapatan Tinggi · Belanja Rendah",
        "warna": "#1d4ed8",
        "bg_soft": "#eff6ff",
        "ringkasan": "Memiliki kapasitas daya beli sangat tinggi (rata-rata ~$161.274/tahun), namun frekuensi dan skor belanjanya masih tergolong rendah (rata-rata 23,05).",
        "rekomendasi": "Tawarkan paket bundling eksklusif, katalog produk edisi terbatas, serta layanan personal untuk mendorong peningkatan nilai transaksi."
    },
    1: {
        "nama": "Klaster 1 — Pelanggan Impulsif",
        "tag": "Pendapatan Rendah · Belanja Tinggi",
        "warna": "#d97706",
        "bg_soft": "#fffbeb",
        "ringkasan": "Pendapatan tahunan berada pada kategori rendah-menengah (rata-rata ~$59.289/tahun), tetapi sangat responsif dan aktif berbelanja (skor rata-rata 78,50).",
        "rekomendasi": "Fokuskan kampanye Flash Sale, voucher potongan harga langsung, promo beli 1 gratis 1, dan penawaran diskon musiman."
    },
    2: {
        "nama": "Klaster 2 — Pelanggan Reguler",
        "tag": "Pendapatan Menengah · Belanja Menengah",
        "warna": "#059669",
        "bg_soft": "#ecfdf5",
        "ringkasan": "Memiliki pendapatan menengah yang stabil (rata-rata ~$108.436/tahun) dengan pola pengeluaran yang seimbang dan konsisten (skor rata-rata 50,30).",
        "rekomendasi": "Pertahankan loyalitas melalui program poin belanja rutin, promo akhir pekan, serta rekomendasi produk kebutuhan harian."
    },
    3: {
        "nama": "Klaster 3 — Pelanggan VIP / Loyal",
        "tag": "Pendapatan Tinggi · Belanja Tinggi",
        "warna": "#7c3aed",
        "bg_soft": "#f5f3ff",
        "ringkasan": "Segmen pelanggan paling bernilai dengan pendapatan tahunan tinggi (rata-rata ~$160.480/tahun) sekaligus tingkat belanja sangat aktif (skor rata-rata 77,79).",
        "rekomendasi": "Prioritaskan program VIP Membership, akses awal peluncuran produk baru, hadiah loyalitas eksklusif, dan bebas biaya layanan."
    },
    4: {
        "nama": "Klaster 4 — Pelanggan Hemat",
        "tag": "Pendapatan Rendah · Belanja Rendah",
        "warna": "#475569",
        "bg_soft": "#f8fafc",
        "ringkasan": "Pendapatan tahunan tergolong rendah-menengah (rata-rata ~$59.434/tahun) dengan pola pengeluaran yang sangat berhati-hati (skor rata-rata 22,51).",
        "rekomendasi": "Berikan voucher cashback, promo paket hemat ekonomis, dan diskon khusus untuk produk kebutuhan pokok."
    }
}

# CSS Custom: Light Theme, Top Blue Gradient Hero, Rounded White Cards
st.markdown("""
<style>
/* Sembunyikan chrome bawaan Streamlit */
#MainMenu, header, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"] {
    display: none !important;
}

/* Latar belakang halaman biru-abu lembut */
.stApp {
    background-color: #eef4fb !important;
    color: #1e293b !important;
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    padding-top: 0 !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1280px !important;
}

/* Top Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #0a3d7a 0%, #1565c0 55%, #1e88e5 100%);
    color: #ffffff;
    padding: 1.85rem 2.4rem;
    border-radius: 0 0 18px 18px;
    margin-bottom: 1.6rem;
    box-shadow: 0 6px 20px rgba(13, 71, 161, 0.16);
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 700;
    margin: 0 0 0.35rem 0;
    letter-spacing: -0.01em;
}
.hero-subtitle {
    font-size: 0.92rem;
    color: #e2e8f0;
    margin: 0;
    line-height: 1.5;
}
.hero-highlight {
    color: #fde047;
    font-weight: 600;
}

/* Styling Kartu Utama (Kolom Kiri & Kanan) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 16px !important;
    padding: 1.35rem 1.5rem !important;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.05) !important;
}

/* Heading Bagian di Dalam Form */
.sec-label {
    font-size: 0.76rem;
    font-weight: 700;
    color: #2563eb;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-top: 0.85rem;
    margin-bottom: 0.55rem;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid #f1f5f9;
}

.field-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: #334155;
    margin-bottom: 0.25rem;
}

.slider-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.15rem;
}
.pill-val {
    background-color: #dbeafe;
    color: #1d4ed8;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 0.15rem 0.6rem;
    border-radius: 999px;
}
.pill-val-amber {
    background-color: #fef3c7;
    color: #b45309;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 0.15rem 0.6rem;
    border-radius: 999px;
}
.scale-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    color: #64748b;
    margin-top: -0.35rem;
    margin-bottom: 0.6rem;
}

/* Override warna teks widget Streamlit agar kontras di tema terang */
label, .stRadio label, .stSelectbox label, .stSlider label {
    color: #334155 !important;
}
div[data-baseweb="select"] > div {
    background-color: #f8fafc !important;
    color: #1e293b !important;
    border-color: #cbd5e1 !important;
    border-radius: 8px !important;
}

/* Tombol Reset Form */
div.stButton > button {
    background-color: #fefce8 !important;
    color: #854d0e !important;
    border: 1px solid #fde047 !important;
    border-radius: 8px !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    padding: 0.3rem 0.75rem !important;
}
div.stButton > button:hover {
    background-color: #fef08a !important;
}

/* State Kosong / Form Sebelum Diisi (Kanan) */
.empty-state-box {
    border: 1.5px dashed #cbd5e1;
    border-radius: 14px;
    padding: 2.2rem 1.5rem;
    text-align: center;
    background-color: #fafcff;
    margin-top: 0.4rem;
}
.wait-badge {
    display: inline-block;
    background-color: #fef3c7;
    color: #92400e;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.25rem 0.85rem;
    border-radius: 999px;
    margin-bottom: 0.75rem;
}
.empty-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 0.45rem;
}
.empty-desc {
    font-size: 0.88rem;
    color: #64748b;
    line-height: 1.5;
    margin-bottom: 1.25rem;
}
.guide-box {
    background-color: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 10px;
    padding: 0.9rem 1rem;
    text-align: left;
    font-size: 0.82rem;
    color: #1e3a8a;
    line-height: 1.5;
}

/* State Hasil Prediksi (Kanan saat Form Diisi) */
.result-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #ffffff;
    padding: 0.85rem 1.1rem;
    border-radius: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 1rem;
}
.result-banner-title {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.06em;
}
.result-banner-index {
    background-color: rgba(255, 255, 255, 0.16);
    padding: 0.2rem 0.65rem;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 600;
}
.pred-card {
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.9rem;
}
.pred-kicker {
    font-size: 0.74rem;
    color: #64748b;
    font-weight: 600;
    margin-bottom: 0.25rem;
}
.pred-title-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    flex-wrap: wrap;
    margin-bottom: 0.45rem;
}
.pred-main-title {
    font-size: 1.25rem;
    font-weight: 700;
}
.conf-pill {
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    background-color: #e0f2fe;
    color: #0369a1;
}
.bar-row {
    margin-top: 0.55rem;
}
.bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.77rem;
    color: #334155;
    margin-bottom: 0.2rem;
}
.bar-track {
    width: 100%;
    height: 7px;
    background-color: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill {
    height: 100%;
    border-radius: 999px;
}
.factor-card {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.55rem;
}
.factor-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.83rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 0.2rem;
}
.factor-tag {
    font-size: 0.71rem;
    font-weight: 600;
    padding: 0.12rem 0.5rem;
    border-radius: 6px;
}
.factor-desc {
    font-size: 0.79rem;
    color: #475569;
    line-height: 1.4;
}
.rec-box {
    background-color: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 10px;
    padding: 0.9rem 1rem;
    margin-top: 0.75rem;
}
.rec-title {
    font-size: 0.84rem;
    font-weight: 700;
    color: #166534;
    margin-bottom: 0.3rem;
}
.rec-text {
    font-size: 0.81rem;
    color: #15803d;
    line-height: 1.48;
    margin: 0;
}
</style>
""", unsafe_allow_html=True)

# Top Hero Banner
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">Kenali Profilmu, Pahami Pelangganmu</div>
    <p class="hero-subtitle">
        Klasifikasi otomatis segmen pelanggan ritel (<span class="hero-highlight">Selektif / Impulsif / Reguler / VIP / Hemat</span>)
        berbasis algoritma <strong>K-Means Clustering</strong> untuk menentukan strategi promosi yang tepat sasaran.
    </p>
</div>
""", unsafe_allow_html=True)

# Layout 2 Kolom Sejajar
col_left, col_right = st.columns([1.22, 1], gap="large")

# ==================== KOLOM KIRI: FORM INPUT ====================
with col_left:
    with st.container(border=True):
        h_left, h_right = st.columns([3, 1])
        with h_left:
            st.markdown("<div style='font-size:1.08rem; font-weight:700; color:#0f172a;'>Form Profil & Perilaku Belanja</div>", unsafe_allow_html=True)
            st.markdown("<div style='font-size:0.8rem; color:#64748b;'>Pilih kondisi dan geser slider sesuai profil pelanggan saat ini.</div>", unsafe_allow_html=True)
        with h_right:
            st.button("Reset Form", on_click=reset_form, use_container_width=True)

        # 1. PROFIL & DEMOGRAFI
        st.markdown("<div class='sec-label'>1. Profil & Demografi Pelanggan</div>", unsafe_allow_html=True)
        p1, p2 = st.columns(2, gap="medium")
        with p1:
            st.markdown("<div class='field-title'>Jenis Kelamin (Gender)</div>", unsafe_allow_html=True)
            st.radio(
                "Gender",
                options=["Laki-laki", "Perempuan"],
                key="gender",
                horizontal=True,
                label_visibility="collapsed",
                on_change=activate_form
            )
        with p2:
            st.markdown(f"""
            <div class="slider-header">
                <span class="field-title">Usia (Age)</span>
                <span class="pill-val">{st.session_state.usia} Tahun</span>
            </div>
            """, unsafe_allow_html=True)
            st.slider(
                "Usia",
                min_value=18,
                max_value=75,
                key="usia",
                label_visibility="collapsed",
                on_change=activate_form
            )
            st.markdown("<div class='scale-row'><span>18 th</span><span>45 th</span><span>75 th</span></div>", unsafe_allow_html=True)

        p3, p4 = st.columns(2, gap="medium")
        with p3:
            st.markdown("<div class='field-title'>Status Keanggotaan</div>", unsafe_allow_html=True)
            st.selectbox(
                "Status Member",
                options=["-- Pilih Status Member --", "Non-Member", "Silver Member", "Gold Member", "Platinum Member"],
                key="member",
                label_visibility="collapsed",
                on_change=activate_form
            )
        with p4:
            st.markdown("<div class='field-title'>Frekuensi Kunjungan</div>", unsafe_allow_html=True)
            st.radio(
                "Frekuensi",
                options=["Jarang", "Bulanan", "Mingguan"],
                key="frekuensi",
                horizontal=True,
                label_visibility="collapsed",
                on_change=activate_form
            )

        # 2. KEUANGAN & SKOR BELANJA
        st.markdown("<div class='sec-label'>2. Keuangan & Skor Belanja (Fitur Model)</div>", unsafe_allow_html=True)
        f1, f2 = st.columns(2, gap="medium")
        with f1:
            st.markdown(f"""
            <div class="slider-header">
                <span class="field-title">Annual Income ($)</span>
                <span class="pill-val">${st.session_state.income:,}</span>
            </div>
            """, unsafe_allow_html=True)
            st.slider(
                "Annual Income",
                min_value=20000,
                max_value=200000,
                step=1000,
                key="income",
                label_visibility="collapsed",
                on_change=activate_form
            )
            st.markdown("<div class='scale-row'><span>$20.000</span><span>$110.000</span><span>$200.000</span></div>", unsafe_allow_html=True)

        with f2:
            st.markdown(f"""
            <div class="slider-header">
                <span class="field-title">Spending Score (1-100)</span>
                <span class="pill-val-amber">{st.session_state.spending}/100</span>
            </div>
            """, unsafe_allow_html=True)
            st.slider(
                "Spending Score",
                min_value=1,
                max_value=100,
                step=1,
                key="spending",
                label_visibility="collapsed",
                on_change=activate_form
            )
            st.markdown("<div class='scale-row'><span>1 (Rendah)</span><span>50 (Sedang)</span><span>100 (Tinggi)</span></div>", unsafe_allow_html=True)

        # 3. PREFERENSI KATEGORI BELANJA
        st.markdown("<div class='sec-label'>3. Preferensi Kategori Belanja</div>", unsafe_allow_html=True)
        st.radio(
            "Preferensi Kategori",
            options=[
                "None (Belum Dipilih)",
                "Kebutuhan Pokok",
                "Fashion & Aksesoris",
                "Elektronik & Gadget",
                "Produk Premium",
                "Promo & Diskon"
            ],
            key="kategori",
            horizontal=True,
            label_visibility="collapsed",
            on_change=activate_form
        )

        # Collapsible Catatan Penjelasan 5 Segmen (Persis seperti box Catatan di PDF Pani)
        with st.expander("Catatan Penjelasan 5 Segmen Pelanggan (Klik untuk Buka/Tutup)", expanded=True):
            st.markdown("""
            <div style="font-size: 0.8rem; color: #334155; line-height: 1.55;">
                <ul style="margin: 0; padding-left: 1.15rem;">
                    <li><strong>Klaster 0 (Pelanggan Selektif):</strong> Pendapatan tahunan tinggi (~$161k), namun skor belanja rendah (~23).</li>
                    <li><strong>Klaster 1 (Pelanggan Impulsif):</strong> Pendapatan tahunan rendah (~$59k), tetapi sangat aktif belanja (~78).</li>
                    <li><strong>Klaster 2 (Pelanggan Reguler):</strong> Pendapatan menengah (~$108k) dengan skor belanja stabil (~50).</li>
                    <li><strong>Klaster 3 (Pelanggan VIP / Loyal):</strong> Pendapatan tahunan tinggi (~$160k) dan skor belanja sangat tinggi (~78).</li>
                    <li><strong>Klaster 4 (Pelanggan Hemat):</strong> Pendapatan tahunan rendah (~$59k) dan pengeluaran sangat hemat (~23).</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

# ==================== KOLOM KANAN: PANEL HASIL DINAMIS ====================
with col_right:
    with st.container(border=True):
        if not st.session_state.form_active:
            # STATE 1: FORM SEBELUM DIISI / DI-RESET
            st.markdown("""
            <div class="empty-state-box">
                <div class="wait-badge">Menunggu Input Pengguna</div>
                <div class="empty-title">Form Telah Direset</div>
                <p class="empty-desc">
                    Silakan pilih opsi dan geser slider sesuai profil pelanggan di sebelah kiri
                    untuk melihat hasil analisis segmentasi secara otomatis.
                </p>
                <div class="guide-box">
                    <strong>Panduan Singkat:</strong><br>
                    Seluruh pilihan tombol saat ini kosong dan slider berada di posisi minimum.
                    Mulai pilih salah satu opsi atau geser slider <em>Annual Income</em> dan
                    <em>Spending Score</em> untuk menampilkan prediksi klaster otomatis.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:
            # STATE 2: FORM DIISI (PREDIKSI AKTIF)
            input_df = pd.DataFrame(
                [[st.session_state.income, st.session_state.spending]],
                columns=["Annual Income", "Spending Score"]
            )
            input_scaled = scaler.transform(input_df)
            pred_cluster = int(model.predict(input_scaled)[0])
            distances = model.transform(input_scaled)[0]

            # Hitung tingkat kedekatan relatif (inverse distance weighting)
            inv_d = 1.0 / (distances + 1e-6)
            affinities = (inv_d / inv_d.sum()) * 100
            top_indices = np.argsort(affinities)[::-1][:3]

            seg = SEGMENT_DATA[pred_cluster]
            min_dist = float(distances[pred_cluster])
            conf_pct = int(round(affinities[pred_cluster]))

            # Header Gelap Hasil
            st.markdown(f"""
            <div class="result-banner">
                <span class="result-banner-title">HASIL SEGMENTASI PELANGGAN</span>
                <span class="result-banner-index">Jarak Centroid: {min_dist:.2f}</span>
            </div>
            """, unsafe_allow_html=True)

            # Kartu Kategori Terprediksi + Distribusi Kedekatan
            bars_html = ""
            for idx in top_indices:
                s_item = SEGMENT_DATA[int(idx)]
                pct_val = affinities[int(idx)]
                bars_html += f"""
                <div class="bar-row">
                    <div class="bar-label">
                        <span>{s_item['nama']}</span>
                        <strong>{pct_val:.0f}%</strong>
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width: {min(pct_val, 100):.1f}%; background-color: {s_item['warna']};"></div>
                    </div>
                </div>
                """

            st.markdown(f"""
            <div class="pred-card" style="background-color: {seg['bg_soft']};">
                <div class="pred-kicker">Kategori Segmen Terprediksi</div>
                <div class="pred-title-row">
                    <span class="pred-main-title" style="color: {seg['warna']};">{seg['nama']}</span>
                    <span class="conf-pill">Kedekatan {conf_pct}%</span>
                </div>
                <div style="font-size: 0.81rem; color: #334155; line-height: 1.48; margin-bottom: 0.65rem;">
                    {seg['ringkasan']}
                </div>
                <div style="font-size: 0.74rem; font-weight: 700; color: #475569; margin-top: 0.5rem;">
                    Distribusi Kedekatan 3 Klaster Terdekat
                </div>
                {bars_html}
            </div>
            """, unsafe_allow_html=True)

            # Faktor Utama yang Memengaruhi
            inc_status = "Daya Beli Tinggi" if st.session_state.income >= 130000 else ("Daya Beli Menengah" if st.session_state.income >= 85000 else "Daya Beli Terbatas")
            inc_badge_bg = "#dcfce7" if st.session_state.income >= 130000 else ("#e0f2fe" if st.session_state.income >= 85000 else "#f1f5f9")
            inc_badge_fg = "#166534" if st.session_state.income >= 130000 else ("#0369a1" if st.session_state.income >= 85000 else "#475569")

            spd_status = "Belanja Sangat Aktif" if st.session_state.spending >= 65 else ("Belanja Stabil" if st.session_state.spending >= 40 else "Belanja Hemat")
            spd_badge_bg = "#fef3c7" if st.session_state.spending >= 65 else ("#e0f2fe" if st.session_state.spending >= 40 else "#f1f5f9")
            spd_badge_fg = "#92400e" if st.session_state.spending >= 65 else ("#0369a1" if st.session_state.spending >= 40 else "#475569")

            st.markdown(f"""
            <div style="font-size: 0.86rem; font-weight: 700; color: #0f172a; margin-bottom: 0.15rem;">
                Faktor Utama yang Memengaruhi
            </div>
            <div style="font-size: 0.76rem; color: #64748b; margin-bottom: 0.55rem;">
                Ringkasan indikator profil pelanggan berdasarkan data yang dimasukkan:
            </div>
            <div class="factor-card">
                <div class="factor-head">
                    <span>Pendapatan Tahunan (Annual Income)</span>
                    <span class="factor-tag" style="background:{inc_badge_bg}; color:{inc_badge_fg};">{inc_status}</span>
                </div>
                <div class="factor-desc">
                    Pendapatan sebesar <strong>${st.session_state.income:,}/tahun</strong> dibandingkan pusat klaster
                    terpilih (${centroids_orig[pred_cluster, 0]:,.0f}/tahun).
                </div>
            </div>
            <div class="factor-card">
                <div class="factor-head">
                    <span>Skor Belanja (Spending Score)</span>
                    <span class="factor-tag" style="background:{spd_badge_bg}; color:{spd_badge_fg};">{spd_status}</span>
                </div>
                <div class="factor-desc">
                    Skor belanja <strong>{st.session_state.spending}/100</strong> mencerminkan tingkat frekuensi dan
                    intensitas transaksi pelanggan di pusat perbelanjaan.
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Rekomendasi Strategi Promosi
            st.markdown(f"""
            <div class="rec-box">
                <div class="rec-title">Rekomendasi Strategi Promosi ({seg['tag']})</div>
                <p class="rec-text">{seg['rekomendasi']}</p>
            </div>
            """, unsafe_allow_html=True)
