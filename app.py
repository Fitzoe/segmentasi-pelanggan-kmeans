import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go

# 1. Page Configuration (Dark Theme + Expanded Sidebar)
st.set_page_config(
    page_title="Retail Customer Segmentation Engine",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Load Trained Model & Scaler
@st.cache_resource
def load_assets():
    model = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_assets()
centroids_orig = scaler.inverse_transform(model.cluster_centers_)

# 3. Session State (Default: Reset / Awaiting Input)
if "is_active" not in st.session_state:
    st.session_state.is_active = False
if "gender" not in st.session_state:
    st.session_state.gender = None
if "age" not in st.session_state:
    st.session_state.age = 18
if "income" not in st.session_state:
    st.session_state.income = 20000
if "spending" not in st.session_state:
    st.session_state.spending = 1

def mark_active():
    st.session_state.is_active = True

def reset_inputs():
    st.session_state.is_active = False
    st.session_state.gender = None
    st.session_state.age = 18
    st.session_state.income = 20000
    st.session_state.spending = 1

# 4. Cluster Definitions (Aligned with K=5 Centroids)
CLUSTERS = {
    0: {
        "name": "Cluster 0 — Selective High-Earners",
        "tag": "High Income · Low Spend",
        "color": "#38BDF8",
        "bg": "rgba(56, 189, 248, 0.10)",
        "border": "rgba(56, 189, 248, 0.35)",
        "summary": "Customers with strong annual purchasing capacity (~$161.3K avg) paired with restrained mall expenditure (23.05 avg score).",
        "strategy": "Deploy curated luxury bundles, private catalog previews, and personalized concierge offers to unlock untapped spending power.",
        "kpi": "Average Order Value (AOV)"
    },
    1: {
        "name": "Cluster 1 — Impulsive Deal-Seekers",
        "tag": "Low Income · High Spend",
        "color": "#FBBF24",
        "bg": "rgba(251, 191, 36, 0.10)",
        "border": "rgba(251, 191, 36, 0.35)",
        "summary": "Modest annual income (~$59.3K avg) combined with high shopping frequency and strong promotional responsiveness (78.50 avg score).",
        "strategy": "Target with time-limited flash sales, BOGO campaigns, seasonal markdowns, and app-exclusive discount vouchers.",
        "kpi": "Campaign Conversion Rate"
    },
    2: {
        "name": "Cluster 2 — Balanced Core Regulars",
        "tag": "Mid Income · Mid Spend",
        "color": "#34D399",
        "bg": "rgba(52, 211, 153, 0.10)",
        "border": "rgba(52, 211, 153, 0.35)",
        "summary": "Steady middle-tier income (~$108.4K avg) with consistent, balanced retail expenditure (50.30 avg score).",
        "strategy": "Sustain retention through tiered loyalty points, weekend cashback incentives, and cross-category recommendations.",
        "kpi": "Repeat Purchase Frequency"
    },
    3: {
        "name": "Cluster 3 — VIP Loyalists",
        "tag": "High Income · High Spend",
        "color": "#A78BFA",
        "bg": "rgba(167, 139, 250, 0.10)",
        "border": "rgba(167, 139, 250, 0.35)",
        "summary": "Highest-value revenue segment combining top-tier annual income (~$160.5K avg) with aggressive spending habits (77.79 avg score).",
        "strategy": "Prioritize VIP membership tiers, early access to new collections, complimentary express perks, and dedicated loyalty rewards.",
        "kpi": "Customer Lifetime Value (CLV)"
    },
    4: {
        "name": "Cluster 4 — Budget-Conscious Savers",
        "tag": "Low Income · Low Spend",
        "color": "#94A3B8",
        "bg": "rgba(148, 163, 184, 0.10)",
        "border": "rgba(148, 163, 184, 0.35)",
        "summary": "Price-sensitive shoppers with lower annual income (~$59.4K avg) and conservative discretionary spending (22.51 avg score).",
        "strategy": "Focus on essential value packs, entry-level bundle discounts, and low-threshold cashback promotions.",
        "kpi": "Customer Retention Rate"
    }
}

# 5. Sleek Dark Theme CSS (Sticky Top Header Removed)
st.markdown("""
<style>
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu,
footer {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
}

.stApp {
    background-color: #0B1120 !important;
    color: #F1F5F9 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

section[data-testid="stSidebar"] {
    background-color: #111827 !important;
    border-right: 1px solid #1E293B !important;
}

section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.25rem !important;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1260px !important;
}

/* Top Hero Banner */
.hero-card {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #1D4ED8 100%);
    border: 1px solid rgba(96, 165, 250, 0.25);
    border-radius: 16px;
    padding: 1.65rem 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
}
.hero-title {
    font-size: 1.65rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0 0 0.35rem 0;
    letter-spacing: -0.02em;
}
.hero-desc {
    font-size: 0.9rem;
    color: #CBD5E1;
    margin: 0 0 0.9rem 0;
    line-height: 1.5;
}
.hero-accent {
    color: #93C5FD;
    font-weight: 600;
}
.pill-row {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.meta-pill {
    font-size: 0.74rem;
    font-weight: 500;
    color: #E2E8F0;
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.28);
    padding: 0.22rem 0.68rem;
    border-radius: 999px;
}

/* Sidebar Section Headers */
.sb-section {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #60A5FA;
    margin-top: 1rem;
    margin-bottom: 0.45rem;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid #1E293B;
}
.sb-label-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 0.5rem;
    margin-bottom: 0.1rem;
}
.sb-label {
    font-size: 0.84rem;
    font-weight: 600;
    color: #E2E8F0;
}
.sb-badge {
    font-size: 0.76rem;
    font-weight: 700;
    color: #93C5FD;
    background: rgba(37, 99, 235, 0.2);
    border: 1px solid rgba(96, 165, 250, 0.3);
    padding: 0.12rem 0.55rem;
    border-radius: 999px;
}
.sb-scale {
    display: flex;
    justify-content: space-between;
    font-size: 0.7rem;
    color: #64748B;
    margin-top: -0.35rem;
    margin-bottom: 0.5rem;
}

/* Empty / Reset State */
.empty-wrap {
    background-color: #111827;
    border: 1.5px dashed #334155;
    border-radius: 16px;
    padding: 2.6rem 2rem;
    text-align: center;
    margin-bottom: 1.25rem;
}
.status-chip {
    display: inline-block;
    background: rgba(251, 191, 36, 0.14);
    color: #FCD34D;
    border: 1px solid rgba(251, 191, 36, 0.3);
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.24rem 0.85rem;
    border-radius: 999px;
    margin-bottom: 0.8rem;
}
.empty-heading {
    font-size: 1.3rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 0.45rem;
}
.empty-sub {
    font-size: 0.88rem;
    color: #94A3B8;
    max-width: 540px;
    margin: 0 auto 1.25rem auto;
    line-height: 1.55;
}
.guide-card {
    background-color: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 0.95rem 1.15rem;
    max-width: 560px;
    margin: 0 auto;
    text-align: left;
    font-size: 0.82rem;
    color: #CBD5E1;
    line-height: 1.55;
}

/* Result Header Bar */
.res-topbar {
    background: linear-gradient(90deg, #1E293B 0%, #0F172A 100%);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 0.8rem 1.15rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 1rem;
}
.res-topbar-left {
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #93C5FD;
}
.res-topbar-right {
    font-size: 0.78rem;
    font-weight: 600;
    color: #E2E8F0;
    background: #1E293B;
    border: 1px solid #334155;
    padding: 0.2rem 0.7rem;
    border-radius: 6px;
}

/* Predicted Cluster Card */
.pred-box {
    border-radius: 14px;
    padding: 1.25rem 1.35rem;
    margin-bottom: 1rem;
}
.pred-kicker {
    font-size: 0.73rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 0.3rem;
}
.pred-header {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    flex-wrap: wrap;
    margin-bottom: 0.5rem;
}
.pred-name {
    font-size: 1.3rem;
    font-weight: 700;
}
.prox-pill {
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.18rem 0.65rem;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.7);
    color: #E2E8F0;
    border: 1px solid rgba(148, 163, 184, 0.25);
}
.pred-summary {
    font-size: 0.85rem;
    color: #CBD5E1;
    line-height: 1.55;
    margin-bottom: 0.9rem;
}
.dist-title {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94A3B8;
    margin-bottom: 0.45rem;
}
.pbar-item {
    margin-bottom: 0.55rem;
}
.pbar-meta {
    display: flex;
    justify-content: space-between;
    font-size: 0.79rem;
    color: #E2E8F0;
    margin-bottom: 0.22rem;
}
.pbar-bg {
    width: 100%;
    height: 7px;
    background-color: rgba(15, 23, 42, 0.85);
    border-radius: 999px;
    overflow: hidden;
}
.pbar-fill {
    height: 100%;
    border-radius: 999px;
}

/* Factor Cards (Right Column) */
.factor-box {
    background-color: #111827;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.65rem;
}
.factor-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.3rem;
}
.factor-name {
    font-size: 0.86rem;
    font-weight: 700;
    color: #F8FAFC;
}
.factor-pill {
    font-size: 0.71rem;
    font-weight: 600;
    padding: 0.15rem 0.55rem;
    border-radius: 6px;
}
.factor-text {
    font-size: 0.81rem;
    color: #94A3B8;
    line-height: 1.48;
}

/* Strategy Card */
.strategy-box {
    background: rgba(16, 185, 129, 0.08);
    border: 1px solid rgba(52, 211, 153, 0.3);
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-top: 0.75rem;
}
.strategy-title {
    font-size: 0.85rem;
    font-weight: 700;
    color: #34D399;
    margin-bottom: 0.35rem;
}
.strategy-body {
    font-size: 0.82rem;
    color: #D1FAE5;
    line-height: 1.52;
    margin: 0 0 0.55rem 0;
}
.strategy-kpi {
    font-size: 0.75rem;
    color: #6EE7B7;
    font-weight: 600;
}

/* Reset Button Styling */
div.stButton > button {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
}
div.stButton > button:hover {
    background-color: #334155 !important;
    border-color: #60A5FA !important;
}
</style>
""", unsafe_allow_html=True)

# 6. Sidebar Controls
with st.sidebar:
    sb_c1, sb_c2 = st.columns([2.2, 1])
    with sb_c1:
        st.markdown("<div style='font-size:1.05rem; font-weight:700; color:#F8FAFC; padding-top:0.2rem;'>Customer Inputs</div>", unsafe_allow_html=True)
    with sb_c2:
        st.button("Reset", on_click=reset_inputs, use_container_width=True)

    st.markdown("<div style='font-size:0.78rem; color:#94A3B8; margin-bottom:0.4rem;'>Configure customer attributes to classify segment membership.</div>", unsafe_allow_html=True)

    # Section 1: Demographics
    st.markdown("<div class='sb-section'>01 · Demographics</div>", unsafe_allow_html=True)
    st.radio(
        "Gender",
        options=["Male", "Female"],
        key="gender",
        horizontal=True,
        on_change=mark_active
    )

    st.markdown(f"<div class='sb-label-row'><span class='sb-label'>Age</span><span class='sb-badge'>{st.session_state.age} yrs</span></div>", unsafe_allow_html=True)
    st.slider("Age", min_value=18, max_value=75, key="age", label_visibility="collapsed", on_change=mark_active)
    st.markdown("<div class='sb-scale'><span>18 yrs</span><span>45 yrs</span><span>75 yrs</span></div>", unsafe_allow_html=True)

    # Section 2: Model Features (USD & Spending Score)
    st.markdown("<div class='sb-section'>02 · Financial & Spend Metrics</div>", unsafe_allow_html=True)

    st.markdown(f"<div class='sb-label-row'><span class='sb-label'>Annual Income (USD)</span><span class='sb-badge'>${st.session_state.income:,}</span></div>", unsafe_allow_html=True)
    st.slider("Annual Income", min_value=20000, max_value=200000, step=1000, key="income", label_visibility="collapsed", on_change=mark_active)
    st.markdown("<div class='sb-scale'><span>$20,000</span><span>$110,000</span><span>$200,000</span></div>", unsafe_allow_html=True)

    st.markdown(f"<div class='sb-label-row'><span class='sb-label'>Spending Score (1–100)</span><span class='sb-badge'>{st.session_state.spending} / 100</span></div>", unsafe_allow_html=True)
    st.slider("Spending Score", min_value=1, max_value=100, step=1, key="spending", label_visibility="collapsed", on_change=mark_active)
    st.markdown("<div class='sb-scale'><span>1 (Low)</span><span>50 (Moderate)</span><span>100 (High)</span></div>", unsafe_allow_html=True)

    # Section 3: Segment Legend Note
    st.markdown("<div class='sb-section'>03 · Segment Reference</div>", unsafe_allow_html=True)
    with st.expander("View 5 Cluster Definitions", expanded=False):
        st.markdown("""
        <div style='font-size:0.78rem; color:#CBD5E1; line-height:1.55;'>
            <b>C0 · Selective:</b> High Income (~$161K), Low Spend (~23)<br>
            <b>C1 · Impulsive:</b> Low Income (~$59K), High Spend (~78)<br>
            <b>C2 · Regular:</b> Mid Income (~$108K), Mid Spend (~50)<br>
            <b>C3 · VIP Loyalist:</b> High Income (~$160K), High Spend (~78)<br>
            <b>C4 · Budget Saver:</b> Low Income (~$59K), Low Spend (~23)
        </div>
        """, unsafe_allow_html=True)

# 7. Main Header Banner
st.markdown("""
<div class="hero-card">
    <div class="hero-title">Retail Customer Segmentation & Targeting Engine</div>
    <p class="hero-desc">
        Automated behavioral profiling across <span class="hero-accent">5 distinct retail segments</span>
        (Selective, Impulsive, Regular, VIP Loyalist, and Budget Saver) powered by K-Means Clustering.
    </p>
    <div class="pill-row">
        <span class="meta-pill">Algorithm: K-Means (K = 5)</span>
        <span class="meta-pill">Initialization: k-means++</span>
        <span class="meta-pill">Feature Scaling: StandardScaler</span>
        <span class="meta-pill">Currency: USD ($)</span>
    </div>
</div>
""", unsafe_allow_html=True)

# 8. Main Dynamic Workspace
if not st.session_state.is_active:
    # STATE 1: AWAITING INPUT / RESET STATE
    st.markdown("""
<div class="empty-wrap">
    <div class="status-chip">Awaiting Customer Input</div>
    <div class="empty-heading">Form Ready / Reset State</div>
    <p class="empty-sub">
        All sidebar controls are currently at baseline values. Select customer demographics or adjust the
        <strong>Annual Income ($)</strong> and <strong>Spending Score</strong> sliders on the left to generate real-time segment classification.
    </p>
    <div class="guide-card">
        <strong>Quick Start Guide:</strong><br>
        1. Select customer <em>Gender</em> and <em>Age</em> in the sidebar.<br>
        2. Drag <em>Annual Income ($20,000 – $200,000)</em> and <em>Spending Score (1 – 100)</em>.<br>
        3. Cluster assignment, centroid proximity, driving factors, and marketing strategy will render automatically.
    </div>
</div>
""", unsafe_allow_html=True)

    with st.expander("Trained Model Centroid Overview (K = 5 Segments)", expanded=True):
        ref_df = pd.DataFrame({
            "Cluster": [f"Cluster {i}" for i in range(5)],
            "Segment Profile": [
                "Selective High-Earners",
                "Impulsive Deal-Seekers",
                "Balanced Core Regulars",
                "VIP Loyalists",
                "Budget-Conscious Savers"
            ],
            "Behavioral Tier": [
                "High Income · Low Spend",
                "Low Income · High Spend",
                "Mid Income · Mid Spend",
                "High Income · High Spend",
                "Low Income · Low Spend"
            ],
            "Centroid Annual Income": [f"${c[0]:,.2f}" for c in centroids_orig],
            "Centroid Spending Score": [round(float(c[1]), 2) for c in centroids_orig]
        })
        st.dataframe(ref_df, use_container_width=True, hide_index=True)

else:
    # STATE 2: ACTIVE PREDICTION RESULT
    input_df = pd.DataFrame(
        [[st.session_state.income, st.session_state.spending]],
        columns=["Annual Income", "Spending Score"]
    )
    input_scaled = scaler.transform(input_df)
    pred_cluster = int(model.predict(input_scaled)[0])
    distances = model.transform(input_scaled)[0]

    # Inverse-distance relative affinity
    inv_d = 1.0 / (distances + 1e-6)
    affinities = (inv_d / inv_d.sum()) * 100
    top3_idx = np.argsort(affinities)[::-1][:3]

    c_info = CLUSTERS[pred_cluster]
    nearest_dist = float(distances[pred_cluster])
    top_pct = int(round(affinities[pred_cluster]))

    # Result Top Bar
    st.markdown(f"""
<div class="res-topbar">
    <span class="res-topbar-left">SEGMENTATION ANALYSIS RESULT</span>
    <span class="res-topbar-right">Centroid Distance: {nearest_dist:.3f}</span>
</div>
""", unsafe_allow_html=True)

    col_main, col_side = st.columns([1.2, 1], gap="large")

    with col_main:
        bar_items = []
        for idx in top3_idx:
            item = CLUSTERS[int(idx)]
            pct = float(affinities[int(idx)])
            bar_items.append(
                f'<div class="pbar-item">'
                f'<div class="pbar-meta"><span>{item["name"]}</span><strong>{pct:.0f}%</strong></div>'
                f'<div class="pbar-bg"><div class="pbar-fill" style="width:{min(pct, 100):.1f}%; background-color:{item["color"]};"></div></div>'
                f'</div>'
            )
        bars_html = "".join(bar_items)

        st.markdown(f"""
<div class="pred-box" style="background-color:{c_info['bg']}; border:1px solid {c_info['border']};">
    <div class="pred-kicker">Predicted Customer Category</div>
    <div class="pred-header">
        <span class="pred-name" style="color:{c_info['color']};">{c_info['name']}</span>
        <span class="prox-pill">{top_pct}% Proximity</span>
    </div>
    <div class="pred-summary">{c_info['summary']}</div>
    <div class="dist-title">Top 3 Nearest Cluster Affinities</div>
    {bars_html}
</div>
""", unsafe_allow_html=True)

        # Clean Dark Plotly Spatial Map (No Overlapping Legend or Modebar)
        fig = go.Figure()
        for i in range(5):
            cl = CLUSTERS[i]
            cx, cy = centroids_orig[i, 0], centroids_orig[i, 1]
            fig.add_trace(go.Scatter(
                x=[cx], y=[cy], mode="markers",
                marker=dict(size=44, color=cl["color"], opacity=0.14, line=dict(width=1, color=cl["color"])),
                showlegend=False, hoverinfo="skip"
            ))
            fig.add_trace(go.Scatter(
                x=[cx], y=[cy], mode="markers+text",
                name=f"C{i}",
                text=[f"C{i}"], textposition="middle center",
                textfont=dict(color="#0B1120", size=10, family="sans-serif"),
                marker=dict(size=20, color=cl["color"], line=dict(width=1.5, color="#FFFFFF")),
                hovertemplate=f"<b>{cl['name']}</b><br>Centroid Income: ${cx:,.0f}<br>Centroid Spending: {cy:.1f}<extra></extra>"
            ))

        fig.add_trace(go.Scatter(
            x=[st.session_state.income],
            y=[st.session_state.spending],
            mode="markers",
            name="Current Customer",
            marker=dict(size=15, color="#F43F5E", symbol="diamond", line=dict(width=2, color="#FFFFFF")),
            hovertemplate=(
                f"<b>Queried Customer</b><br>"
                f"Income: ${st.session_state.income:,}<br>"
                f"Spending Score: {st.session_state.spending}/100<extra></extra>"
            )
        ))

        fig.update_layout(
            title=dict(
                text="Spatial Position vs. 5 Cluster Centroids",
                font=dict(size=14, color="#F1F5F9"),
                x=0.02,
                y=0.96,
                xanchor="left",
                yanchor="top"
            ),
            xaxis=dict(
                title="Annual Income (USD)", range=[10000, 210000], tickprefix="$",
                gridcolor="#1E293B", zeroline=False, color="#94A3B8"
            ),
            yaxis=dict(
                title="Spending Score (1–100)", range=[0, 105],
                gridcolor="#1E293B", zeroline=False, color="#94A3B8"
            ),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.24,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=11, color="#CBD5E1")
            ),
            margin=dict(l=15, r=15, t=42, b=75),
            height=365,
            paper_bgcolor="#111827",
            plot_bgcolor="#0B1120"
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with col_side:
        st.markdown("<div style='font-size:0.92rem; font-weight:700; color:#F8FAFC; margin-bottom:0.15rem;'>Key Driving Factors</div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:0.78rem; color:#94A3B8; margin-bottom:0.65rem;'>Behavioral indicators contributing to the assigned cluster:</div>", unsafe_allow_html=True)

        if st.session_state.income >= 130000:
            inc_tag, inc_bg, inc_fg = "High Purchasing Power", "rgba(52, 211, 153, 0.16)", "#34D399"
        elif st.session_state.income >= 85000:
            inc_tag, inc_bg, inc_fg = "Moderate Purchasing Power", "rgba(56, 189, 248, 0.16)", "#38BDF8"
        else:
            inc_tag, inc_bg, inc_fg = "Budget-Conscious Tier", "rgba(148, 163, 184, 0.16)", "#CBD5E1"

        if st.session_state.spending >= 65:
            spd_tag, spd_bg, spd_fg = "High Mall Engagement", "rgba(251, 191, 36, 0.16)", "#FBBF24"
        elif st.session_state.spending >= 40:
            spd_tag, spd_bg, spd_fg = "Balanced Expenditure", "rgba(56, 189, 248, 0.16)", "#38BDF8"
        else:
            spd_tag, spd_bg, spd_fg = "Conservative Spend", "rgba(148, 163, 184, 0.16)", "#CBD5E1"

        gender_display = st.session_state.gender if st.session_state.gender else "Not Specified"

        st.markdown(f"""
<div class="factor-box">
    <div class="factor-top">
        <span class="factor-name">Annual Income (${st.session_state.income:,})</span>
        <span class="factor-pill" style="background:{inc_bg}; color:{inc_fg};">{inc_tag}</span>
    </div>
    <div class="factor-text">
        Compared against Cluster {pred_cluster} centroid income of <strong>${centroids_orig[pred_cluster, 0]:,.0f}/yr</strong>.
    </div>
</div>

<div class="factor-box">
    <div class="factor-top">
        <span class="factor-name">Spending Score ({st.session_state.spending} / 100)</span>
        <span class="factor-pill" style="background:{spd_bg}; color:{spd_fg};">{spd_tag}</span>
    </div>
    <div class="factor-text">
        Reflects transaction frequency and retail spend intensity relative to cluster center (<strong>{centroids_orig[pred_cluster, 1]:.1f}/100</strong>).
    </div>
</div>

<div class="factor-box">
    <div class="factor-top">
        <span class="factor-name">Demographic Profile ({gender_display}, {st.session_state.age} yrs)</span>
        <span class="factor-pill" style="background:rgba(167,139,250,0.16); color:#A78BFA;">CRM Metadata</span>
    </div>
    <div class="factor-text">
        Logged for campaign personalization; K-Means Euclidean distance is computed strictly on standardized income and spending features.
    </div>
</div>

<div class="strategy-box">
    <div class="strategy-title">Recommended Marketing Strategy · {c_info['tag']}</div>
    <p class="strategy-body">{c_info['strategy']}</p>
    <div class="strategy-kpi">Primary Target KPI: {c_info['kpi']}</div>
</div>
""", unsafe_allow_html=True)
