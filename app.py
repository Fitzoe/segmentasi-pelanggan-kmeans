import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go

# 1. Page Configuration
st.set_page_config(
    page_title="Customer Segmentation Engine",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom Minimalist Dashboard CSS
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1280px;
    }
    .header-box {
        border-bottom: 1px solid rgba(128, 128, 128, 0.25);
        padding-bottom: 1rem;
        margin-bottom: 1.5rem;
    }
    .header-title {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .header-sub {
        font-size: 0.92rem;
        opacity: 0.72;
        margin-top: 0.35rem;
    }
    .badge-row {
        display: flex;
        gap: 0.5rem;
        margin-top: 0.75rem;
        flex-wrap: wrap;
    }
    .tech-badge {
        font-size: 0.75rem;
        font-weight: 500;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        border: 1px solid rgba(128, 128, 128, 0.35);
        background: rgba(128, 128, 128, 0.08);
    }
    .kpi-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 1rem 1.15rem;
        background: rgba(128, 128, 128, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.65;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        line-height: 1.25;
    }
    .kpi-note {
        font-size: 0.8rem;
        opacity: 0.7;
        margin-top: 0.25rem;
    }
    .detail-panel {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 1.25rem;
        background: rgba(128, 128, 128, 0.04);
    }
    .section-kicker {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.6;
        margin-bottom: 0.25rem;
    }
    .segment-heading {
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 0.75rem;
    }
    .action-box {
        border-left: 3px solid #2563EB;
        padding: 0.75rem 1rem;
        background: rgba(37, 99, 235, 0.08);
        border-radius: 0 8px 8px 0;
        margin-top: 1rem;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    div.stButton > button {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# 3. Load Trained Model & Scaler
@st.cache_resource
def load_assets():
    model = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_assets()
centroids_orig = scaler.inverse_transform(model.cluster_centers_)

# 4. Business Segment Metadata (Aligned with K=5 Centroids)
SEGMENTS = {
    0: {
        "code": "Cluster 0",
        "title": "Selective / High-Capacity",
        "tag": "High Income · Low Spend",
        "color": "#3B82F6",
        "behavior": "High annual purchasing capacity (~$161.3K avg) paired with restrained mall expenditure (23.05 score). Tends to buy selectively rather than browsing.",
        "strategy": "Deploy curated premium bundles, private catalog previews, and high-ticket concierge offers to convert untapped spending power.",
        "kpi": "Average Order Value (AOV)"
    },
    1: {
        "code": "Cluster 1",
        "title": "Impulsive / Promo-Driven",
        "tag": "Low Income · High Spend",
        "color": "#F59E0B",
        "behavior": "Modest annual income (~$59.3K avg) combined with high shopping frequency and responsiveness (78.50 score).",
        "strategy": "Target with time-limited flash sales, BOGO promotions, seasonal markdowns, and gamified app vouchers.",
        "kpi": "Campaign Conversion Rate"
    },
    2: {
        "code": "Cluster 2",
        "title": "Core / Balanced Regulars",
        "tag": "Mid Income · Mid Spend",
        "color": "#10B981",
        "behavior": "Consistent middle-tier income (~$108.4K avg) and steady spending habits (50.30 score). Forms the stable baseline revenue group.",
        "strategy": "Maintain retention via tiered loyalty points, weekend cashback rewards, and cross-category product recommendations.",
        "kpi": "Repeat Purchase Frequency"
    },
    3: {
        "code": "Cluster 3",
        "title": "VIP / High-Value Loyalists",
        "tag": "High Income · High Spend",
        "color": "#8B5CF6",
        "behavior": "Top-tier revenue contributors combining high annual income (~$160.5K avg) with aggressive spending scores (77.79 avg).",
        "strategy": "Prioritize VIP membership perks, early access to new collections, complimentary express services, and dedicated loyalty rewards.",
        "kpi": "Customer Lifetime Value (CLV)"
    },
    4: {
        "code": "Cluster 4",
        "title": "Conservative / Budget-Focused",
        "tag": "Low Income · Low Spend",
        "color": "#64748B",
        "behavior": "Price-sensitive segment with lower annual income (~$59.4K avg) and minimal discretionary mall spending (22.51 score).",
        "strategy": "Focus on essential value packs, entry-level discounts, and low-threshold cashback incentives.",
        "kpi": "Customer Acquisition Cost (CAC)"
    }
}

# 5. Top Header
st.markdown("""
<div class="header-box">
    <div class="header-title">Retail Customer Segmentation Dashboard</div>
    <div class="header-sub">Unsupervised K-Means clustering engine for customer profiling and targeted marketing allocation.</div>
    <div class="badge-row">
        <span class="tech-badge">Algorithm: K-Means (K = 5)</span>
        <span class="tech-badge">Init: k-means++</span>
        <span class="tech-badge">Scaler: StandardScaler</span>
        <span class="tech-badge">Training Split: 80% (n = 12,063)</span>
    </div>
</div>
""", unsafe_allow_html=True)

# 6. Sidebar Controls
with st.sidebar:
    st.subheader("Customer Parameters")
    st.caption("Adjust financial and behavioral metrics to classify a customer profile.")

    customer_id = st.text_input("Customer Reference ID", value="CUST-1042")
    annual_income = st.slider(
        "Annual Income (USD)",
        min_value=15000,
        max_value=200000,
        value=120000,
        step=1000,
        format="$%d"
    )
    spending_score = st.slider(
        "Spending Score (1 - 100)",
        min_value=1,
        max_value=100,
        value=75,
        step=1
    )

    st.markdown("---")
    st.caption("Quick Presets")
    col_p1, col_p2 = st.columns(2)
    if col_p1.button("Sample VIP"):
        st.session_state["preset_inc"] = 165000
        st.session_state["preset_spd"] = 82
        st.rerun()
    if col_p2.button("Sample Budget"):
        st.session_state["preset_inc"] = 48000
        st.session_state["preset_spd"] = 20
        st.rerun()

if "preset_inc" in st.session_state:
    annual_income = st.session_state.pop("preset_inc")
if "preset_spd" in st.session_state:
    spending_score = st.session_state.pop("preset_spd")

# 7. Inference Calculation
input_array = np.array([[annual_income, spending_score]])
input_scaled = scaler.transform(input_array)
pred_cluster = int(model.predict(input_scaled)[0])
distances = model.transform(input_scaled)[0]
nearest_dist = float(distances[pred_cluster])
seg = SEGMENTS[pred_cluster]

# 8. Main Navigation Tabs
tab_single, tab_batch, tab_ref = st.tabs([
    "Single Customer Analysis",
    "Batch CSV Scoring",
    "Cluster Centroids"
])

with tab_single:
    # KPI Summary Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Assigned Segment</div>
            <div class="kpi-value" style="color: {seg['color']};">{seg['code']}</div>
            <div class="kpi-note">{seg['title']}</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Annual Income</div>
            <div class="kpi-value">${annual_income:,.0f}</div>
            <div class="kpi-note">Centroid: ${centroids_orig[pred_cluster, 0]:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Spending Score</div>
            <div class="kpi-value">{spending_score} / 100</div>
            <div class="kpi-note">Centroid: {centroids_orig[pred_cluster, 1]:.1f} / 100</div>
        </div>
        """, unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Centroid Distance</div>
            <div class="kpi-value">{nearest_dist:.3f}</div>
            <div class="kpi-note">Standardized Euclidean</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    # Visualization + Actionable Profile
    col_chart, col_info = st.columns([1.35, 1], gap="large")

    with col_chart:
        fig = go.Figure()

        # Plot 5 Cluster Centroids + Subtle Halo Rings
        for i in range(5):
            s_info = SEGMENTS[i]
            cx, cy = centroids_orig[i, 0], centroids_orig[i, 1]

            # Outer subtle zone marker
            fig.add_trace(go.Scatter(
                x=[cx],
                y=[cy],
                mode="markers",
                marker=dict(
                    size=52,
                    color=s_info["color"],
                    opacity=0.14,
                    line=dict(width=1, color=s_info["color"])
                ),
                showlegend=False,
                hoverinfo="skip"
            ))

            # Center centroid point
            fig.add_trace(go.Scatter(
                x=[cx],
                y=[cy],
                mode="markers+text",
                name=f"C{i}: {s_info['title'].split('/')[0].strip()}",
                text=[f"C{i}"],
                textposition="middle center",
                textfont=dict(color="white", size=10, family="sans-serif"),
                marker=dict(
                    size=22,
                    color=s_info["color"],
                    line=dict(width=1.5, color="white")
                ),
                hovertemplate=(
                    f"<b>Cluster {i} — {s_info['title']}</b><br>"
                    f"Centroid Income: ${cx:,.2f}<br>"
                    f"Centroid Spending: {cy:.2f}<extra></extra>"
                )
            ))

        # Plot Queried Customer
        fig.add_trace(go.Scatter(
            x=[annual_income],
            y=[spending_score],
            mode="markers",
            name=f"Target ({customer_id})",
            marker=dict(
                size=16,
                color="#EF4444",
                symbol="diamond",
                line=dict(width=2, color="white")
            ),
            hovertemplate=(
                f"<b>{customer_id}</b><br>"
                f"Annual Income: ${annual_income:,.0f}<br>"
                f"Spending Score: {spending_score}<br>"
                f"Assigned: {seg['code']}<extra></extra>"
            )
        ))

        fig.update_layout(
            title=dict(
                text="Cluster Spatial Map (Annual Income vs. Spending Score)",
                font=dict(size=15),
                x=0,
                y=0.96
            ),
            xaxis=dict(
                title="Annual Income (USD)",
                range=[10000, 210000],
                tickprefix="$",
                gridcolor="rgba(128,128,128,0.18)",
                zeroline=False
            ),
            yaxis=dict(
                title="Spending Score (1 - 100)",
                range=[0, 105],
                gridcolor="rgba(128,128,128,0.18)",
                zeroline=False
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
                font=dict(size=11)
            ),
            margin=dict(l=10, r=10, t=80, b=10),
            height=430,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(128,128,128,0.03)"
        )

        st.plotly_chart(fig)

    with col_info:
        st.markdown(f"""
        <div class="detail-panel">
            <div class="section-kicker">{seg['tag']}</div>
            <div class="segment-heading" style="color: {seg['color']};">{seg['code']} — {seg['title']}</div>
            <p style="font-size: 0.92rem; line-height: 1.55; margin-bottom: 0.75rem;">
                <strong>Behavioral Profile:</strong><br>{seg['behavior']}
            </p>
            <p style="font-size: 0.88rem; opacity: 0.85; margin-bottom: 0;">
                <strong>Primary Tracking Metric:</strong> {seg['kpi']}
            </p>
            <div class="action-box">
                <strong>Recommended Marketing Action</strong><br>
                {seg['strategy']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Proximity breakdown
        st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)
        prox_df = pd.DataFrame({
            "Cluster": [f"Cluster {i} ({SEGMENTS[i]['title'].split('/')[0].strip()})" for i in range(5)],
            "Distance": [round(float(d), 4) for d in distances]
        }).sort_values("Distance")
        st.dataframe(prox_df, hide_index=True)

with tab_batch:
    st.subheader("Batch Customer Segmentation")
    st.write("Upload a CSV file containing `Annual Income` and `Spending Score` columns to classify multiple customers at once.")

    uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        if {"Annual Income", "Spending Score"}.issubset(batch_df.columns):
            clean_batch = batch_df.dropna(subset=["Annual Income", "Spending Score"]).copy()
            scaled_batch = scaler.transform(clean_batch[["Annual Income", "Spending Score"]])
            preds = model.predict(scaled_batch)
            clean_batch["Cluster"] = preds
            clean_batch["Segment_Name"] = [SEGMENTS[c]["title"] for c in preds]
            clean_batch["Recommended_Action"] = [SEGMENTS[c]["strategy"] for c in preds]

            st.dataframe(clean_batch.head(25), hide_index=True)
            csv_out = clean_batch.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Segmented CSV",
                data=csv_out,
                file_name="segmented_customers_output.csv",
                mime="text/csv"
            )
        else:
            st.error("CSV must contain 'Annual Income' and 'Spending Score' columns.")

with tab_ref:
    st.subheader("Trained Model Centroid Reference (K = 5)")
    ref_rows = []
    for i in range(5):
        ref_rows.append({
            "Cluster ID": f"Cluster {i}",
            "Segment Classification": SEGMENTS[i]["title"],
            "Profile Tag": SEGMENTS[i]["tag"],
            "Centroid Income ($)": f"${centroids_orig[i, 0]:,.2f}",
            "Centroid Spending Score": round(float(centroids_orig[i, 1]), 2),
            "Primary KPI": SEGMENTS[i]["kpi"]
        })
    st.dataframe(pd.DataFrame(ref_rows), hide_index=True)
