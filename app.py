"""
Customer Retention Risk Dashboard — Streamlit Application.

Displays churn risk scores, SHAP-based explanations, and portfolio-level
risk distribution for every customer in the dataset.

Usage:
    streamlit run app.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from xgboost import XGBClassifier

# Add project root to path so we can import src modules
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.explain import (
    FEATURE_LABELS,
    NUMERIC_FEATURES,
    _get_raw_model,
    _load_and_prepare,
    _load_model,
    compute_shap,
    get_customer_explanation,
)

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
FEATURES_PATH = PROJECT_ROOT / "data" / "customer_features.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"


# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Retention Risk",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
        color: #e0e0e0;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 16px 20px;
        backdrop-filter: blur(10px);
    }
    div[data-testid="stMetric"] label {
        color: #a0a0c0 !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 700 !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.95) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stFileUploader label {
        color: #c0c0e0 !important;
    }

    /* Headers */
    h1, h2, h3 {
        color: #ffffff !important;
    }

    /* Risk badge */
    .risk-badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1rem;
        letter-spacing: 0.5px;
    }
    .risk-high {
        background: linear-gradient(135deg, #ff416c, #ff4b2b);
        color: #fff;
    }
    .risk-medium {
        background: linear-gradient(135deg, #f7971e, #ffd200);
        color: #1a1a2e;
    }
    .risk-low {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        color: #1a1a2e;
    }

    /* Explanation box */
    .explanation-box {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px 24px;
        margin: 12px 0;
        font-family: 'Inter', sans-serif;
        line-height: 1.7;
    }
    .explanation-box .factor {
        margin: 8px 0;
        padding: 8px 14px;
        background: rgba(255, 255, 255, 0.03);
        border-left: 3px solid;
        border-radius: 0 8px 8px 0;
    }
    .factor-positive { border-left-color: #ff416c; }
    .factor-negative { border-left-color: #38ef7d; }

    /* Data table tweaks */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }

    /* Divider */
    hr {
        border-color: rgba(255,255,255,0.08) !important;
    }
</style>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Caching
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model …")
def load_model():
    return _load_model(MODEL_PATH)


@st.cache_data(show_spinner="Loading customer data …")
def load_features(path: str):
    return _load_and_prepare(Path(path))


@st.cache_data(show_spinner="Computing SHAP values …")
def cached_shap(_model, X: pd.DataFrame):
    """
    SHAP values for the whole feature matrix, cached on X's contents.

    `_model` is underscore-prefixed so Streamlit skips hashing it; the cache
    key is the feature matrix itself, which is what actually varies between
    the default dataset and an upload.
    """
    return compute_shap(_model, X)


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def _cust_col(df: pd.DataFrame) -> str:
    return "Customer ID" if "Customer ID" in df.columns else "CustomerID"


def align_to_model(X: pd.DataFrame, model) -> pd.DataFrame:
    """
    Reorder / pad X to exactly the feature set the model was trained on.

    One-hot encoding only emits categories present in the data, so a subset
    of customers (or an uploaded file) can be missing `trend_*` columns
    entirely.  Absent columns are filled with 0 — the correct value for a
    one-hot indicator — and extra columns are dropped.
    """
    expected = getattr(model, "feature_names_in_", None)
    if expected is None:
        expected = getattr(_get_raw_model(model), "feature_names_in_", None)
    if expected is None:
        return X

    aligned = X.reindex(columns=list(expected), fill_value=0)
    aligned.index = X.index
    return aligned


def risk_tier(prob: float) -> str:
    if prob >= 0.7:
        return "High"
    elif prob >= 0.4:
        return "Medium"
    return "Low"


def risk_badge_html(tier: str) -> str:
    css_class = f"risk-{tier.lower()}"
    return f'<span class="risk-badge {css_class}">{tier} Risk</span>'


def get_probabilities(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def build_shap_waterfall_fig(shap_values, idx: int, feature_names: list):
    """Build a Plotly horizontal bar chart mimicking a SHAP waterfall."""
    sv = shap_values[idx]
    pairs = sorted(
        zip(feature_names, sv.values),
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:8]  # top 8

    names = [FEATURE_LABELS.get(n, n) for n, _ in pairs]
    vals = [v for _, v in pairs]
    colors = ["#ff416c" if v > 0 else "#38ef7d" for v in vals]

    fig = go.Figure(go.Bar(
        x=vals,
        y=names,
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.4f}" for v in vals],
        textposition="outside",
        textfont=dict(color="#c0c0e0", size=12),
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=320,
        margin=dict(l=10, r=40, t=30, b=10),
        xaxis_title="SHAP Value (impact on churn probability)",
        yaxis=dict(autorange="reversed"),
        font=dict(family="Inter", color="#c0c0e0"),
    )
    return fig


# ──────────────────────────────────────────────
# Main App
# ──────────────────────────────────────────────
def main():
    # ── Validate files exist ──
    if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
        st.error(
            "⚠️ Required files not found. Please run the pipeline first:\n\n"
            "```bash\n"
            "python -m src.clean_data\n"
            "python -m src.features\n"
            "python -m src.train_model\n"
            "```"
        )
        return

    # ── Load data & model ──
    model = load_model()
    X_default, full_df_default = load_features(str(FEATURES_PATH))

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("## 🛡️ Navigation")
        st.markdown("---")

        # File upload option
        uploaded = st.file_uploader(
            "Upload a custom CSV",
            type=["csv"],
            help="Upload a CSV with the same columns as customer_features.csv to score new customers.",
        )

        if uploaded is not None:
            try:
                custom_df = pd.read_csv(uploaded)
                X, full_df = _load_and_prepare_from_df(custom_df)
                # Fail here, in the guarded block, rather than inside predict()
                X = align_to_model(X, model)
                st.success(f"Loaded {len(X):,} customers from upload")
                data_source = "upload"
            except Exception as e:
                st.error(f"Error loading file: {e}")
                X, full_df = X_default, full_df_default
                data_source = "default"
        else:
            X, full_df = X_default, full_df_default
            data_source = "default"

        X = align_to_model(X, model)
        cust_col = _cust_col(full_df)

        st.markdown("---")

        # Customer selector
        customer_ids = sorted(full_df[cust_col].unique().tolist())
        selected_customer = st.selectbox(
            "Select Customer ID",
            options=customer_ids,
            index=0,
            help="Choose a customer to view their detailed risk profile.",
        )

        st.markdown("---")
        st.caption(f"📊 {len(customer_ids):,} customers loaded")
        st.caption(f"📦 Source: {'Uploaded file' if data_source == 'upload' else 'customer_features.csv'}")

    # ── Compute probabilities ──
    probs = get_probabilities(model, X)
    full_df = full_df.copy()
    full_df["risk_score"] = probs
    full_df["risk_tier"] = [risk_tier(p) for p in probs]

    # ── Compute SHAP (cached: recomputing on every widget rerun is the
    #    dashboard's main latency source) ──
    shap_values = cached_shap(model, X)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  HEADER
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    st.markdown("# 🛡️ Customer Retention Risk Dashboard")
    st.markdown("Real-time churn risk scoring with SHAP-powered explanations")
    st.markdown("---")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  PORTFOLIO SUMMARY
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    n_total = len(full_df)
    n_high = (full_df["risk_tier"] == "High").sum()
    n_med = (full_df["risk_tier"] == "Medium").sum()
    n_low = (full_df["risk_tier"] == "Low").sum()
    avg_risk = probs.mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{n_total:,}")
    col2.metric("🔴 High Risk", f"{n_high:,}", f"{n_high/n_total:.1%}")
    col3.metric("🟡 Medium Risk", f"{n_med:,}", f"{n_med/n_total:.1%}")
    col4.metric("🟢 Low Risk", f"{n_low:,}", f"{n_low/n_total:.1%}")

    st.markdown("")

    # ── Summary charts ──
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("#### Risk Score Distribution")
        fig_hist = px.histogram(
            full_df,
            x="risk_score",
            nbins=40,
            color_discrete_sequence=["#7c5cfc"],
            labels={"risk_score": "Churn Probability"},
        )
        fig_hist.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=20, r=20, t=10, b=40),
            font=dict(family="Inter", color="#c0c0e0"),
            showlegend=False,
            yaxis_title="Customers",
        )
        st.plotly_chart(fig_hist, width="stretch")

    with chart_col2:
        st.markdown("#### Risk Tier Breakdown")
        tier_counts = full_df["risk_tier"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
        fig_pie = go.Figure(go.Pie(
            labels=tier_counts.index,
            values=tier_counts.values,
            marker=dict(colors=["#ff416c", "#ffd200", "#38ef7d"]),
            hole=0.55,
            textinfo="label+percent",
            textfont=dict(size=13, color="#ffffff"),
        ))
        fig_pie.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=20, r=20, t=10, b=10),
            font=dict(family="Inter", color="#c0c0e0"),
            showlegend=False,
            annotations=[dict(
                text=f"{n_high/n_total:.0%}<br><span style='font-size:11px;color:#a0a0c0'>at risk</span>",
                x=0.5, y=0.5, font=dict(size=24, color="#ff416c"), showarrow=False,
            )],
        )
        st.plotly_chart(fig_pie, width="stretch")

    st.markdown("---")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  INDIVIDUAL CUSTOMER PROFILE
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    st.markdown(f"## 🔍 Customer Profile — `{selected_customer}`")

    cust_mask = full_df[cust_col] == selected_customer
    if not cust_mask.any():
        st.warning(f"Customer {selected_customer} not found.")
        return

    cust_row = full_df[cust_mask].iloc[0]
    cust_prob = cust_row["risk_score"]
    cust_tier = cust_row["risk_tier"]

    # Risk badge + score
    prof_col1, prof_col2 = st.columns([1, 2])
    with prof_col1:
        st.markdown(risk_badge_html(cust_tier), unsafe_allow_html=True)
        st.markdown(f"### Churn Probability: **{cust_prob:.1%}**")

    with prof_col2:
        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=cust_prob * 100,
            number=dict(suffix="%", font=dict(color="#ffffff", size=36)),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor="#555"),
                bar=dict(color="#7c5cfc"),
                bgcolor="rgba(255,255,255,0.03)",
                borderwidth=0,
                steps=[
                    dict(range=[0, 40], color="rgba(56, 239, 125, 0.15)"),
                    dict(range=[40, 70], color="rgba(255, 210, 0, 0.15)"),
                    dict(range=[70, 100], color="rgba(255, 65, 108, 0.15)"),
                ],
                threshold=dict(
                    line=dict(color="#ffffff", width=2),
                    thickness=0.8,
                    value=cust_prob * 100,
                ),
            ),
        ))
        fig_gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=200,
            margin=dict(l=30, r=30, t=30, b=10),
            font=dict(family="Inter", color="#c0c0e0"),
        )
        st.plotly_chart(fig_gauge, width="stretch")

    st.markdown("")

    # ── Customer metrics ──
    st.markdown("#### Key Metrics")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Recency", f"{cust_row.get('recency_days', 'N/A')} days")
    m2.metric("Frequency", f"{cust_row.get('frequency', 'N/A')} orders")
    m3.metric("Total Spend", f"£{cust_row.get('monetary_total', 0):,.2f}")
    m4.metric("Avg Order", f"£{cust_row.get('monetary_avg_order', 0):,.2f}")
    m5.metric("Return Rate", f"{cust_row.get('return_rate', 0):.1%}")

    st.markdown("")

    # ── SHAP explanation ──
    st.markdown("#### 🧠 Risk Explanation (SHAP)")

    # Get SHAP data for this customer
    idx = list(X.index).index(selected_customer)
    feature_names = X.columns.tolist()
    sv = shap_values[idx]
    top_factors = sorted(
        zip(feature_names, sv.values, X.loc[selected_customer]),
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:5]

    # Plain-English one-liner summary
    driver_parts = []
    for feat, shap_val, feat_val in top_factors[:3]:
        label = FEATURE_LABELS.get(feat, feat)
        if shap_val > 0:
            driver_parts.append(f"{feat_val:.0f} {label}")
        else:
            driver_parts.append(f"low {label} ({feat_val:.2f})")

    summary_line = f"**{cust_tier} risk** mainly due to: {', '.join(driver_parts)}"

    # Display summary in a colored callout based on risk tier
    if cust_tier == "High":
        st.error(summary_line)
    elif cust_tier == "Medium":
        st.warning(summary_line)
    else:
        st.success(summary_line)

    # Display individual factors
    st.markdown("**Top contributing factors:**")
    for feat, shap_val, feat_val in top_factors:
        label = FEATURE_LABELS.get(feat, feat)
        direction = "↑ Increases risk" if shap_val > 0 else "↓ Decreases risk"
        icon = "🔺" if shap_val > 0 else "🔽"

        f_col1, f_col2, f_col3 = st.columns([3, 2, 2])
        with f_col1:
            st.markdown(f"{icon} **{label}** = `{feat_val:.2f}`")
        with f_col2:
            st.markdown(f"{direction}")
        with f_col3:
            color = "🔴" if shap_val > 0 else "🟢"
            st.markdown(f"{color} SHAP: `{shap_val:+.4f}`")

    st.markdown("")

    # ── SHAP waterfall chart ──
    st.markdown("#### 📊 SHAP Impact Chart")
    fig_shap = build_shap_waterfall_fig(shap_values, idx, feature_names)
    st.plotly_chart(fig_shap, width="stretch")

    st.markdown("---")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #  FULL CUSTOMER TABLE
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    st.markdown("## 📋 All Customers")

    display_cols = [
        cust_col, "risk_score", "risk_tier", "recency_days", "frequency",
        "monetary_total", "monetary_avg_order", "return_rate", "spend_trend",
    ]
    display_df = full_df[[c for c in display_cols if c in full_df.columns]].copy()
    display_df["risk_score"] = display_df["risk_score"].round(4)

    # Filter controls
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        tier_filter = st.multiselect(
            "Filter by risk tier",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )
    with filter_col2:
        sort_by = st.selectbox(
            "Sort by",
            options=["risk_score", "recency_days", "frequency", "monetary_total"],
            index=0,
        )

    filtered = display_df[display_df["risk_tier"].isin(tier_filter)]
    filtered = filtered.sort_values(sort_by, ascending=False)

    st.dataframe(
        filtered,
        width="stretch",
        height=400,
        column_config={
            "risk_score": st.column_config.ProgressColumn(
                "Risk Score", min_value=0, max_value=1, format="%.2f"
            ),
        },
    )

    st.caption(f"Showing {len(filtered):,} of {n_total:,} customers")


def _load_and_prepare_from_df(df: pd.DataFrame):
    """
    Prepare X, full_df from an uploaded dataframe (same logic as file-based).

    Raises ValueError with an actionable message if the upload is missing
    columns the model needs, so the caller can surface it instead of failing
    later inside predict().
    """
    if "Customer ID" not in df.columns and "CustomerID" not in df.columns:
        raise ValueError("CSV must contain a 'Customer ID' (or 'CustomerID') column.")

    missing = [c for c in NUMERIC_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(missing)}")

    if "spend_trend_label" in df.columns:
        trend_dummies = pd.get_dummies(
            df["spend_trend_label"], prefix="trend", dtype=int
        )
        X = pd.concat([df[NUMERIC_FEATURES], trend_dummies], axis=1)
    else:
        # No trend label supplied — align_to_model fills the trend_* dummies with 0.
        X = df[NUMERIC_FEATURES].copy()

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    X.index = df[_cust_col(df)].values

    return X, df


if __name__ == "__main__":
    main()
