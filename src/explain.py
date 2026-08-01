"""
SHAP-based Model Explainability for Customer Churn Predictions.

Provides:
    • Global feature importance summary plot  → notebooks/shap_summary.png
    • Per-customer plain-English explanations  via get_customer_explanation()

Usage (standalone):
    python -m src.explain                          # global summary only
    python -m src.explain --customer-id 12345      # + single customer explanation
    python -m src.explain --customer-id 12345 17850  # multiple customers
"""

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = PROJECT_ROOT / "data" / "customer_features.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
SHAP_PLOT_PATH = PROJECT_ROOT / "notebooks" / "shap_summary.png"

# Same feature list used during training (must stay in sync with train_model.py)
#
# Since we use a temporal split, recency_days is now a valid feature
# computed from the snapshot date, completely free of target leakage.
NUMERIC_FEATURES = [
    "recency_days",
    "frequency",
    "monetary_total",
    "monetary_avg_order",
    "avg_basket_size",
    "n_unique_stockcodes",
    "return_rate",
    "spend_trend",
]

# Human-readable aliases for feature names in plain-English explanations
FEATURE_LABELS = {
    "recency_days": "days since last purchase",
    "frequency": "purchase frequency",
    "monetary_total": "total lifetime spend",
    "monetary_avg_order": "average order value",
    "avg_basket_size": "average basket size",
    "n_unique_stockcodes": "product variety",
    "return_rate": "return/cancellation rate",
    "spend_trend": "spending trend (recent vs prior)",
    "trend_down": "declining spend trend",
    "trend_inactive": "inactive spending pattern",
    "trend_stable": "stable spend trend",
    "trend_up": "growing spend trend",
}


# ──────────────────────────────────────────────
# Data preparation (mirrors train_model.py)
# ──────────────────────────────────────────────
def _load_and_prepare(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load customer features and return (X, full_df).

    Returns both the model-ready feature matrix X and the full dataframe
    (so we can look up customer metadata for explanations).
    """
    df = pd.read_csv(path)

    cust_col = "Customer ID" if "Customer ID" in df.columns else "CustomerID"

    # One-hot encode spend_trend_label (same as training)
    trend_dummies = pd.get_dummies(
        df["spend_trend_label"], prefix="trend", dtype=int
    )

    X = pd.concat([df[NUMERIC_FEATURES], trend_dummies], axis=1)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Attach customer ID as index for easy lookup
    X.index = df[cust_col].values

    return X, df


def _load_model(path: Path):
    """Load the persisted model (Pipeline or XGBClassifier)."""
    model = joblib.load(path)
    return model


def _get_raw_model(model):
    """
    Extract the underlying estimator from a sklearn Pipeline or return
    the model directly if it's already an XGBClassifier.
    """
    if hasattr(model, "named_steps"):
        # It's a Pipeline — get the classifier step
        return model.named_steps.get("clf", model)
    return model


# ──────────────────────────────────────────────
# SHAP computation
# ──────────────────────────────────────────────
def compute_shap(model, X: pd.DataFrame) -> shap.Explanation:
    """
    Compute SHAP values using the appropriate explainer.

    Uses TreeExplainer for tree-based models (XGBoost) and
    falls back to KernelExplainer for linear models behind a Pipeline.
    """
    raw = _get_raw_model(model)

    if isinstance(raw, XGBClassifier):
        explainer = shap.TreeExplainer(raw)
        shap_values = explainer(X)
    else:
        # For Pipeline (scaler + logistic regression), transform first
        if hasattr(model, "named_steps") and "scaler" in model.named_steps:
            X_scaled = pd.DataFrame(
                model.named_steps["scaler"].transform(X),
                columns=X.columns,
                index=X.index,
            )
            explainer = shap.LinearExplainer(raw, X_scaled)
            shap_values = explainer(X_scaled)
        else:
            explainer = shap.Explainer(raw, X)
            shap_values = explainer(X)

    return shap_values


# ──────────────────────────────────────────────
# Global summary plot
# ──────────────────────────────────────────────
def save_summary_plot(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a SHAP beeswarm summary plot to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, show=False, plot_size=(10, 6))
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"✅ SHAP summary plot saved → {output_path}")


# ──────────────────────────────────────────────
# Per-customer explanation
# ──────────────────────────────────────────────
def get_customer_explanation(
    customer_id: int,
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    full_df: pd.DataFrame,
    model,
    top_n: int = 3,
) -> str:
    """
    Return a plain-English explanation of the top SHAP factors driving
    a customer's churn risk score.

    Parameters
    ----------
    customer_id : int
        The Customer ID to explain.
    shap_values : shap.Explanation
        Pre-computed SHAP values for all customers.
    X : pd.DataFrame
        Feature matrix (indexed by Customer ID).
    full_df : pd.DataFrame
        Full customer_features dataframe for metadata lookup.
    model : estimator
        The trained model (for predicted probability).
    top_n : int
        Number of top factors to surface (default 3).

    Returns
    -------
    str
        Human-readable explanation string.
    """
    cust_col = "Customer ID" if "Customer ID" in full_df.columns else "CustomerID"

    if customer_id not in X.index:
        return f"Customer {customer_id} not found in the dataset."

    # Locate the row position for this customer
    idx = list(X.index).index(customer_id)

    # Get SHAP values for this customer
    sv = shap_values[idx]
    feature_names = X.columns.tolist()
    customer_shap = list(zip(feature_names, sv.values, X.loc[customer_id]))

    # Sort by absolute SHAP value (biggest impact first)
    customer_shap.sort(key=lambda x: abs(x[1]), reverse=True)

    # Get prediction probability
    customer_row = X.loc[[customer_id]]
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(customer_row)[0, 1]
    else:
        prob = model.predict(customer_row)[0]

    # Customer metadata
    cust_row = full_df[full_df[cust_col] == customer_id].iloc[0]
    churn_label = int(cust_row.get("churn_label", -1))
    risk_level = "High" if prob >= 0.7 else ("Medium" if prob >= 0.4 else "Low")

    # Build explanation
    lines = []
    lines.append(f"Customer {customer_id} — {risk_level} risk (churn probability: {prob:.1%})")
    lines.append(f"  Actual label: {'Churned' if churn_label == 1 else 'Active'}")
    lines.append("")

    # Top factors
    factors = []
    for feat, shap_val, feat_val in customer_shap[:top_n]:
        label = FEATURE_LABELS.get(feat, feat)
        direction = "↑ increases" if shap_val > 0 else "↓ decreases"
        factors.append(f"    • {label} = {feat_val:.2f}  ({direction} risk, SHAP: {shap_val:+.4f})")

    risk_word = "High" if prob >= 0.5 else "Low"
    driver_summaries = []
    for feat, shap_val, feat_val in customer_shap[:top_n]:
        label = FEATURE_LABELS.get(feat, feat)
        if shap_val > 0:
            driver_summaries.append(f"{feat_val:.0f} {label}")
        else:
            driver_summaries.append(f"low {label} ({feat_val:.2f})")

    lines.append(f"  {risk_word} risk mainly due to: {', '.join(driver_summaries)}")
    lines.append("")
    lines.append("  Top contributing factors:")
    lines.extend(factors)

    return "\n".join(lines)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SHAP explainability for churn model.")
    parser.add_argument(
        "--customer-id",
        type=int,
        nargs="*",
        default=None,
        help="One or more Customer IDs to explain. Omit for global summary only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    for p, label in [(MODEL_PATH, "model"), (FEATURES_PATH, "features")]:
        if not p.exists():
            print(f"ERROR: {label} not found at {p}")
            sys.exit(1)

    model = _load_model(MODEL_PATH)
    X, full_df = _load_and_prepare(FEATURES_PATH)

    print(f"Loaded model from {MODEL_PATH.name}")
    print(f"Loaded {len(X):,} customers\n")

    # Compute SHAP values
    print("Computing SHAP values (this may take a moment) …")
    shap_values = compute_shap(model, X)

    # Save global summary plot
    save_summary_plot(shap_values, X, SHAP_PLOT_PATH)

    # Per-customer explanations
    if args.customer_id:
        print()
        for cid in args.customer_id:
            explanation = get_customer_explanation(
                cid, shap_values, X, full_df, model
            )
            print(explanation)
            print()
    else:
        # Show a few example customers (first active, first churned)
        cust_col = "Customer ID" if "Customer ID" in full_df.columns else "CustomerID"
        active_id = full_df[full_df["churn_label"] == 0][cust_col].iloc[0]
        churned_id = full_df[full_df["churn_label"] == 1][cust_col].iloc[0]

        print("\n── Example Explanations ──\n")
        for cid in [active_id, churned_id]:
            explanation = get_customer_explanation(
                int(cid), shap_values, X, full_df, model
            )
            print(explanation)
            print()


if __name__ == "__main__":
    main()
