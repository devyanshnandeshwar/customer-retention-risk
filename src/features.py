"""
Customer-Level Feature Engineering for Retention / Churn Modelling.

Builds an RFM + behavioural feature table from cleaned purchase and return
data, with a configurable snapshot date and inactivity threshold.

Features produced:
───────────────────────────────────────────────────────────────────────
RFM
  • recency_days          – days since customer's last purchase (from snapshot)
  • frequency             – number of distinct invoices
  • monetary_total        – lifetime spend (Price × Quantity)
  • monetary_avg_order    – average order value (monetary_total / frequency)

Behavioural
  • avg_basket_size       – mean items per invoice
  • n_unique_stockcodes   – number of distinct products purchased
  • return_rate           – proportion of purchases that were later cancelled
                            (matched via returns.csv)
  • spend_trend           – ratio of spend in the last 3 months vs the prior
                            3 months (>1 = growing, <1 = declining)
  • spend_trend_label     – categorical: 'up', 'down', or 'stable'

Target
  • churn_label           – 1 if recency_days > inactivity_threshold_days, else 0

Usage:
    # Default: snapshot = max invoice date, threshold = 90 days
    python -m src.features

    # Custom snapshot and threshold
    python -m src.features --snapshot 2011-12-01 --threshold 60

Outputs:
    data/customer_features.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PURCHASES_PATH = DATA_DIR / "cleaned_purchases.csv"
RETURNS_PATH = DATA_DIR / "returns.csv"
OUTPUT_PATH = DATA_DIR / "customer_features.csv"


# ──────────────────────────────────────────────
# Loaders
# ──────────────────────────────────────────────
def _col(df: pd.DataFrame, preferred: str, fallback: str) -> str:
    """Return whichever column name exists in the dataframe."""
    return preferred if preferred in df.columns else fallback


def load_purchases(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["InvoiceDate"])
    print(f"Loaded purchases: {len(df):,} rows, {df[_col(df, 'Customer ID', 'CustomerID')].nunique():,} customers")
    return df


def load_returns(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["InvoiceDate"])
    print(f"Loaded returns:   {len(df):,} rows")
    return df


# ──────────────────────────────────────────────
# Feature builders
# ──────────────────────────────────────────────
def build_rfm(df: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """
    Recency, Frequency, Monetary features per customer.

    • recency_days      : (snapshot − last purchase date).days
    • frequency         : count of distinct invoices
    • monetary_total    : sum(Price × Quantity)
    • monetary_avg_order: monetary_total / frequency
    """
    cust = _col(df, "Customer ID", "CustomerID")
    inv = _col(df, "Invoice", "InvoiceNo")

    df = df.copy()
    df["_line_total"] = df["Price"] * df["Quantity"]

    agg = df.groupby(cust).agg(
        last_purchase=("InvoiceDate", "max"),
        frequency=(inv, "nunique"),
        monetary_total=("_line_total", "sum"),
    )

    agg["recency_days"] = (snapshot - agg["last_purchase"]).dt.days
    agg["monetary_avg_order"] = agg["monetary_total"] / agg["frequency"]

    agg = agg.drop(columns=["last_purchase"])
    agg = agg[["recency_days", "frequency", "monetary_total", "monetary_avg_order"]]

    print(f"  ✓ RFM features built ({len(agg):,} customers)")
    return agg


def build_basket_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basket-level behavioural features.

    • avg_basket_size     : mean number of line items per invoice
    • n_unique_stockcodes : count of distinct StockCodes the customer bought
    """
    cust = _col(df, "Customer ID", "CustomerID")
    inv = _col(df, "Invoice", "InvoiceNo")

    # Items per invoice per customer
    basket = df.groupby([cust, inv])["Quantity"].sum().reset_index()
    avg_basket = basket.groupby(cust)["Quantity"].mean().rename("avg_basket_size")

    # Product breadth
    n_products = df.groupby(cust)["StockCode"].nunique().rename("n_unique_stockcodes")

    result = pd.concat([avg_basket, n_products], axis=1)
    print(f"  ✓ Basket features built")
    return result


def build_return_rate(
    purchases_df: pd.DataFrame, returns_df: pd.DataFrame
) -> pd.Series:
    """
    Return rate per customer.

    Defined as:  n_cancelled_invoices / n_purchase_invoices

    We match on Customer ID: for each customer we count how many distinct
    cancelled invoices appear in returns_df, divided by their total
    purchase invoices.  Customers with no returns get 0.
    """
    cust = _col(purchases_df, "Customer ID", "CustomerID")
    inv_p = _col(purchases_df, "Invoice", "InvoiceNo")
    inv_r = _col(returns_df, "Invoice", "InvoiceNo")

    purchase_counts = purchases_df.groupby(cust)[inv_p].nunique()

    if len(returns_df) == 0:
        return pd.Series(0.0, index=purchase_counts.index, name="return_rate")

    cust_r = _col(returns_df, "Customer ID", "CustomerID")
    return_counts = returns_df.groupby(cust_r)[inv_r].nunique()

    rate = (return_counts / purchase_counts).fillna(0.0).rename("return_rate")
    # Customers with purchases but no returns → 0
    rate = rate.reindex(purchase_counts.index, fill_value=0.0)

    print(f"  ✓ Return rate built (mean: {rate.mean():.4f})")
    return rate


def build_spend_trend(
    df: pd.DataFrame, snapshot: pd.Timestamp
) -> pd.DataFrame:
    """
    Spend trend: last 3 months vs prior 3 months (relative to snapshot).

    • spend_trend       : spend_recent / spend_prior  (np.nan if no prior spend)
    • spend_trend_label : 'up' if > 1.05, 'down' if < 0.95, else 'stable'

    A ratio > 1 means the customer is spending more recently — a positive
    retention signal.  A ratio < 1 suggests declining engagement.
    """
    cust = _col(df, "Customer ID", "CustomerID")

    df = df.copy()
    df["_line_total"] = df["Price"] * df["Quantity"]

    cutoff_recent = snapshot - pd.DateOffset(months=3)
    cutoff_prior = snapshot - pd.DateOffset(months=6)

    recent = df[df["InvoiceDate"] >= cutoff_recent]
    prior = df[(df["InvoiceDate"] >= cutoff_prior) & (df["InvoiceDate"] < cutoff_recent)]

    spend_recent = recent.groupby(cust)["_line_total"].sum().rename("_spend_recent")
    spend_prior = prior.groupby(cust)["_line_total"].sum().rename("_spend_prior")

    trend = pd.concat([spend_recent, spend_prior], axis=1).fillna(0.0)

    # Avoid division by zero: if prior spend is 0 but recent > 0 → treat as
    # strong upward; if both 0 → stable (NaN, filled later)
    trend["spend_trend"] = np.where(
        trend["_spend_prior"] > 0,
        trend["_spend_recent"] / trend["_spend_prior"],
        np.where(trend["_spend_recent"] > 0, 2.0, np.nan),  # 2.0 = "new/reactivated"
    )

    trend["spend_trend_label"] = np.select(
        [trend["spend_trend"] > 1.05, trend["spend_trend"] < 0.95],
        ["up", "down"],
        default="stable",
    )

    result = trend[["spend_trend", "spend_trend_label"]]
    print(f"  ✓ Spend trend built (up: {(trend['spend_trend_label']=='up').sum():,}, "
          f"down: {(trend['spend_trend_label']=='down').sum():,}, "
          f"stable: {(trend['spend_trend_label']=='stable').sum():,})")
    return result


def add_churn_label(
    features: pd.DataFrame, threshold: int
) -> pd.DataFrame:
    """
    Binary churn label.

    churn_label = 1 if recency_days > threshold, else 0.

    The threshold is user-configurable (default 90 days) and should be
    tuned based on the inter-purchase-gap distribution from the EDA
    (see notebooks/eda_summary.txt).
    """
    features = features.copy()
    features["churn_label"] = (features["recency_days"] > threshold).astype(int)

    n_churned = features["churn_label"].sum()
    n_total = len(features)
    print(f"  ✓ Churn label (threshold={threshold} days): "
          f"{n_churned:,} churned / {n_total:,} total ({n_churned/n_total*100:.1f}%)")
    return features


# ──────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────
def build_features(
    purchases_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    snapshot: pd.Timestamp,
) -> pd.DataFrame:
    """Assemble the full customer-level feature table."""
    print("\nBuilding features …")

    cust = _col(purchases_df, "Customer ID", "CustomerID")

    # ── Temporal Split ──
    feat_df = purchases_df[purchases_df["InvoiceDate"] < snapshot]
    label_df = purchases_df[purchases_df["InvoiceDate"] >= snapshot]
    feat_returns = returns_df[returns_df["InvoiceDate"] < snapshot]

    cust = _col(purchases_df, "Customer ID", "CustomerID")
    
    print(f"Feature window: up to {snapshot.date()} ({len(feat_df):,} purchases)")
    print(f"Label window  : {snapshot.date()} onwards ({len(label_df):,} purchases)")

    rfm = build_rfm(feat_df, snapshot)
    basket = build_basket_features(feat_df)
    return_rate = build_return_rate(feat_df, feat_returns)
    trend = build_spend_trend(feat_df, snapshot)

    # Merge all on customer index
    features = rfm.join(basket, how="left").join(return_rate, how="left").join(trend, how="left")

    # Fill NaN for customers with no trend data (only purchased outside the 6-month window)
    features["spend_trend"] = features["spend_trend"].fillna(0.0)
    features["spend_trend_label"] = features["spend_trend_label"].fillna("inactive")

    # ── Add Churn Label ──
    # 1 if the customer made ZERO purchases in the label window, else 0
    features = features.reset_index() # brings Customer ID as column
    active_in_label = label_df[cust].unique()
    features["churn_label"] = (~features[cust].isin(active_in_label)).astype(int)

    n_churned = features["churn_label"].sum()
    n_total = len(features)
    print(f"  ✓ Churn label (no purchases in label window): "
          f"{n_churned:,} churned / {n_total:,} total ({n_churned/n_total*100:.1f}%)")

    print(f"\nFinal feature table: {features.shape[0]:,} rows × {features.shape[1]} columns")
    return features


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build customer-level features for churn modelling."
    )
    parser.add_argument(
        "--snapshot",
        type=str,
        default=None,
        help="Reference date (YYYY-MM-DD). Defaults to 90 days before the max InvoiceDate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not PURCHASES_PATH.exists():
        print(f"ERROR: {PURCHASES_PATH} not found. Run `python -m src.clean_data` first.")
        sys.exit(1)

    purchases_df = load_purchases(PURCHASES_PATH)
    returns_df = load_returns(RETURNS_PATH) if RETURNS_PATH.exists() else pd.DataFrame()

    if args.snapshot:
        snapshot = pd.Timestamp(args.snapshot)
    else:
        # Default: leave 90 days for the label window
        snapshot = purchases_df["InvoiceDate"].max() - pd.Timedelta(days=90)
    
    print(f"Snapshot date: {snapshot.date()}")

    features = build_features(purchases_df, returns_df, snapshot)

    features.to_csv(OUTPUT_PATH, index=False)
    print(f"\n✅ Saved → {OUTPUT_PATH}")

    # Quick class balance summary
    print("\n── Churn Distribution ──")
    dist = features["churn_label"].value_counts().sort_index()
    for label, count in dist.items():
        tag = "Active" if label == 0 else "Churned"
        print(f"  {tag} ({label}): {count:,}  ({count/len(features)*100:.1f}%)")


if __name__ == "__main__":
    main()
