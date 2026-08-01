"""
Exploratory Data Analysis for the Online Retail II dataset.

Usage:
    python -m src.eda
"""

import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "online_retail_II.xlsx"
OUTPUT_PATH = PROJECT_ROOT / "notebooks" / "eda_summary.txt"


def load_data(path: Path) -> pd.DataFrame:
    """Load both sheets of the Online Retail II workbook and combine them."""
    print(f"Loading data from {path} …")
    sheet1 = pd.read_excel(path, sheet_name="Year 2009-2010", engine="openpyxl")
    sheet2 = pd.read_excel(path, sheet_name="Year 2010-2011", engine="openpyxl")
    df = pd.concat([sheet1, sheet2], ignore_index=True)
    print(f"Loaded {len(sheet1):,} + {len(sheet2):,} = {len(df):,} rows\n")
    return df


# ──────────────────────────────────────────────
# Analysis helpers
# ──────────────────────────────────────────────
def basic_info(df: pd.DataFrame) -> str:
    """Shape, dtypes, and percent missing per column."""
    buf = io.StringIO()
    buf.write("=" * 60 + "\n")
    buf.write("1. BASIC INFO\n")
    buf.write("=" * 60 + "\n")
    buf.write(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns\n\n")

    buf.write("Column dtypes:\n")
    for col in df.columns:
        buf.write(f"  {col:<20s} {str(df[col].dtype)}\n")

    buf.write("\nMissing values (%):\n")
    missing_pct = df.isnull().mean() * 100
    for col, pct in missing_pct.items():
        bar = "█" * int(pct // 2)
        buf.write(f"  {col:<20s} {pct:6.2f}%  {bar}\n")

    return buf.getvalue()


def cancellation_stats(df: pd.DataFrame) -> str:
    """Count and % of invoices starting with 'C' (cancellations)."""
    buf = io.StringIO()
    buf.write("\n" + "=" * 60 + "\n")
    buf.write("2. CANCELLATIONS (Invoice starts with 'C')\n")
    buf.write("=" * 60 + "\n")

    invoice_col = "Invoice" if "Invoice" in df.columns else "InvoiceNo"
    is_cancel = df[invoice_col].astype(str).str.startswith("C")
    n_cancel = is_cancel.sum()
    pct_cancel = n_cancel / len(df) * 100

    buf.write(f"  Cancellation rows : {n_cancel:,}\n")
    buf.write(f"  Total rows        : {len(df):,}\n")
    buf.write(f"  Percentage        : {pct_cancel:.2f}%\n")

    return buf.getvalue()


def missing_customer_stats(df: pd.DataFrame) -> str:
    """Count and % of rows with a missing Customer ID."""
    buf = io.StringIO()
    buf.write("\n" + "=" * 60 + "\n")
    buf.write("3. MISSING CUSTOMER ID\n")
    buf.write("=" * 60 + "\n")

    cust_col = "Customer ID" if "Customer ID" in df.columns else "CustomerID"
    n_missing = df[cust_col].isnull().sum()
    pct_missing = n_missing / len(df) * 100

    buf.write(f"  Missing rows : {n_missing:,}\n")
    buf.write(f"  Total rows   : {len(df):,}\n")
    buf.write(f"  Percentage   : {pct_missing:.2f}%\n")

    return buf.getvalue()


def negative_quantity_stats(df: pd.DataFrame) -> str:
    """Count of rows with negative Quantity."""
    buf = io.StringIO()
    buf.write("\n" + "=" * 60 + "\n")
    buf.write("4. NEGATIVE QUANTITY ROWS\n")
    buf.write("=" * 60 + "\n")

    n_neg = (df["Quantity"] < 0).sum()
    pct_neg = n_neg / len(df) * 100

    buf.write(f"  Negative‑quantity rows : {n_neg:,}\n")
    buf.write(f"  Total rows             : {len(df):,}\n")
    buf.write(f"  Percentage             : {pct_neg:.2f}%\n")

    return buf.getvalue()


def inter_purchase_distribution(df: pd.DataFrame) -> str:
    """
    Distribution of days between consecutive purchases per customer.

    This helps choose an inactivity threshold for churn labelling.
    """
    buf = io.StringIO()
    buf.write("\n" + "=" * 60 + "\n")
    buf.write("5. DAYS BETWEEN PURCHASES (per customer)\n")
    buf.write("=" * 60 + "\n")

    cust_col = "Customer ID" if "Customer ID" in df.columns else "CustomerID"
    date_col = "InvoiceDate"

    # Work only with rows that have a customer ID and a valid date
    subset = df.dropna(subset=[cust_col, date_col]).copy()
    subset[date_col] = pd.to_datetime(subset[date_col])

    # Keep unique purchase dates per customer (one entry per day)
    purchase_dates = (
        subset.groupby(cust_col)[date_col]
        .apply(lambda s: s.dt.date.unique())
    )

    all_gaps: list[int] = []
    for dates in purchase_dates:
        if len(dates) < 2:
            continue
        sorted_dates = np.sort(dates)
        gaps = np.diff(sorted_dates)
        all_gaps.extend(g.days for g in gaps)

    if not all_gaps:
        buf.write("  Not enough repeat‑purchase data to compute gaps.\n")
        return buf.getvalue()

    gaps_series = pd.Series(all_gaps)

    buf.write(f"  Total inter‑purchase gaps analysed: {len(gaps_series):,}\n\n")
    buf.write("  Percentile distribution (days):\n")
    for p in [10, 25, 50, 75, 90, 95, 99]:
        val = gaps_series.quantile(p / 100)
        buf.write(f"    P{p:<3d}: {val:>7.1f} days\n")

    buf.write(f"\n  Mean  : {gaps_series.mean():.1f} days\n")
    buf.write(f"  Median: {gaps_series.median():.1f} days\n")
    buf.write(f"  Std   : {gaps_series.std():.1f} days\n")
    buf.write(f"  Min   : {gaps_series.min()} days\n")
    buf.write(f"  Max   : {gaps_series.max()} days\n")

    buf.write("\n  Suggested inactivity thresholds to explore:\n")
    buf.write(f"    Conservative (P90) : {gaps_series.quantile(0.90):.0f} days\n")
    buf.write(f"    Moderate     (P75) : {gaps_series.quantile(0.75):.0f} days\n")
    buf.write(f"    Aggressive   (P50) : {gaps_series.quantile(0.50):.0f} days\n")

    return buf.getvalue()


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main() -> None:
    if not DATA_PATH.exists():
        print(
            f"ERROR: Dataset not found at {DATA_PATH}\n"
            "Download 'Online Retail II' from the UCI ML Repository and place\n"
            "the .xlsx file at data/online_retail_II.xlsx"
        )
        sys.exit(1)

    df = load_data(DATA_PATH)

    sections = [
        basic_info(df),
        cancellation_stats(df),
        missing_customer_stats(df),
        negative_quantity_stats(df),
        inter_purchase_distribution(df),
    ]

    full_report = "\n".join(sections)

    # Print to stdout
    print(full_report)

    # Save to file
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(full_report, encoding="utf-8")
    print(f"\n✅ Summary saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
