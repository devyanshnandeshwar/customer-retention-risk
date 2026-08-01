"""
Data Cleaning Pipeline for the Online Retail II dataset.

This script transforms the raw combined dataframe into two clean outputs:

    • data/cleaned_purchases.csv  — valid, positive-quantity purchase transactions
    • data/returns.csv            — cancellation / return transactions

Cleaning decisions (referenced in README):
───────────────────────────────────────────
1. DROP rows with missing Customer ID (22.77 % of data).
   Rationale: Every downstream task (RFM, churn labelling, modelling) is
   customer-centric.  Without a Customer ID we cannot attribute the
   transaction, so these rows provide zero modelling value.

2. SEPARATE cancellations (Invoice starting with 'C') into returns_df.
   Rationale: Cancellations are legitimate business events and useful as
   a feature (e.g. cancellation rate per customer), but they should not
   inflate purchase frequency or monetary totals.  We persist them in a
   dedicated file so feature engineering can join them back as needed.

3. REMOVE exact duplicate rows.
   Rationale: The raw dataset contains true duplicates (identical across
   every column) which would artificially inflate aggregation metrics.

4. REMOVE rows where Price <= 0.
   Rationale: Zero / negative prices indicate adjustments, bad-debt
   write-offs, or data-entry errors — not genuine revenue-generating
   transactions.

5. KEEP only Quantity > 0 in the purchases dataframe.
   Rationale: After separating cancellations, any remaining negative-
   quantity rows are anomalies (e.g. stock corrections) that do not
   represent real purchases.

Usage:
    python -m src.clean_data
"""

import sys
from pathlib import Path

import pandas as pd

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_PATH = DATA_DIR / "online_retail_II.xlsx"
CLEAN_PURCHASES_PATH = DATA_DIR / "cleaned_purchases.csv"
RETURNS_PATH = DATA_DIR / "returns.csv"


def load_raw(path: Path) -> pd.DataFrame:
    """Load and combine both sheets of the Online Retail II workbook."""
    print(f"Loading raw data from {path} …")
    sheet1 = pd.read_excel(path, sheet_name="Year 2009-2010", engine="openpyxl")
    sheet2 = pd.read_excel(path, sheet_name="Year 2010-2011", engine="openpyxl")
    df = pd.concat([sheet1, sheet2], ignore_index=True)
    print(f"  → Combined shape: {df.shape[0]:,} rows × {df.shape[1]} columns\n")
    return df


def _log_step(step: str, before: int, after: int) -> None:
    """Print a concise log line for a cleaning step."""
    dropped = before - after
    pct = dropped / before * 100 if before else 0
    print(f"  [{step}] {before:>10,} → {after:>10,}  (dropped {dropped:,}, {pct:.2f}%)")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply the full cleaning pipeline.

    Returns
    -------
    purchases_df : pd.DataFrame
        Clean, positive-quantity purchase transactions.
    returns_df : pd.DataFrame
        Cancellation / return transactions (Invoice starts with 'C').
    """
    invoice_col = "Invoice" if "Invoice" in df.columns else "InvoiceNo"
    cust_col = "Customer ID" if "Customer ID" in df.columns else "CustomerID"

    print("Cleaning pipeline:")
    n0 = len(df)

    # ── Step 1: Drop rows with missing Customer ID ─────────────
    df = df.dropna(subset=[cust_col]).copy()
    _log_step("Drop missing Customer ID", n0, len(df))

    # Cast Customer ID to int for cleanliness (was float due to NaNs)
    df[cust_col] = df[cust_col].astype(int)

    # ── Step 2: Separate cancellations ─────────────────────────
    is_cancellation = df[invoice_col].astype(str).str.startswith("C")
    returns_df = df[is_cancellation].copy()
    df = df[~is_cancellation].copy()
    print(f"  [Separate cancellations] {len(returns_df):,} cancellation rows extracted")
    _log_step("Keep non-cancellation rows", n0, len(df))

    # ── Step 3: Remove exact duplicates ────────────────────────
    n_before = len(df)
    df = df.drop_duplicates()
    _log_step("Remove exact duplicates", n_before, len(df))

    n_ret_before = len(returns_df)
    returns_df = returns_df.drop_duplicates()
    print(f"  [Dedup returns_df] {n_ret_before:,} → {len(returns_df):,}")

    # ── Step 4: Remove rows with Price <= 0 ────────────────────
    n_before = len(df)
    df = df[df["Price"] > 0]
    _log_step("Remove Price ≤ 0", n_before, len(df))

    # ── Step 5: Keep only Quantity > 0 ─────────────────────────
    n_before = len(df)
    df = df[df["Quantity"] > 0]
    _log_step("Keep Quantity > 0", n_before, len(df))

    # ── Final summary ─────────────────────────────────────────
    print(f"\n  Final purchases shape : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Final returns shape   : {returns_df.shape[0]:,} rows × {returns_df.shape[1]} columns")
    print(f"  Unique customers      : {df[cust_col].nunique():,}")

    return df, returns_df


def save(purchases_df: pd.DataFrame, returns_df: pd.DataFrame) -> None:
    """Persist cleaned dataframes to CSV."""
    purchases_df.to_csv(CLEAN_PURCHASES_PATH, index=False)
    print(f"\n✅ Saved cleaned purchases → {CLEAN_PURCHASES_PATH}")

    returns_df.to_csv(RETURNS_PATH, index=False)
    print(f"✅ Saved returns           → {RETURNS_PATH}")


def main() -> None:
    if not RAW_PATH.exists():
        print(
            f"ERROR: Raw dataset not found at {RAW_PATH}\n"
            "Place online_retail_II.xlsx in the data/ directory first."
        )
        sys.exit(1)

    raw_df = load_raw(RAW_PATH)
    purchases_df, returns_df = clean(raw_df)
    save(purchases_df, returns_df)


if __name__ == "__main__":
    main()
