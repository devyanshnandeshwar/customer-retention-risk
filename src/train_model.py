"""
Model Training & Evaluation for Customer Churn Prediction.

Compares three approaches on the same stratified train / test split:

    1. Rule-based baseline  — predicts churn if frequency < median frequency
    2. Logistic Regression  — L2-regularised, with standardised features
    3. XGBoost Classifier   — gradient-boosted trees with scale_pos_weight

Metrics reported: Precision, Recall, F1 (macro), ROC-AUC.
The best model (by F1) is persisted to models/model.pkl.

Usage:
    python -m src.train_model                 # defaults
    python -m src.train_model --test-size 0.3 # custom split
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = PROJECT_ROOT / "data" / "customer_features.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "model.pkl"

# Numeric features used for training (exclude Customer ID, labels, and
# the categorical spend_trend_label which we one-hot encode separately).
#
# Since we use a temporal split (features from months 1-21, labels from
# months 22-24), recency_days is now a valid feature computed from the
# snapshot date, completely free of target leakage.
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

TARGET = "churn_label"


# ──────────────────────────────────────────────
# Data preparation
# ──────────────────────────────────────────────
def load_and_prepare(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load customer_features.csv and return (X, y).

    Encodes the categorical `spend_trend_label` column via one-hot encoding
    and selects only modelling-relevant columns.
    """
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} customers from {path.name}\n")

    # One-hot encode spend_trend_label
    trend_dummies = pd.get_dummies(
        df["spend_trend_label"], prefix="trend", dtype=int
    )

    X = pd.concat([df[NUMERIC_FEATURES], trend_dummies], axis=1)
    y = df[TARGET]

    # Replace any remaining NaN / inf with 0
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    return X, y


# ──────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────
def rule_baseline(
    X_train: pd.DataFrame, X_test: pd.DataFrame, y_test: pd.Series
) -> dict:
    """
    Rule-based baseline: predict churn = 1 if frequency < median.

    Simple business heuristic — customers who purchase infrequently are
    more likely to have churned.  Any ML model should beat this.

    The median and max are taken from the TRAINING split so the baseline is
    held to the same standard as the models: no test-set information is used
    to set its threshold.
    """
    median_freq = X_train["frequency"].median()
    y_pred = (X_test["frequency"] < median_freq).astype(int)
    # Crude probability proxy: lower frequency → higher risk
    max_freq = X_train["frequency"].max()
    y_prob = (
        1 - (X_test["frequency"] / max_freq) if max_freq > 0 else X_test["frequency"] * 0
    )

    metrics = _score(y_test, y_pred, y_prob)
    metrics["description"] = f"frequency < {median_freq:.0f} orders"
    return metrics


def train_logistic(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict, Pipeline]:
    """
    Logistic Regression with L2 regularisation and feature scaling.

    A strong linear baseline that reveals whether the decision boundary
    is roughly linear in feature space.
    """
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )),
    ])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    return _score(y_test, y_pred, y_prob), pipe


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict, XGBClassifier]:
    """
    XGBoost classifier with automatic class-imbalance handling.

    Gradient-boosted trees typically excel on tabular data and can
    capture non-linear interactions between RFM features.
    """
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    scale_pos = n_neg / n_pos if n_pos > 0 else 1.0

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=scale_pos,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train, verbose=False)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return _score(y_test, y_pred, y_prob), model


# ──────────────────────────────────────────────
# Scoring helper
# ──────────────────────────────────────────────
def _score(
    y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict:
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


# ──────────────────────────────────────────────
# Comparison table
# ──────────────────────────────────────────────
def print_comparison(results: dict[str, dict]) -> str:
    """Pretty-print a comparison table and return it as a string."""
    header = f"{'Model':<25s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s} {'ROC-AUC':>10s}"
    sep = "─" * len(header)
    lines = ["\n" + sep, header, sep]

    for name, m in results.items():
        line = (
            f"{name:<25s} "
            f"{m['precision']:>10.4f} "
            f"{m['recall']:>10.4f} "
            f"{m['f1']:>10.4f} "
            f"{m['roc_auc']:>10.4f}"
        )
        lines.append(line)

    lines.append(sep)
    table = "\n".join(lines)
    print(table)
    return table


def print_classification_report(
    name: str, y_true: pd.Series, y_pred: np.ndarray
) -> None:
    print(f"\n── {name} — Classification Report ──")
    print(classification_report(y_true, y_pred, target_names=["Active", "Churned"]))


# ──────────────────────────────────────────────
# Feature importance (XGBoost)
# ──────────────────────────────────────────────
def print_feature_importance(model: XGBClassifier, feature_names: list[str]) -> None:
    importances = model.feature_importances_
    ranked = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)

    print("\n── XGBoost Feature Importance (top 10) ──")
    for feat, imp in ranked[:10]:
        bar = "█" * int(imp * 50)
        print(f"  {feat:<25s} {imp:.4f}  {bar}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & compare churn models.")
    parser.add_argument(
        "--test-size", type=float, default=0.2,
        help="Fraction held out for testing (default: 0.2).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not FEATURES_PATH.exists():
        print(f"ERROR: {FEATURES_PATH} not found. Run `python -m src.features` first.")
        sys.exit(1)

    X, y = load_and_prepare(FEATURES_PATH)

    # Stratified split ──────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}  "
          f"(churn rate — train: {y_train.mean():.1%}, test: {y_test.mean():.1%})\n")

    results: dict[str, dict] = {}
    models: dict[str, object] = {}

    # 1. Rule-based baseline ────────────────────
    print("▸ Evaluating rule-based baseline …")
    results["Rule Baseline"] = rule_baseline(X_train, X_test, y_test)
    print(f"  Rule: {results['Rule Baseline'].get('description', '')}")

    # 2. Logistic Regression ────────────────────
    print("▸ Training Logistic Regression …")
    metrics_lr, pipe_lr = train_logistic(X_train, y_train, X_test, y_test)
    results["Logistic Regression"] = metrics_lr
    models["Logistic Regression"] = pipe_lr

    # 3. XGBoost ────────────────────────────────
    print("▸ Training XGBoost …")
    metrics_xgb, model_xgb = train_xgboost(X_train, y_train, X_test, y_test)
    results["XGBoost"] = metrics_xgb
    models["XGBoost"] = model_xgb

    # Comparison table ─────────────────────────
    print_comparison(results)

    # Detailed reports for ML models ────────────
    y_pred_lr = pipe_lr.predict(X_test)
    y_pred_xgb = model_xgb.predict(X_test)
    print_classification_report("Logistic Regression", y_test, y_pred_lr)
    print_classification_report("XGBoost", y_test, y_pred_xgb)

    # Feature importance ────────────────────────
    print_feature_importance(model_xgb, list(X.columns))

    # Save best model ──────────────────────────
    # Pick by F1 score among ML models (exclude rule baseline from saving)
    ml_results = {k: v for k, v in results.items() if k in models}
    best_name = max(ml_results, key=lambda k: ml_results[k]["f1"])
    best_model = models[best_name]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"\n✅ Best model: {best_name} (F1={ml_results[best_name]['f1']:.4f})")
    print(f"   Saved → {MODEL_PATH}")


if __name__ == "__main__":
    main()
