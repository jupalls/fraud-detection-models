"""Shared helpers for the IEEE-CIS fraud detection capstone.

Keeps the notebooks focused on analysis by centralising:
    * data loading and memory reduction
    * leakage-safe feature engineering (all behavioural features use *past* rows only)
    * the scikit-learn preprocessing pipeline
    * business-cost and evaluation metrics
    * small plotting helpers
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "ieee-fraud-detection"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
IMAGE_DIR = PROJECT_ROOT / "images"

RANDOM_STATE = 42
SECONDS_PER_DAY = 86_400

# Business-cost assumptions (documented and sensitivity-tested in notebook 03)
CHARGEBACK_FEE = 25.0      # bank penalty per disputed (missed) fraudulent transaction, USD
FALSE_POSITIVE_COST = 10.0 # lost margin / support cost of declining a legitimate customer, USD

# Columns removed during cleaning (see notebook 01): >90% missing, or free-text/very high cardinality
HIGH_MISSING_COLS = ["D7", "dist2", "id_07", "id_08", "id_18", "id_21", "id_22", "id_23",
                     "id_24", "id_25", "id_26", "id_27"]
ID_TEXT_COLS = ["DeviceInfo", "id_30", "id_31", "id_33"]

# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def reduce_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns to the smallest safe dtype (float64 -> float32, int64 -> int32)."""
    for col in df.select_dtypes("float64").columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes("int64").columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


def load_raw(split: str = "train") -> pd.DataFrame:
    """Load and left-join the transaction and identity tables for a Kaggle split."""
    transactions = pd.read_csv(RAW_DIR / f"{split}_transaction.csv")
    identity = pd.read_csv(RAW_DIR / f"{split}_identity.csv")
    merged = transactions.merge(identity, on="TransactionID", how="left")
    return reduce_memory(merged)


# --------------------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------------------
EMAIL_PROVIDER_MAP = {
    "gmail": "google", "googlemail": "google",
    "yahoo": "yahoo", "ymail": "yahoo", "rocketmail": "yahoo",
    "hotmail": "microsoft", "outlook": "microsoft", "live": "microsoft", "msn": "microsoft",
    "aol": "aol", "aim": "aol",
    "icloud": "apple", "me": "apple", "mac": "apple",
    "anonymous": "anonymous", "protonmail": "protonmail", "mail": "mail.com",
}


def email_provider(domain: pd.Series) -> pd.Series:
    """Collapse ~60 raw e-mail domains into a handful of providers (unknown -> 'other')."""
    prefix = domain.str.split(".").str[0]
    grouped = prefix.map(EMAIL_PROVIDER_MAP).fillna("other")
    return grouped.where(domain.notna(), "missing")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time, amount, e-mail and *past-only* behavioural (velocity) features.

    The frame is sorted chronologically first so every cumulative/shifted statistic only
    uses transactions that happened *before* the current one - the same information a
    real-time decision engine would have at checkout.
    """
    df = df.sort_values("TransactionDT").reset_index(drop=True).copy()

    # --- Time features (TransactionDT is seconds from an anonymised reference point) ---
    df["day"] = (df["TransactionDT"] // SECONDS_PER_DAY).astype("int32")
    df["hour"] = ((df["TransactionDT"] // 3600) % 24).astype("int8")
    df["day_of_week"] = (df["day"] % 7).astype("int8")

    # --- Amount features ---
    df["log_amt"] = np.log1p(df["TransactionAmt"]).astype("float32")
    df["amt_cents"] = (df["TransactionAmt"] - np.floor(df["TransactionAmt"])).round(3).astype("float32")

    # --- E-mail features ---
    df["P_email_provider"] = email_provider(df["P_emaildomain"])
    df["R_email_provider"] = email_provider(df["R_emaildomain"])
    df["email_match"] = (df["P_emaildomain"] == df["R_emaildomain"]).astype("int8")

    # --- Identity presence + binary M flags ---
    df["has_identity"] = df["id_01"].notna().astype("int8")
    for col in [f"M{i}" for i in range(1, 10) if i != 4]:
        df[col] = df[col].map({"T": 1, "F": 0}).astype("float32")

    # --- Pseudo customer id: card + billing address + account-open day (day - D1) ---
    account_start = (df["day"] - df["D1"]).fillna(-1).astype(int).astype(str)
    df["uid"] = (df["card1"].astype(str) + "_" + df["addr1"].fillna(-1).astype(int).astype(str)
                 + "_" + account_start)

    # --- Velocity features (past-only) ---
    by_uid = df.groupby("uid", sort=False)
    df["uid_prior_txn_count"] = by_uid.cumcount().astype("int32")
    df["uid_secs_since_prev"] = by_uid["TransactionDT"].diff().astype("float32")
    # mean of *previous* amounts = (running sum - current amount) / number of previous txns
    prior_sum = by_uid["TransactionAmt"].cumsum() - df["TransactionAmt"]
    prior_mean_amt = prior_sum / df["uid_prior_txn_count"].replace(0, np.nan)
    df["uid_amt_vs_prior_mean"] = (df["TransactionAmt"] / prior_mean_amt).astype("float32")
    df["card1_txn_count_today"] = df.groupby(["card1", "day"], sort=False).cumcount().astype("int32")
    df["uid_txn_count_today"] = df.groupby(["uid", "day"], sort=False).cumcount().astype("int32")
    return df


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category value by its relative frequency in the *training* data.

    Useful for high-cardinality identifiers (card1, addr1) where one-hot encoding would
    explode the feature space. Unseen values in new data map to 0.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.maps_ = {c: X[c].value_counts(normalize=True, dropna=False) for c in self.columns_}
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_)
        out = {f"{c}_freq": X[c].map(self.maps_[c]).fillna(0).astype("float32") for c in self.columns_}
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_freq" for c in self.columns_])


# Feature groups consumed by the preprocessing pipeline
V_COLS = [f"V{i}" for i in range(1, 340)]
NUMERIC_COLS = (
    ["TransactionAmt", "log_amt", "amt_cents", "hour", "day_of_week",
     "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1",
     "email_match", "has_identity",
     "uid_prior_txn_count", "uid_secs_since_prev", "uid_amt_vs_prior_mean",
     "card1_txn_count_today", "uid_txn_count_today"]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16) if i != 7]
    + [f"M{i}" for i in range(1, 10) if i != 4]
    + [f"id_{i:02d}" for i in range(1, 12) if i not in (7, 8)]
)
CATEGORICAL_COLS = ["ProductCD", "card4", "card6", "M4", "P_email_provider",
                    "R_email_provider", "DeviceType"]
FREQUENCY_COLS = ["card1", "addr1", "P_emaildomain"]
MODEL_INPUT_COLS = NUMERIC_COLS + CATEGORICAL_COLS + ["P_emaildomain"] + V_COLS


def build_preprocessor(n_pca_components: float = 0.90) -> ColumnTransformer:
    """Leakage-safe preprocessing: every statistic (median, scale, PCA, frequencies) is
    learned inside the pipeline on training folds only."""
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    v_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=n_pca_components, random_state=RANDOM_STATE)),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005,
                                 sparse_output=False)),
    ])
    frequency_pipe = Pipeline([
        ("freq", FrequencyEncoder()),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_COLS),
        ("v_pca", v_pipe, V_COLS),
        ("cat", categorical_pipe, CATEGORICAL_COLS),
        ("freq", frequency_pipe, FREQUENCY_COLS),
    ], verbose_feature_names_out=True)


# --------------------------------------------------------------------------------------
# Metrics & business cost
# --------------------------------------------------------------------------------------

def classification_summary(y_true, scores, threshold: float = 0.5) -> dict:
    """Threshold-free (PR-AUC, ROC-AUC) and threshold-based metrics for one model."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "PR-AUC": average_precision_score(y_true, scores),
        "ROC-AUC": roc_auc_score(y_true, scores),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall (detection rate)": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "False-positive rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "Flagged %": y_pred.mean() * 100,
    }


def business_cost(y_true, y_pred, amounts, fp_cost: float = FALSE_POSITIVE_COST,
                  chargeback_fee: float = CHARGEBACK_FEE) -> dict:
    """Dollar impact of a set of approve(0)/decline(1) decisions.

    * Missed fraud (FN)   -> we lose the transaction amount + the chargeback fee
    * Insulted customer (FP) -> fixed cost per false decline
    """
    y_true, y_pred, amounts = map(np.asarray, (y_true, y_pred, amounts))
    missed = (y_true == 1) & (y_pred == 0)
    insulted = (y_true == 0) & (y_pred == 1)
    caught = (y_true == 1) & (y_pred == 1)
    fraud_loss = (amounts[missed] + chargeback_fee).sum()
    insult_cost = insulted.sum() * fp_cost
    no_model_cost = (amounts[y_true == 1] + chargeback_fee).sum()
    total = fraud_loss + insult_cost
    return {
        "fraud_loss": fraud_loss, "insult_cost": insult_cost, "total_cost": total,
        "savings_vs_no_model": no_model_cost - total,
        "fraud_dollars_blocked": amounts[caught].sum(),
        "legit_customers_declined": int(insulted.sum()),
    }


def cost_curve(y_true, scores, amounts, thresholds=None, **cost_kwargs) -> pd.DataFrame:
    """Evaluate business cost over a grid of probability thresholds."""
    if thresholds is None:
        thresholds = np.round(np.linspace(0.02, 0.98, 49), 3)
    rows = []
    for t in thresholds:
        y_pred = (np.asarray(scores) >= t).astype(int)
        rows.append({"threshold": t, **business_cost(y_true, y_pred, amounts, **cost_kwargs)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Plotting helpers
# --------------------------------------------------------------------------------------

def plot_fraud_rate(df: pd.DataFrame, col: str, ax, top_n: int = 10, target: str = "isFraud",
                    sort_by_rate: bool = True):
    """Bar chart of fraud rate (%) per category with transaction counts annotated.

    Nominal categories are shown as the `top_n` most frequent, sorted by fraud rate;
    pass sort_by_rate=False for ordered buckets (e.g. pd.cut bins) to keep their natural order.
    """
    stats = df.groupby(col, dropna=False, observed=True)[target].agg(rate="mean", count="size")
    if sort_by_rate:
        stats = stats.sort_values("count", ascending=False).head(top_n).sort_values("rate", ascending=False)
    stats.index = stats.index.astype(str)
    ax.bar(stats.index, stats["rate"] * 100, color="#c0392b")
    ax.axhline(df[target].mean() * 100, ls="--", color="grey", label="Average fraud rate")
    for i, (rate, count) in enumerate(zip(stats["rate"], stats["count"])):
        ax.text(i, rate * 100, f"n={count:,}", ha="center", va="bottom", fontsize=8)
    ax.set_title(f"Fraud rate by {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Fraud rate (%)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="best", fontsize=8)
    return ax


def save_fig(fig, name: str):
    """Save a figure to images/ for use in the README."""
    IMAGE_DIR.mkdir(exist_ok=True)
    fig.savefig(IMAGE_DIR / f"{name}.png", dpi=110, bbox_inches="tight")
