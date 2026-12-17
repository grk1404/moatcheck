# train_ml.py — production model training & split diagnostics for the Screener's ML Score
import logging
import os
import warnings
from pathlib import Path

os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

CSV_PATH = Path("data/ml_training_data.csv")
MODEL_PATH = Path("data/moat_ml_model.pkl")
TIME_SPLIT_CUTOFF_YEAR = 2019

# Exact 14-feature PRUNED_NO_10Y_CAGR order — must match backtest_ml.py and valuation.py
FEATURES = [
    "roic_5y",
    "roic_10y",
    "roic_10y_min",
    "eps_5y",
    "sales_5y",
    "fcf_5y",
    "equity_5y",
    "pe",
    "pe_vs_hist_median",
    "pe_vs_10y_median",
    "pe_pct_rank",
    "roic_trend",
    "eps_growth_accel",
    "sales_growth_accel",
]

CORE = ["roic_5y", "eps_5y", "sales_5y", "fcf_5y", "equity_5y", "pe"]
TARGET_COLS = ["beat_sp500", "year", "forward_3y_return", "sp500_3y_return", "excess_3y_return"]
TARGET = "beat_sp500"


def load_and_clean_data(csv_path: Path = CSV_PATH) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Training dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"[Data] Loaded {len(df)} raw rows from {csv_path}")

    required = set(FEATURES) | set(CORE) | set(TARGET_COLS)
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    before_clean = len(df)
    df = df.dropna(subset=TARGET_COLS + CORE)
    df = df[(df["pe"] > 0) & (df["pe"] <= 100)].copy().reset_index(drop=True)

    print(
        f"[Data] Cleaned rows: {len(df)} / {before_clean} "
        f"(dropped {before_clean - len(df)} rows) | Unique tickers: {df['ticker'].nunique() if 'ticker' in df.columns else 'n/a'} | "
        f"Years: {int(df['year'].min())}-{int(df['year'].max())}"
    )
    print(f"[Data] Overall positive rate ({TARGET}): {df[TARGET].mean():.1%} | Class counts: {df[TARGET].value_counts().to_dict()}")

    nan_pct = (df[FEATURES].isna().mean() * 100).round(1)
    nonzero_nans = nan_pct[nan_pct > 0]
    if not nonzero_nans.empty:
        print(f"[Data] Feature NaN % (imputed via median): {nonzero_nans.to_dict()}")
    else:
        print("[Data] Feature NaN %: 0.0% across all 14 features")

    return df


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=15,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )),
    ])


def _top_bottom_spread_pp(proba: np.ndarray, excess_ret: pd.Series) -> tuple[float, float, float]:
    n = len(proba)
    k = max(1, int(np.floor(0.10 * n)))
    order = np.argsort(proba)
    bot_idx = order[:k]
    top_idx = order[-k:]
    top_mean = float(excess_ret.iloc[top_idx].mean()) * 100.0
    bot_mean = float(excess_ret.iloc[bot_idx].mean()) * 100.0
    return top_mean, bot_mean, top_mean - bot_mean


def evaluate_split(name: str, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    if train_df.empty or test_df.empty:
        print(f"\n── {name}: skipped (empty train or test split) ──")
        return

    pipe = build_pipeline()
    pipe.fit(train_df[FEATURES], train_df[TARGET])

    tr_proba = pipe.predict_proba(train_df[FEATURES])[:, 1]
    te_proba = pipe.predict_proba(test_df[FEATURES])[:, 1]
    te_pred = (te_proba >= 0.5).astype(int)

    tr_acc = accuracy_score(train_df[TARGET], (tr_proba >= 0.5).astype(int))
    te_acc = accuracy_score(test_df[TARGET], te_pred)
    te_auc = roc_auc_score(test_df[TARGET], te_proba)
    te_prauc = average_precision_score(test_df[TARGET], te_proba)
    top_m, bot_m, spread_pp = _top_bottom_spread_pp(te_proba, test_df["excess_3y_return"])

    tr_tickers = train_df["ticker"].nunique() if "ticker" in train_df.columns else "n/a"
    te_tickers = test_df["ticker"].nunique() if "ticker" in test_df.columns else "n/a"

    print(f"\n── {name} ──")
    print(
        f"  Train split: {len(train_df)} rows ({len(train_df) / (len(train_df) + len(test_df)):.1%}) | "
        f"tickers={tr_tickers} | years={int(train_df['year'].min())}-{int(train_df['year'].max())} | "
        f"pos_rate={train_df[TARGET].mean():.1%} | train_acc={tr_acc:.2%}"
    )
    print(
        f"  Test  split: {len(test_df)} rows ({len(test_df) / (len(train_df) + len(test_df)):.1%}) | "
        f"tickers={te_tickers} | years={int(test_df['year'].min())}-{int(test_df['year'].max())} | "
        f"pos_rate={test_df[TARGET].mean():.1%} | test_acc={te_acc:.2%}"
    )
    print(f"  Test metrics: ROC-AUC={te_auc:.3f} | PR-AUC={te_prauc:.3f} | Top10% vs Bot10% Excess 3y={top_m:+.1f}% vs {bot_m:+.1f}% (spread {spread_pp:+.1f} pp)")


def main(csv_path: Path = CSV_PATH, model_path: Path = MODEL_PATH) -> dict:
    df = load_and_clean_data(csv_path)

    # 1. Out-of-time chronological holdout check
    time_train = df[df["year"] <= TIME_SPLIT_CUTOFF_YEAR].copy()
    time_test = df[df["year"] > TIME_SPLIT_CUTOFF_YEAR].copy()
    evaluate_split(f"Chronological Split (year <= {TIME_SPLIT_CUTOFF_YEAR} -> > {TIME_SPLIT_CUTOFF_YEAR})", time_train, time_test)

    # 2. Grouped-by-ticker holdout check (unseen companies)
    if "ticker" in df.columns and df["ticker"].nunique() >= 2:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        tr_idx, te_idx = next(gss.split(df, df[TARGET], groups=df["ticker"]))
        evaluate_split("Grouped-by-Ticker Split (75% train tickers / 25% unseen test tickers)", df.iloc[tr_idx].copy(), df.iloc[te_idx].copy())

    # 3. Full dataset fit for production artifact
    X = df[FEATURES]
    y = df[TARGET]

    pipeline = build_pipeline()
    pipeline.fit(X, y)

    proba = pipeline.predict_proba(X)[:, 1]
    preds = (proba >= 0.5).astype(int)

    print("\n── Final Production Model (Fitted on 100% of Cleaned Data) ──")
    print(f"  Train rows : {len(df)} (100.0% of cleaned set)")
    print(f"  In-sample  : Accuracy={accuracy_score(y, preds):.2%} | ROC-AUC={roc_auc_score(y, proba):.3f} | PR-AUC={average_precision_score(y, proba):.3f}")

    rf_step = pipeline.named_steps["rf"]
    importances = pd.Series(rf_step.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("\nFeature Importances (14 features):")
    print(importances.round(4).to_string())

    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "features": FEATURES,
        "trained_rows": len(df),
        "years": [int(df["year"].min()), int(df["year"].max())],
    }
    joblib.dump(artifact, model_path)
    print(f"\n[Saved] Production model artifact written to {model_path}")
    return artifact


if __name__ == "__main__":
    main()