# train_ml.py — multi-algorithm training, validation & production model save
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
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CSV_PATH = Path("data/ml_training_data.csv")
MODEL_PATH = Path("data/moat_ml_model.pkl")
TIME_SPLIT_CUTOFF_YEAR = 2019

FEATURES = [
    "roic_5y", "roic_10y", "roic_10y_min",
    "eps_5y", "sales_5y", "fcf_5y", "equity_5y",
    "pe", "pe_vs_hist_median", "pe_vs_10y_median", "pe_pct_rank",
    "roic_trend", "eps_growth_accel", "sales_growth_accel",
]
CORE = ["roic_5y", "eps_5y", "sales_5y", "fcf_5y", "equity_5y", "pe"]
TARGET_COLS = ["beat_sp500", "year", "forward_3y_return", "sp500_3y_return", "excess_3y_return"]
TARGET = "beat_sp500"

def compute_metrics(y_true, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {
        "Acc": accuracy_score(y_true, pred),
        "Prec": precision_score(y_true, pred, zero_division=0),
        "Rec": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, proba),
        "PR_AUC": average_precision_score(y_true, proba),
        # MAE is computed on the probability, since beat_sp500 is binary.
        # If you instead want MAE on forward_3y_return, pass that series in.
        "MAE": mean_absolute_error(y_true, proba),
    }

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
        f"(dropped {before_clean - len(df)} rows) | Unique tickers: "
        f"{df['ticker'].nunique() if 'ticker' in df.columns else 'n/a'} | "
        f"Years: {int(df['year'].min())}-{int(df['year'].max())}"
    )
    print(f"[Data] Overall positive rate ({TARGET}): {df[TARGET].mean():.1%} | "
          f"Class counts: {df[TARGET].value_counts().to_dict()}")

    nan_pct = (df[FEATURES].isna().mean() * 100).round(1)
    nonzero_nans = nan_pct[nan_pct > 0]
    if not nonzero_nans.empty:
        print(f"[Data] Feature NaN % (imputed via median): {nonzero_nans.to_dict()}")
    else:
        print("[Data] Feature NaN %: 0.0% across all 14 features")
    return df


def _top_bottom_spread_pp(proba: np.ndarray, excess_ret: pd.Series) -> tuple[float, float, float]:
    n = len(proba)
    k = max(1, int(np.floor(0.10 * n)))
    order = np.argsort(proba)
    bot_idx = order[:k]
    top_idx = order[-k:]
    top_mean = float(excess_ret.iloc[top_idx].mean()) * 100.0
    bot_mean = float(excess_ret.iloc[bot_idx].mean()) * 100.0
    return top_mean, bot_mean, top_mean - bot_mean


def _scale_needed(model) -> bool:
    """Models that need feature scaling inside the pipeline."""
    return isinstance(model, LogisticRegression)


def build_pipeline(model) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if _scale_needed(model):
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def build_models() -> dict[str, callable]:
    """Return a name -> model factory mapping. Optional libs are skipped if missing."""
    models = {
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=15,
            random_state=42, class_weight="balanced", n_jobs=-1),
        "ExtraTrees": lambda: ExtraTreesClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=10,
            random_state=42, class_weight="balanced", n_jobs=-1),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
            max_iter=300, max_depth=6, learning_rate=0.05,
            random_state=42, class_weight="balanced"),
        "GradientBoosting": lambda: GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42),
        "LogisticRegression": lambda: LogisticRegression(
            max_iter=5000, solver="saga", l1_ratio=0.5,
            class_weight="balanced", random_state=42),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = lambda: XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            random_state=42, eval_metric="auc", n_jobs=-1)
    except ImportError:
        print("[Models] xgboost not installed — skipped")
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = lambda: LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            random_state=42, class_weight="balanced", n_jobs=-1, verbose=-1)
    except ImportError:
        print("[Models] lightgbm not installed — skipped")
    try:
        from catboost import CatBoostClassifier
        models["CatBoost"] = lambda: CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.05,
            random_state=42, verbose=0, auto_class_weights="Balanced")
    except ImportError:
        print("[Models] catboost not installed — skipped")
    return models


def eval_split(model_factory, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    pipe = build_pipeline(model_factory())
    pipe.fit(train_df[FEATURES], train_df[TARGET])
    
    proba = pipe.predict_proba(test_df[FEATURES])[:, 1]
    m = compute_metrics(test_df[TARGET], proba)
    top_m, bot_m, spread = _top_bottom_spread_pp(proba, test_df["excess_3y_return"])
    m.update({"Top10": top_m, "Bot10": bot_m, "Spread": spread, "pipe": pipe})
    return m
    


def walk_forward_cv(model_factory, df: pd.DataFrame, min_train_year=2014, max_year=2022) -> tuple[float, list]:
    """Yearly walk-forward: train on years <= y-1, test on year y."""
    aucs = []
    for y in range(min_train_year, max_year + 1):
        train_df = df[df["year"] < y]
        test_df = df[df["year"] == y]
        if len(train_df) < 200 or len(test_df) < 20:
            continue
        try:
            res = eval_split(model_factory, train_df, test_df)
            aucs.append(res["ROC_AUC"])
        except Exception as e:
            print(f"  [WF {y}] failed: {e}")
    mean_auc = float(np.mean(aucs)) if aucs else 0.0
    return mean_auc, aucs


def main(csv_path: Path = CSV_PATH, model_path: Path = MODEL_PATH) -> dict:
    df = load_and_clean_data(csv_path)
    models = build_models()

    # 1. Chronological holdout
    time_train = df[df["year"] <= TIME_SPLIT_CUTOFF_YEAR]
    time_test = df[df["year"] > TIME_SPLIT_CUTOFF_YEAR]
    print(f"\n[Split] Chronological: train={len(time_train)} (<= {TIME_SPLIT_CUTOFF_YEAR}) | "
          f"test={len(time_test)} (> {TIME_SPLIT_CUTOFF_YEAR})")

    # 2. Grouped-by-ticker holdout
    if "ticker" in df.columns and df["ticker"].nunique() >= 2:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        tr_idx, te_idx = next(gss.split(df, df[TARGET], groups=df["ticker"]))
        grp_train, grp_test = df.iloc[tr_idx], df.iloc[te_idx]
        print(f"[Split] Grouped-by-Ticker: train={len(grp_train)} | test={len(grp_test)}")
    else:
        grp_train = grp_test = None

    # Evaluate every model on both holdouts + walk-forward
    results = []
    for name, factory in models.items():
        print(f"\n=== Evaluating {name} ===")
        try:
            chrono = eval_split(factory, time_train, time_test)
            print(
                f"  Chronological Acc={chrono['Acc']:.2%} Prec={chrono['Prec']:.2%} "
                f"Rec={chrono['Rec']:.2%} F1={chrono['F1']:.3f} "
                f"ROC-AUC={chrono['ROC_AUC']:.3f} PR-AUC={chrono['PR_AUC']:.3f} "
                f"MAE={chrono['MAE']:.3f} Spread={chrono['Spread']:+.1f}pp")
        except Exception as e:
            print(f"  Chronological FAILED: {type(e).__name__}: {e}")
            chrono = None

        if grp_train is not None:
            try:
                grouped = eval_split(factory, grp_train, grp_test)
                print(
                    f"  Grouped-by-Ticker Acc={grouped['Acc']:.2%} Prec={grouped['Prec']:.2%} "
                    f"Rec={grouped['Rec']:.2%} F1={grouped['F1']:.3f} "
                    f"ROC-AUC={grouped['ROC_AUC']:.3f} PR-AUC={grouped['PR_AUC']:.3f} "
                    f"MAE={grouped['MAE']:.3f} Spread={grouped['Spread']:+.1f}pp"
                )
            except Exception as e:
                print(f"  Grouped FAILED: {type(e).__name__}: {e}")
                grouped = None
        else:
            grouped = None

        try:
            wf_mean, wf_folds = walk_forward_cv(factory, df)
            print(f"  Walk-forward mean AUC={wf_mean:.3f} (folds={len(wf_folds)})")
        except Exception as e:
            print(f"  Walk-forward FAILED: {type(e).__name__}: {e}")
            wf_mean, wf_folds = 0.0, []

        results.append({
            "Model": name,
            "Chrono_Acc": chrono["Acc"] if chrono else np.nan,
            "Chrono_Prec": chrono["Prec"] if chrono else np.nan,
            "Chrono_Rec": chrono["Rec"] if chrono else np.nan,
            "Chrono_F1": chrono["F1"] if chrono else np.nan,
            "Chrono_ROC_AUC": chrono["ROC_AUC"] if chrono else np.nan,
            "Chrono_PR_AUC": chrono["PR_AUC"] if chrono else np.nan,
            "Chrono_MAE": chrono["MAE"] if chrono else np.nan,
            "Chrono_Spread": chrono["Spread"] if chrono else np.nan,
            "Grouped_Acc": grouped["Acc"] if grouped else np.nan,
            "Grouped_Prec": grouped["Prec"] if grouped else np.nan,
            "Grouped_Rec": grouped["Rec"] if grouped else np.nan,
            "Grouped_F1": grouped["F1"] if grouped else np.nan,
            "Grouped_ROC_AUC": grouped["ROC_AUC"] if grouped else np.nan,
            "Grouped_PR_AUC": grouped["PR_AUC"] if grouped else np.nan,
            "Grouped_MAE": grouped["MAE"] if grouped else np.nan,
            "Grouped_Spread": grouped["Spread"] if grouped else np.nan,
            "WF_AUC": wf_mean,
            "WF_Folds": len(wf_folds),
        })

    res_df = pd.DataFrame(results).sort_values("WF_AUC", ascending=False)
    print("\n=== Model Comparison (sorted by walk-forward AUC) ===")
    print(res_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    best_name = res_df.iloc[0]["Model"]
    print(f"\n[BEST] {best_name} (WF_AUC={res_df.iloc[0]['WF_AUC']:.3f})")

    # Retrain best model on full data and save
    best_factory = models[best_name]
    final_pipe = build_pipeline(best_factory())
    final_pipe.fit(df[FEATURES], df[TARGET])

    in_proba = final_pipe.predict_proba(df[FEATURES])[:, 1]
    print(f"[Final] In-sample AUC={roc_auc_score(df[TARGET], in_proba):.3f} "
          f"Acc={accuracy_score(df[TARGET], (in_proba >= 0.5).astype(int)):.2%}")

    # Feature importances (tree models)
    try:
        if hasattr(final_pipe.named_steps["model"], "feature_importances_"):
            imp = pd.Series(final_pipe.named_steps["model"].feature_importances_,
                            index=FEATURES).sort_values(ascending=False)
            print("\nFeature Importances:")
            print(imp.round(4).to_string())
    except Exception:
        pass

    row0 = res_df.iloc[0]
    artifact = {
        "pipeline": final_pipe,
        "features": FEATURES,
        "model_name": best_name,
        "trained_rows": len(df),
        "years": [int(df["year"].min()), int(df["year"].max())],
        "walk_forward_auc": float(row0["WF_AUC"]),
        "chrono_auc": float(row0["Chrono_ROC_AUC"]) if not pd.isna(row0["Chrono_ROC_AUC"]) else None,
        "grouped_auc": float(row0["Grouped_ROC_AUC"]) if not pd.isna(row0["Grouped_ROC_AUC"]) else None,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    print(f"\n[Saved] Best model '{best_name}' written to {model_path}")
    return artifact


if __name__ == "__main__":
    main()