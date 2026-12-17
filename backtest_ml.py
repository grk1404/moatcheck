# backtest_ml.py
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import warnings
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

CSV = Path("data/ml_training_data.csv")

FULL_18 = [
    "roic_5y", "roic_10y", "roic_10y_min",
    "eps_5y", "eps_10y",
    "sales_5y", "sales_10y",
    "fcf_5y", "fcf_10y",
    "equity_5y", "equity_10y",
    "pe", "pe_vs_hist_median", "pe_vs_10y_median", "pe_pct_rank",
    "roic_trend", "eps_growth_accel", "sales_growth_accel",
]

PRUNED_NO_10Y_CAGR = [
    "roic_5y", "roic_10y", "roic_10y_min",
    "eps_5y",
    "sales_5y",
    "fcf_5y",
    "equity_5y",
    "pe", "pe_vs_hist_median", "pe_vs_10y_median", "pe_pct_rank",
    "roic_trend", "eps_growth_accel", "sales_growth_accel",
]

FEATURE_SETS = {
    "FULL_18": FULL_18,
    "PRUNED_NO_10Y_CAGR": PRUNED_NO_10Y_CAGR,
}

REQUIRED_TARGET = [
    "year", "beat_sp500", "forward_3y_return",
    "sp500_3y_return", "excess_3y_return",
]


def load_and_clean():
    df = pd.read_csv(CSV)
    core = [
        "roic_5y", "eps_5y", "sales_5y", "fcf_5y", "equity_5y", "pe",
        *REQUIRED_TARGET,
    ]
    df = df.dropna(subset=core)
    df = df[(df["pe"] > 0) & (df["pe"] <= 100)]
    return df.reset_index(drop=True)


def get_split(df):
    train = df[df["year"] <= 2019].reset_index(drop=True)
    test = df[df["year"] >= 2020].reset_index(drop=True)
    return train, test


def make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=15,
            random_state=42,
            class_weight="balanced",
        )),
    ])


def _metrics(y_true, proba):
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "base_rate": float(np.mean(y_true)),
    }


def _top_decile_ci(y_true, proba, n_boot=500, frac=0.10):
    y_true = np.asarray(y_true)
    k = max(1, int(len(y_true) * frac))
    order = np.argsort(-proba)[:k]
    y_top = y_true[order]
    point = float(y_top.mean())
    rng = np.random.default_rng(42)
    boots = [rng.choice(y_top, size=len(y_top), replace=True).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi), k


def _decile_spread(df_slice, proba, col="excess_3y_return"):
    if len(df_slice) < 10 or col not in df_slice.columns:
        return np.nan, np.nan, np.nan
    k = max(1, len(df_slice) // 10)
    order = np.argsort(-proba)
    top_val = float(df_slice.iloc[order[:k]][col].mean())
    bot_val = float(df_slice.iloc[order[-k:]][col].mean())
    return top_val, bot_val, top_val - bot_val


def _print_metrics(label, m, y_true, proba, df_slice=None):
    print(f"\n  ── {label} ──")
    print(f"  Accuracy   : {m['accuracy']:.2%}  (base {m['base_rate']:.2%})")
    print(f"  ROC-AUC    : {m['roc_auc']:.3f}")
    print(f"  PR-AUC     : {m['pr_auc']:.3f}  (base {m['base_rate']:.3f})")
    print(f"  Brier      : {m['brier']:.3f}")
    p, lo, hi, k = _top_decile_ci(y_true, proba)
    print(f"  Prec@top10%: {p:.1%}  [{lo:.1%}–{hi:.1%}]  (n={k})")
    if df_slice is not None:
        top_ex, bot_ex, spread = _decile_spread(df_slice, proba)
        if not np.isnan(spread):
            print(f"  Excess 3y  : top10% {top_ex:+.2%} vs bot10% {bot_ex:+.2%} (spread {spread * 100:+.1f} pp)")


# ============================================================
# TEST 1a: STATIC TIME-SERIES SPLIT (<=2019 -> >=2020)
# ============================================================
def test_time_split(train, test, set_name, feats):
    print("\n" + "=" * 70)
    print(f"TEST 1a: Static Time Split [{set_name}] (<=2019 -> >=2020)")
    print("=" * 70)

    model = make_model()
    model.fit(train[feats], train["beat_sp500"])

    train_proba = model.predict_proba(train[feats])[:, 1]
    test_proba = model.predict_proba(test[feats])[:, 1]

    train_acc = accuracy_score(train["beat_sp500"], (train_proba >= 0.5).astype(int))
    print(f"  Train acc  : {train_acc:.2%} (n={len(train)})")

    m = _metrics(test["beat_sp500"], test_proba)
    _print_metrics(f"{set_name} time test", m, test["beat_sp500"], test_proba, test)
    return model, test_proba


# ============================================================
# TEST 1b: EXPANDING WALK-FORWARD SPLITS BY YEAR
# ============================================================
def test_walk_forward(df, set_name, feats, min_train_rows=300, min_test_rows=30):
    print("\n" + "=" * 70)
    print(f"TEST 1b: Walk-Forward Time Splits [{set_name}]")
    print("=" * 70)

    years = sorted(df["year"].unique())
    fold_rows = []

    for test_year in years:
        tr = df[df["year"] < test_year]
        te = df[df["year"] == test_year].reset_index(drop=True)
        if len(tr) < min_train_rows or len(te) < min_test_rows:
            continue
        if te["beat_sp500"].nunique() < 2 or tr["beat_sp500"].nunique() < 2:
            continue

        model = make_model()
        model.fit(tr[feats], tr["beat_sp500"])
        proba = model.predict_proba(te[feats])[:, 1]

        auc = roc_auc_score(te["beat_sp500"], proba)
        prec10, _, _, _ = _top_decile_ci(te["beat_sp500"], proba)
        _, _, spread = _decile_spread(te, proba)
        base = float(te["beat_sp500"].mean())

        fold_rows.append({
            "test_year": int(test_year),
            "n_train": len(tr),
            "n_test": len(te),
            "base_rate": base,
            "auc": float(auc),
            "prec_top10": float(prec10),
            "spread_pp": float(spread * 100) if not np.isnan(spread) else np.nan,
        })

    if not fold_rows:
        print("  ⚠️ Not enough years/rows to run walk-forward folds.")
        return pd.DataFrame()

    wf = pd.DataFrame(fold_rows)
    print("\n  Year   Train    Test   Base%    AUC   Prec@10%   Spread(pp)")
    print("  " + "-" * 58)
    for _, r in wf.iterrows():
        sp_str = f"{r['spread_pp']:+6.1f}" if not np.isnan(r["spread_pp"]) else "   n/a"
        print(
            f"  {int(r['test_year']):4d}  "
            f"{int(r['n_train']):6d}  "
            f"{int(r['n_test']):6d}  "
            f"{r['base_rate']*100:5.1f}%  "
            f"{r['auc']:5.3f}  "
            f"{r['prec_top10']*100:7.1f}%  "
            f"{sp_str}"
        )

    print("  " + "-" * 58)
    print(
        f"  Mean across {len(wf)} folds: "
        f"AUC {wf['auc'].mean():.3f} | "
        f"Prec@10% {wf['prec_top10'].mean()*100:.1f}% | "
        f"Spread {wf['spread_pp'].mean():+.1f} pp"
    )
    return wf


# ============================================================
# TEST 1c: GROUPED-BY-TICKER SPLIT (UNSEEN COMPANIES)
# ============================================================
def test_grouped_split(df, set_name, feats):
    print("\n" + "=" * 70)
    print(f"TEST 1c: Grouped-by-Ticker Split [{set_name}]")
    print("=" * 70)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_idx, te_idx = next(gss.split(df[feats], df["beat_sp500"], groups=df["ticker"]))
    train = df.iloc[tr_idx].reset_index(drop=True)
    test = df.iloc[te_idx].reset_index(drop=True)

    model = make_model()
    model.fit(train[feats], train["beat_sp500"])
    proba = model.predict_proba(test[feats])[:, 1]

    m = _metrics(test["beat_sp500"], proba)
    _print_metrics(f"{set_name} grouped test", m, test["beat_sp500"], proba, test)


# ============================================================
# TEST 2: HEURISTICS VS ML (SAME TIME-SPLIT TEST SET)
# ============================================================
def test_baselines(train, test, set_name, test_proba):
    print("\n" + "=" * 70)
    print(f"TEST 2: Heuristics vs ML [{set_name}] (2020+ test set)")
    print("=" * 70)
    base = test["beat_sp500"].mean()
    print(f"Base rate (test): {base:.1%}  (n={len(test)})")

    pe_thr = train["pe"].quantile(0.10)
    low_pe = test[test["pe"] <= pe_thr]

    roic_thr = train["roic_5y"].quantile(0.90)
    high_roic = test[test["roic_5y"] >= roic_thr]

    combo = test[(test["pe"] <= pe_thr) & (test["roic_5y"] >= roic_thr)]
    p_ml, _, _, k_ml = _top_decile_ci(test["beat_sp500"], test_proba)

    print(f"  Low P/E decile (<= {pe_thr:.1f})   : {low_pe['beat_sp500'].mean():.1%}  (n={len(low_pe)})")
    print(f"  High ROIC decile (>= {roic_thr*100:.2f}%): {high_roic['beat_sp500'].mean():.1%}  (n={len(high_roic)})")
    if len(combo):
        print(f"  Low P/E + High ROIC combo        : {combo['beat_sp500'].mean():.1%}  (n={len(combo)})")
    print(f"  ML top 10% [{set_name}]          : {p_ml:.1%}  (n={k_ml})")


if __name__ == "__main__":
    df = load_and_clean()
    print(f"Loaded {len(df)} clean rows, {df['ticker'].nunique()} tickers")
    print(f"Years: {df['year'].min()}-{df['year'].max()} | Positive rate: {df['beat_sp500'].mean():.1%}")

    train, test = get_split(df)
    summary = []

    for set_name, feats in FEATURE_SETS.items():
        _, test_proba = test_time_split(train, test, set_name, feats)
        wf = test_walk_forward(df, set_name, feats)
        test_grouped_split(df, set_name, feats)
        test_baselines(train, test, set_name, test_proba)

        m_static = _metrics(test["beat_sp500"], test_proba)
        _, _, sp_static = _decile_spread(test, test_proba)
        summary.append({
            "feature_set": set_name,
            "n_feats": len(feats),
            "static_auc": m_static["roc_auc"],
            "static_spread_pp": sp_static * 100 if not np.isnan(sp_static) else np.nan,
            "wf_mean_auc": wf["auc"].mean() if not wf.empty else np.nan,
            "wf_mean_spread_pp": wf["spread_pp"].mean() if not wf.empty else np.nan,
        })

    print("\n" + "=" * 70)
    print("FEATURE SET COMPARISON SUMMARY")
    print("=" * 70)
    print(pd.DataFrame(summary).to_string(index=False))