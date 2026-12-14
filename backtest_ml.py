# backtest_ml.py
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import warnings
import logging
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

CSV = Path("data/ml_training_data.csv")
FEATURES = ["roic_5y", "eps_5y", "fcf_5y", "sales_5y", "pe"]


def load_and_clean():
    df = pd.read_csv(CSV).dropna()
    df = df[df["pe"] > 0]
    df = df[df["pe"] <= 100]
    return df


# ============================================================
# TEST 1: TIME-SERIES SPLIT
# ============================================================
def test_time_split(df):
    print("\n" + "=" * 70)
    print("TEST 1: Time-Series Split (train on old, test on new)")
    print("=" * 70)

    train = df[df["year"] <= 2019]
    test  = df[df["year"] >= 2020]

    print(f"Train: {len(train)} rows (years {train['year'].min()}-{train['year'].max()})")
    print(f"Test : {len(test)} rows (years {test['year'].min()}-{test['year'].max()})")
    print(f"Train class balance: {train['beat_sp500'].mean():.1%} positive")
    print(f"Test  class balance: {test['beat_sp500'].mean():.1%} positive")

    X_train, y_train = train[FEATURES], train["beat_sp500"]
    X_test,  y_test  = test[FEATURES],  test["beat_sp500"]

    clf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=10,
        random_state=42, class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, proba)
    base = y_test.mean()

    print(f"\n  Train accuracy: {accuracy_score(y_train, clf.predict(X_train)):.2%}")
    print(f"  Test  accuracy: {acc:.2%}  (baseline: {base:.2%})")
    print(f"  Test  AUC     : {auc:.3f}")
    print(f"  Edge over base: {(acc - base) * 100:+.1f} percentage points")

    if acc > base + 0.02:
        print("  ✅ Model has real out-of-time predictive edge")
    else:
        print("  ❌ Model is not better than class prior out-of-time")

    return clf


# ============================================================
# TEST 2: BASELINE COMPARISON
# ============================================================
def test_baselines(df):
    print("\n" + "=" * 70)
    print("TEST 2: ML vs Simple Heuristics")
    print("=" * 70)

    # Use the same train/test split as Test 1
    train = df[df["year"] <= 2019]
    test  = df[df["year"] >= 2020]

    # --- Baseline 1: Buy lowest P/E decile ---
    pe_threshold = train["pe"].quantile(0.10)
    low_pe_test = test[test["pe"] <= pe_threshold]
    if len(low_pe_test) > 0:
        base1 = low_pe_test["beat_sp500"].mean()
        print(f"\n  Baseline 1 — Lowest P/E decile (≤ {pe_threshold:.1f}):")
        print(f"    {len(low_pe_test)} rows, {base1:.1%} beat S&P (vs {test['beat_sp500'].mean():.1%} overall)")

    # --- Baseline 2: Buy highest ROIC decile ---
    roic_threshold = train["roic_5y"].quantile(0.90)
    high_roic_test = test[test["roic_5y"] >= roic_threshold]
    if len(high_roic_test) > 0:
        base2 = high_roic_test["beat_sp500"].mean()
        print(f"\n  Baseline 2 — Highest ROIC decile (≥ {roic_threshold:.2%}):")
        print(f"    {len(high_roic_test)} rows, {base2:.1%} beat S&P")

    # --- ML model ---
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=10,
        random_state=42, class_weight="balanced",
    )
    clf.fit(train[FEATURES], train["beat_sp500"])

    test_proba = clf.predict_proba(test[FEATURES])[:, 1]
    ml_top_decile = test.iloc[np.argsort(-test_proba)[:len(test)//10]]
    ml_bottom_decile = test.iloc[np.argsort(-test_proba)[-len(test)//10:]]

    print(f"\n  ML — Top decile (highest BUY probability):")
    print(f"    {len(ml_top_decile)} rows, {ml_top_decile['beat_sp500'].mean():.1%} beat S&P")
    print(f"\n  ML — Bottom decile (lowest BUY probability):")
    print(f"    {len(ml_bottom_decile)} rows, {ml_bottom_decile['beat_sp500'].mean():.1%} beat S&P")
    print(f"\n  ML top/bottom spread: "
          f"{(ml_top_decile['beat_sp500'].mean() - ml_bottom_decile['beat_sp500'].mean()) * 100:+.1f} pts")


# ============================================================
# TEST 3: TOP DECILE REAL RETURN
# ============================================================
def test_top_decile_return(df):
    print("\n" + "=" * 70)
    print("TEST 3: Actual Forward Returns — Top vs Bottom Decile")
    print("=" * 70)

    train = df[df["year"] <= 2019]
    test  = df[df["year"] >= 2020]

    clf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=10,
        random_state=42, class_weight="balanced",
    )
    clf.fit(train[FEATURES], train["beat_sp500"])

    test = test.copy()
    test["ml_proba"] = clf.predict_proba(test[FEATURES])[:, 1]

    test_sorted = test.sort_values("ml_proba", ascending=False)
    n = len(test_sorted) // 10

    top = test_sorted.head(n)
    bottom = test_sorted.tail(n)

    print(f"\n  Top 10% ({len(top)} rows):")
    print(f"    Avg forward 3yr return: {top['forward_3y_return'].mean():.2%}")
    print(f"    Median forward return : {top['forward_3y_return'].median():.2%}")
    print(f"    Worst return          : {top['forward_3y_return'].min():.2%}")
    print(f"    Best return           : {top['forward_3y_return'].max():.2%}")

    print(f"\n  Bottom 10% ({len(bottom)} rows):")
    print(f"    Avg forward 3yr return: {bottom['forward_3y_return'].mean():.2%}")
    print(f"    Median forward return : {bottom['forward_3y_return'].median():.2%}")

    spread = top["forward_3y_return"].mean() - bottom["forward_3y_return"].mean()
    print(f"\n  Spread (top avg − bottom avg): {spread * 100:+.1f} percentage points")

    if spread > 0.05:
        print("  ✅ Top decile beats bottom decile by >5pp — real signal")
    elif spread > 0:
        print("  ⚠️ Small positive spread — weak signal")
    else:
        print("  ❌ Top decile UNDERPERFORMS bottom — model is anti-predictive")


# ============================================================
# RUN ALL TESTS
# ============================================================
if __name__ == "__main__":
    df = load_and_clean()
    print(f"Loaded {len(df)} clean rows")
    print(f"Years: {df['year'].min()}-{df['year'].max()}")
    print(f"Positive rate: {df['beat_sp500'].mean():.1%}")

    test_time_split(df)
    test_baselines(df)
    test_top_decile_return(df)

    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    print("""
    If Test 1 shows positive edge AND Test 3 shows positive spread:
        → Model is real. Proceed to Path B (feature engineering, XGBoost).

    If Test 1 shows no edge OR Test 3 shows negative spread:
        → Model is overfit. Don't trust the 58% accuracy. Fix features first.

    If the simple heuristics (low PE / high ROIC) beat the ML model:
        → Skip ML entirely. Just use a simple screen. Simpler = better.
    """)