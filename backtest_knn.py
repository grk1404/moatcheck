# backtest_knn.py
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import warnings
import logging
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

CSV = Path("data/ml_training_data.csv")
FEATURES = ["roic_5y", "eps_5y", "fcf_5y", "sales_5y", "pe"]
K = 30


def backtest_by_year(df):
    """
    For each row, find its K nearest neighbors EXCLUDING rows from the same ticker
    (to avoid trivially finding itself and its own twins).
    Then measure: does the neighbor's average return predict THIS row's return?
    """
    print("\n" + "=" * 78)
    print("KNN BACKTEST — cross-ticker, leave-one-ticker-out")
    print("=" * 78)
    print("For each row: find K nearest analogs from OTHER tickers.")
    print("Then compare predicted return vs actual return.\n")

    scaler = StandardScaler()
    X_all = scaler.fit_transform(df[FEATURES])

    results = []

    for i, row in df.iterrows():
        # Build a KNN index that excludes this ticker's own rows
        mask = df["ticker"] != row["ticker"]
        if mask.sum() < K:
            continue

        X_train = X_all[mask]
        train_df = df[mask]

        knn = NearestNeighbors(n_neighbors=K, metric="euclidean")
        knn.fit(X_train)

        q = X_all[i:i + 1]
        distances, indices = knn.kneighbors(q)
        neighbors = train_df.iloc[indices[0]]

        pred = neighbors["forward_3y_return"].mean()
        actual = row["forward_3y_return"]

        results.append({
            "ticker": row["ticker"],
            "year": row["year"],
            "predicted": pred,
            "actual": actual,
            "error": pred - actual,
            "beat_pred": neighbors["beat_sp500"].mean(),
            "beat_actual": row["beat_sp500"],
        })

    return pd.DataFrame(results)


def analyze(r):
    print(f"Analyzed {len(r)} rows (excluding tickers with < {K} peers)\n")

    # --- Prediction accuracy ---
    mae = r["error"].abs().mean()
    rmse = (r["error"] ** 2).mean() ** 0.5
    corr = r["predicted"].corr(r["actual"])

    print(f"Prediction error:")
    print(f"  MAE         : {mae:.2%}")
    print(f"  RMSE        : {rmse:.2%}")
    print(f"  Correlation : {corr:+.3f}  (predicted vs actual)")
    print()

    # --- Classification accuracy ---
    predicted_buy = r["beat_pred"] >= 0.5
    actual_win = r["beat_actual"] == 1
    agreement = (predicted_buy == actual_win).mean()

    print(f"Beat-S&P prediction:")
    print(f"  Agreement : {agreement:.1%}")
    print(f"  (baseline — always predict 1: {actual_win.mean():.1%})")
    print()

    # --- Top vs Bottom decile ---
    r = r.copy()
    r["decile"] = pd.qcut(r["predicted"], 10, labels=False, duplicates="drop")

    top = r[r["decile"] == 9]
    bottom = r[r["decile"] == 0]

    print(f"Top decile (highest predicted return):")
    print(f"  n            : {len(top)}")
    print(f"  Actual avg   : {top['actual'].mean():+.1%}")
    print(f"  Actual beat% : {top['beat_actual'].mean():.1%}")
    print()
    print(f"Bottom decile (lowest predicted return):")
    print(f"  n            : {len(bottom)}")
    print(f"  Actual avg   : {bottom['actual'].mean():+.1%}")
    print(f"  Actual beat% : {bottom['beat_actual'].mean():.1%}")
    print()
    spread = top["actual"].mean() - bottom["actual"].mean()
    print(f"Spread (top − bottom): {spread:+.1%}")

    if spread > 0.10:
        print("  ✅ STRONG: KNN decile signal is real and exploitable")
    elif spread > 0.03:
        print("  ⚠️ WEAK: Small positive edge, usable as tie-breaker")
    else:
        print("  ❌ NO EDGE: KNN does not differentiate winners from losers")

    # --- Year-by-year stability ---
    print(f"\n--- Year-by-year top vs bottom decile spread ---\n")
    print(f"{'Year':<6} {'n':>5} {'TopAvg':>9} {'BotAvg':>9} {'Spread':>9} {'Stable?':>9}")
    print("-" * 60)
    for year in sorted(r["year"].unique()):
        yr = r[r["year"] == year]
        if len(yr) < 20:
            continue
        yr = yr.copy()
        yr["decile"] = pd.qcut(yr["predicted"], 10, labels=False, duplicates="drop")
        top = yr[yr["decile"] == 9]
        bot = yr[yr["decile"] == 0]
        if len(top) < 2 or len(bot) < 2:
            continue
        spread_y = top["actual"].mean() - bot["actual"].mean()
        stable = "✅" if spread_y > 0 else "❌"
        print(f"{year:<6} {len(yr):>5} {top['actual'].mean():>+8.1%} "
              f"{bot['actual'].mean():>+8.1%} {spread_y:>+8.1%} {stable:>9}")

    print("\n  If 'Stable?' is ❌ for many years, the signal is regime-dependent.")
    print("  If 'Stable?' is ✅ for most years, the signal is robust.")


if __name__ == "__main__":
    df = pd.read_csv(CSV).dropna()
    df = df[(df["pe"] > 0) & (df["pe"] <= 100)]

    print(f"Loaded {len(df)} rows, {df['ticker'].nunique()} tickers")
    r = backtest_by_year(df)
    analyze(r)