# historical_analysis.py
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import warnings
import logging
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

CSV = Path("data/ml_training_data.csv")
FEATURES = ["roic_5y", "eps_5y", "fcf_5y", "sales_5y", "pe"]


def load_clean():
    df = pd.read_csv(CSV).dropna()
    df = df[df["pe"] > 0]
    df = df[df["pe"] <= 100]
    return df


# ============================================================
# APPROACH 2: BINNED HISTORICAL STATISTICS
# ============================================================
def approach_2_binned(df):
    print("\n" + "=" * 78)
    print("APPROACH 2: BINNED HISTORICAL RETURNS")
    print("=" * 78)
    print("Question: For companies with these feature BINS, what was the actual 3yr return?\n")

    d = df.copy()
    d["roic_bin"] = pd.cut(d["roic_5y"], bins=[-1, 0, 0.10, 0.15, 0.20, 0.30, 1.0],
                           labels=["<0%", "0-10%", "10-15%", "15-20%", "20-30%", ">30%"])
    d["eps_bin"] = pd.cut(d["eps_5y"], bins=[-1, 0, 0.05, 0.10, 0.20, 2.0],
                          labels=["<0%", "0-5%", "5-10%", "10-20%", ">20%"])
    d["fcf_bin"] = pd.cut(d["fcf_5y"], bins=[-1, 0, 0.05, 0.10, 0.20, 2.0],
                          labels=["<0%", "0-5%", "5-10%", "10-20%", ">20%"])
    d["sales_bin"] = pd.cut(d["sales_5y"], bins=[-1, 0, 0.05, 0.10, 0.15, 1.0],
                            labels=["<0%", "0-5%", "5-10%", "10-15%", ">15%"])
    d["pe_bin"] = pd.cut(d["pe"], bins=[0, 15, 20, 30, 50, 100],
                         labels=["<15", "15-20", "20-30", "30-50", ">50"])

    # --- Individual metric effects ---
    print("--- Marginal effect of each metric ---\n")
    for bin_col in ["roic_bin", "eps_bin", "fcf_bin", "sales_bin", "pe_bin"]:
        table = d.groupby(bin_col, observed=True).agg(
            n=("forward_3y_return", "count"),
            avg_return=("forward_3y_return", "mean"),
            beat_rate=("beat_sp500", "mean"),
        ).reset_index()
        table = table[table["n"] >= 10]
        table["avg_return"] = table["avg_return"].map(lambda x: f"{x:+.1%}")
        table["beat_rate"] = table["beat_rate"].map(lambda x: f"{x:.1%}")
        print(f"  {bin_col.replace('_bin', '').upper()}:")
        print(f"  {table.to_string(index=False)}\n")

    # --- Combined effect: ROIC × PE (the two most important) ---
    print("--- Combined ROIC × PE (the two most important features) ---\n")
    table = d.groupby(["roic_bin", "pe_bin"], observed=True).agg(
        n=("forward_3y_return", "count"),
        avg_return=("forward_3y_return", "mean"),
        beat_rate=("beat_sp500", "mean"),
    ).reset_index()
    table = table[table["n"] >= 5]
    if not table.empty:
        table["avg_return"] = table["avg_return"].map(lambda x: f"{x:+.1%}")
        table["beat_rate"] = table["beat_rate"].map(lambda x: f"{x:.1%}")
        print(table.to_string(index=False))
    else:
        print("  (no ROIC × PE cells with ≥ 5 samples)")

    # --- Combined effect: all 4 metrics binned into just 2 buckets (good/bad) ---
    print("\n--- Composite score: how many of 4 metrics are 'good' vs. return ---\n")
    d["good_count"] = (
        (d["roic_5y"] >= 0.15).astype(int) +
        (d["eps_5y"] >= 0.10).astype(int) +
        (d["fcf_5y"] >= 0.10).astype(int) +
        (d["sales_5y"] >= 0.05).astype(int)
    )
    composite = d.groupby("good_count", observed=True).agg(
        n=("forward_3y_return", "count"),
        avg_return=("forward_3y_return", "mean"),
        beat_rate=("beat_sp500", "mean"),
    ).reset_index()
    composite["avg_return"] = composite["avg_return"].map(lambda x: f"{x:+.1%}")
    composite["beat_rate"] = composite["beat_rate"].map(lambda x: f"{x:.1%}")
    print(composite.to_string(index=False))
    print("\n  (good_count = how many of [ROIC≥15%, EPS≥10%, FCF≥10%, Sales≥5%] the stock meets)")


# ============================================================
# APPROACH 1: KNN LOOKUP
# ============================================================
def approach_1_knn(df):
    print("\n" + "=" * 78)
    print("APPROACH 1: KNN HISTORICAL LOOKUP")
    print("=" * 78)
    print("Question: For THIS EXACT stock, what did its 30 closest historical analogs return?\n")

    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES])

    knn = NearestNeighbors(n_neighbors=30, metric="euclidean")
    knn.fit(X)

    def lookup(roic, eps_g, fcf_g, sales_g, pe, label=""):
        query = pd.DataFrame([{
            "roic_5y": roic, "eps_5y": eps_g, "fcf_5y": fcf_g,
            "sales_5y": sales_g, "pe": pe,
        }])
        q_scaled = scaler.transform(query[FEATURES])
        distances, indices = knn.kneighbors(q_scaled)
        neighbors = df.iloc[indices[0]]
        returns = neighbors["forward_3y_return"]
        return {
            "label": label,
            "avg": returns.mean(),
            "median": returns.median(),
            "p25": returns.quantile(0.25),
            "p75": returns.quantile(0.75),
            "beat_rate": neighbors["beat_sp500"].mean(),
            "avg_dist": distances[0].mean(),
        }

    # Query several well-known profiles
    queries = [
        (0.25, 0.20, 0.15, 0.10, 20.0, "High quality, cheap (Buffett)" ),
        (0.25, 0.20, 0.15, 0.10, 50.0, "High quality, expensive (growth premium)"),
        (0.05, 0.02, 0.02, 0.02, 12.0, "Low quality, cheap (value trap?)"),
        (0.05, 0.02, 0.02, 0.02, 50.0, "Low quality, expensive (worst quadrant)"),
        (0.20, 0.15, 0.10, 0.10, 25.0, "Balanced compounder"),
        (0.15, 0.10, 0.10, 0.05, 18.0, "Boring but cheap (dividend profile)"),
    ]

    results = [lookup(*q) for q in queries]

    print(f"{'Profile':<42} {'Avg':>8} {'Med':>8} {'P25-P75':>14} {'Beat%':>7}")
    print("-" * 85)
    for r in results:
        print(f"{r['label']:<42} {r['avg']:>+7.1%} {r['median']:>+7.1%} "
              f"({r['p25']:>+5.1%},{r['p75']:>+6.1%}) {r['beat_rate']:>6.1%}")

    print("\n  (The 30 closest historical analogs in standardized feature space)")
    return scaler, knn


# ============================================================
# APPROACH 3: REGRESSION
# ============================================================
def approach_3_regression(df):
    print("\n" + "=" * 78)
    print("APPROACH 3: GRADIENT BOOSTING REGRESSION")
    print("=" * 78)
    print("Question: How much variance in forward returns do the Big 5 + PE explain?\n")

    # Clip extreme returns so a few 400%+ outliers don't dominate the loss
    y = df["forward_3y_return"].clip(-0.5, 1.5)
    X = df[FEATURES]

    model = GradientBoostingRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42,
    )
    r2 = cross_val_score(model, X, y, cv=5, scoring="r2")

    print(f"Cross-validated R²: {r2.mean():.4f} ± {r2.std():.4f}")
    if r2.mean() > 0.15:
        print("  ✅ Strong signal — features explain meaningful variance")
    elif r2.mean() > 0.05:
        print("  ⚠️ Weak signal — features explain some variance")
    else:
        print("  ❌ Almost no signal — features don't predict returns")

    model.fit(X, y)

    # Feature importances
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print(f"\n  Feature importances:")
    for k, v in imp.items():
        print(f"    {k:<12} {v:.3f}")

    # Predict for the same profiles as KNN
    print(f"\n  Predicted 3yr returns for well-known profiles:")
    queries = [
        (0.25, 0.20, 0.15, 0.10, 20.0, "High quality, cheap"),
        (0.25, 0.20, 0.15, 0.10, 50.0, "High quality, expensive"),
        (0.05, 0.02, 0.02, 0.02, 12.0, "Low quality, cheap"),
        (0.05, 0.02, 0.02, 0.02, 50.0, "Low quality, expensive"),
        (0.20, 0.15, 0.10, 0.10, 25.0, "Balanced compounder"),
        (0.15, 0.10, 0.10, 0.05, 18.0, "Boring but cheap"),
    ]
    for q in queries:
        pred = model.predict(pd.DataFrame([{
            "roic_5y": q[0], "eps_5y": q[1], "fcf_5y": q[2],
            "sales_5y": q[3], "pe": q[4],
        }]))[0]
        print(f"    {q[5]:<30}  predicted: {pred:+.1%}")

    return model, r2


# ============================================================
# SUMMARY COMPARISON
# ============================================================
def summary(df):
    print("\n" + "=" * 78)
    print("SUMMARY — Which approach best answers your question?")
    print("=" * 78)
    print("""
    Approach 2 (binned stats):
      ✅ Fully transparent — you can read every cell
      ✅ No overfitting — it's just raw historical averages
      ✅ No regime-change problem — every era is included
      ⚠️ Coarse — 5 bins per metric loses precision

    Approach 1 (KNN lookup):
      ✅ Directly answers "what happened to similar stocks?"
      ✅ Adapts to any query in the full feature space
      ✅ No training, no overfitting
      ⚠️ Depends on distance metric — bad if features aren't scaled well

    Approach 3 (regression):
      ✅ Gives a single expected-return number
      ✅ Feature importances show what matters most
      ⚠️ R² will be low (fundamentals are weak signals)
      ⚠️ Extrapolates poorly for stocks outside training distribution

    RECOMMENDATION:
      → Use Approach 2 to validate the concept.
      → Use Approach 1 in the Screener (per-stock historical analogs).
      → Use Approach 3 only if R² > 0.10.
    """)


if __name__ == "__main__":
    df = load_clean()
    print(f"Loaded {len(df)} rows, years {df['year'].min()}-{df['year'].max()}")
    print(f"Baseline forward 3yr return: {df['forward_3y_return'].mean():.1%}")
    print(f"Baseline beat rate: {df['beat_sp500'].mean():.1%}")

    approach_2_binned(df)
    approach_1_knn(df)
    approach_3_regression(df)
    summary(df)