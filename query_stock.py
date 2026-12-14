# query_stock.py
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
warnings.simplefilter("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)
logging.getLogger("yfinance_cache").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", module="yfinance_cache")
warnings.filterwarnings("ignore", module="yfinance")
warnings.filterwarnings("ignore", message=".*The 'generic' unit for NumPy timedelta.*")

from moatcheck import fetch, compute_big5

CSV = Path("data/ml_training_data.csv")
FEATURES = ["roic_5y", "eps_5y", "fcf_5y", "sales_5y", "pe"]
K = 30

# ============================================================
# Build the KNN index once
# ============================================================
_hist = None
_scaler = None
_knn = None


def _ensure_index():
    global _hist, _scaler, _knn
    if _knn is not None:
        return
    _hist = pd.read_csv(CSV).dropna()
    _hist = _hist[_hist["pe"] > 0]
    _hist = _hist[_hist["pe"] <= 100]

    _scaler = StandardScaler()
    X = _scaler.fit_transform(_hist[FEATURES])

    _knn = NearestNeighbors(n_neighbors=K, metric="euclidean")
    _knn.fit(X)


# ============================================================
# Core lookup: given a feature vector, return historical analog stats
# ============================================================
def lookup_historical(roic, eps_g, fcf_g, sales_g, pe):
    _ensure_index()

    query = pd.DataFrame([{
        "roic_5y": roic, "eps_5y": eps_g, "fcf_5y": fcf_g,
        "sales_5y": sales_g, "pe": pe,
    }])
    q = _scaler.transform(query[FEATURES])
    distances, indices = _knn.kneighbors(q)
    neighbors = _hist.iloc[indices[0]]

    rets = neighbors["forward_3y_return"]
    return {
        "avg_return":      float(rets.mean()),
        "median_return":   float(rets.median()),
        "p25_return":      float(rets.quantile(0.25)),
        "p75_return":      float(rets.quantile(0.75)),
        "beat_rate":       float(neighbors["beat_sp500"].mean()),
        "n_neighbors":     int(len(neighbors)),
        "avg_distance":    float(distances[0].mean()),
        "years":           sorted(neighbors["year"].unique().tolist()),
        "tickers":         sorted(neighbors["ticker"].unique().tolist())[:10],
    }


# ============================================================
# Convenience: fetch a ticker, extract current metrics, do the lookup
# ============================================================
def lookup_ticker(ticker):
    fin = fetch(ticker, light=False, persist=False)
    if fin is None or fin.eps.empty:
        return {"error": "no financials"}

    big5 = compute_big5(fin)
    roic_5y  = big5.roic.values.get(5) or 0.0
    eps_5y   = big5.eps.values.get(5) or 0.0
    fcf_5y   = big5.fcf.values.get(5) or 0.0
    sales_5y = big5.sales.values.get(5) or 0.0

    # --- Compute P/E ourselves (fin.pe_ratio_ttm is unreliable) ---
    # Use the most recent positive EPS from the fin.eps series
    pe = 0.0
    current_price = fin.current_price or 0.0
    if current_price > 0 and not fin.eps.empty:
        last_eps = float(fin.eps.iloc[-1])
        if last_eps > 0:
            pe = current_price / last_eps

    if pe <= 0 or pe > 100:
        return {
            "error": f"PE invalid (price=${current_price:.2f}, eps=${float(fin.eps.iloc[-1]) if not fin.eps.empty else 0:.2f})"
        }

    if pe <= 0 or pe > 100:
        return {"error": f"PE invalid ({pe:.1f})"}

    result = lookup_historical(roic_5y, eps_5y, fcf_5y, sales_5y, pe)
    result.update({
        "ticker": ticker,
        "roic_5y": roic_5y,
        "eps_5y": eps_5y,
        "fcf_5y": fcf_5y,
        "sales_5y": sales_5y,
        "pe": pe,
    })
    return result


# ============================================================
# Pretty printer
# ============================================================
def print_result(ticker):
    r = lookup_ticker(ticker)
    if "error" in r:
        print(f"\n{ticker}: ❌ {r['error']}")
        return

    print(f"\n{'=' * 70}")
    print(f"  {ticker}")
    print(f"{'=' * 70}")
    print(f"  Current metrics:")
    print(f"    ROIC_5y  : {r['roic_5y']:>+.2%}")
    print(f"    EPS_5y   : {r['eps_5y']:>+.2%}")
    print(f"    FCF_5y   : {r['fcf_5y']:>+.2%}")
    print(f"    Sales_5y : {r['sales_5y']:>+.2%}")
    print(f"    PE       : {r['pe']:.1f}")
    print(f"\n  Historical analogs (K={r['n_neighbors']}):")
    print(f"    Avg 3yr return     : {r['avg_return']:+.1%}")
    print(f"    Median 3yr return  : {r['median_return']:+.1%}")
    print(f"    Range (P25–P75)    : {r['p25_return']:+.1%} to {r['p75_return']:+.1%}")
    print(f"    Beat S&P rate      : {r['beat_rate']:.1%}")
    print(f"    Avg distance       : {r['avg_distance']:.2f}")
    print(f"    Spanning years     : {r['years'][0]}–{r['years'][-1]}")
    print(f"    Similar tickers    : {', '.join(r['tickers'])}")


if __name__ == "__main__":
    for t in ["HRMY", "MSFT", "KO", "NVDA", "AAPL"]:
        try:
            print_result(t)
        except Exception as e:
            print(f"\n{t}: ❌ {type(e).__name__}: {e}")