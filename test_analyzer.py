# test_analyzer.py
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import warnings
import logging
warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)
logging.getLogger("yfinance_cache").setLevel(logging.CRITICAL)

import time
import traceback
import pandas as pd
import numpy as np

from moatcheck import fetch, compute_big5
from moatcheck.valuation import analyze_ticker_safe
from moatcheck.ml_features import (
    ML_FEATURES_14,
    compute_ml_features,
    predict_beat_sp500_prob,
    ml_score_band,
)

# Same list as test_screener.py so the two tables line up ticker-for-ticker
TEST_TICKERS = ["MSFT", "AAPL", "KO", "NVDA", "HRMY", "ASIC", "AGLM", "APMD", "ALL"]


def _ml_for_ticker(ticker: str) -> tuple[str, str, str]:
    """Compute the Analyzer's ML Score via the exact same path as render_analyzer:
    fetch -> compute_big5 -> GAAP P/E -> 10y price history -> compute_ml_features -> predict."""
    try:
        import yfinance as yf

        fin = fetch(ticker, light=False, persist=False)
        if fin is None or fin.eps.empty:
            return "n/a", "no financials", ""

        big5 = compute_big5(fin)

        # GAAP P/E, same fallback the Analyzer uses
        pe = fin.pe_ratio_ttm
        if pe is None and getattr(fin, "current_price", None):
            eps_last = fin.eps.dropna().iloc[-1] if not fin.eps.dropna().empty else None
            if eps_last is not None and eps_last > 0:
                pe = float(fin.current_price) / float(eps_last)
        if pe is None or not (0 < float(pe) <= 100):
            return "n/a", f"P/E gate ({pe})", ""

        price_hist = None
        try:
            h = yf.Ticker(ticker).history(period="10y")
            if not h.empty:
                h.index = h.index.tz_localize(None)
                price_hist = h["Close"].dropna().sort_index()
        except Exception:
            pass

        feats = compute_ml_features(fin, big5, float(pe), price_history=price_hist)
        n_missing = sum(1 for k in ML_FEATURES_14 if feats.get(k) is None or pd.isna(feats.get(k)))
        prob = predict_beat_sp500_prob(feats) * 100
        band, _ = ml_score_band(prob)
        return f"{prob:.1f}", f"{len(ML_FEATURES_14) - n_missing}/14 feats", band
    except Exception as e:
        return "ERR", f"{type(e).__name__}: {e}", ""


def main() -> None:
    print("🚀 Test Analyzer — verify value_price + ML Score")
    print(f"Tickers: {TEST_TICKERS}")
    print("=" * 140)
    hdr = (
        f"{'Ticker':<8} | {'Price':<10} | {'Value':<12} | {'MOS':<12} | "
        f"{'ModelGrowth':<11} | {'GrowthSrc':<28} | {'ML':<6} | {'Band':<13} | {'ML detail':<14} | Error"
    )
    print(hdr)
    print("-" * 140)

    t0 = time.time()
    for t in TEST_TICKERS:
        try:
            # 1) Analyzer path (valuation)
            r = analyze_ticker_safe(
                t,
                time_horizon="10y",
                discount_rate=0.15,
                mos=0.5,
                valuation_method="model",
                include_ml=False,
            )

            # 2) ML Score (same path as render_analyzer)
            ml_s, ml_detail, band = _ml_for_ticker(t)

            if r.error and r.value_price is None and r.score is None:
                print(f"{t:<8} | ERROR: {r.error}")
                continue

            price_s = f"${r.stock_price:.2f}" if r.stock_price else "n/a"
            value_s = f"${r.value_price:.2f}" if r.value_price else "n/a"
            mos_s = f"${r.mos_price:.2f}" if r.mos_price else "n/a"
            growth_s = f"{r.growth_rate:.4f}" if r.growth_rate is not None else "n/a"
            src = (r.growth_source or "")[:28]
            err = (r.error or "")[:40]

            print(
                f"{r.ticker:<8} | {price_s:<10} | {value_s:<12} | {mos_s:<12} | "
                f"{growth_s:<11} | {src:<28} | {ml_s:<6} | {band:<13} | {ml_detail:<14} | {err}"
            )
        except Exception as e:
            print(f"{t:<8} | CRASH: {type(e).__name__}: {e}")
            traceback.print_exc()

    print("-" * 140)
    print(f"✅ Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()