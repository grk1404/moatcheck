# test_analyzer.py
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import warnings
import logging
warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)
logging.getLogger("yfinance_cache").setLevel(logging.CRITICAL)

import pandas as pd
from moatcheck import fetch, compute_big5
#from moatcheck.valuation import get_model_growth, calculate_intrinsic_value, eps_median_growth
from moatcheck.valuation import analyze_ticker_safe

# Tickers must match test_screener.py
TEST_TICKERS = ["MSFT", "AAPL", "KO", "NVDA", "HRMY", "ASIC", "AGLM", "APMD", "ALL"]


def analyze_via_analyzer_path(ticker: str, discount_rate: float = 0.15, mos: float = 0.5):
    r = analyze_ticker_safe(
        ticker,
        time_horizon="10y",
        discount_rate=discount_rate,
        mos=mos,
        valuation_method="model",
        include_ml=False,
    )
    if r.error and r.value_price is None and r.score is None:
        return {"ticker": ticker, "error": r.error}
    return {
        "ticker": r.ticker,
        "price": r.stock_price,
        "value_price": r.value_price,
        "mos_price": r.mos_price,
        "growth_source": r.growth_source,
        "model_growth": r.growth_rate,
        "raw_eps": r.current_eps,
        "method": r.method,
    }


def main():
    print("🚀 Test Analyzer — verify value_price")
    print(f"Tickers: {TEST_TICKERS}")
    print("=" * 110)
    print(f"{'Ticker':<8} | {'Price':<10} | {'Value':<12} | {'MOS':<12} | {'GrowthSrc':<30} | {'ModelG'}")
    print("-" * 110)

    for t in TEST_TICKERS:
        r = analyze_via_analyzer_path(t)
        if r.get("error"):
            print(f"{t:<8} | {r['error']}")
            continue
        price_s = f"${r['price']:.2f}" if r.get('price') else "n/a"
        value_s = f"${r['value_price']:.2f}" if r.get('value_price') else "n/a"
        mos_s = f"${r['mos_price']:.2f}" if r.get('mos_price') else "n/a"
        growth_s = f"{r.get('model_growth', 0):.4f}" if r.get('model_growth') else "n/a"
        print(f"{r['ticker']:<8} | {price_s:<10} | {value_s:<12} | {mos_s:<12} | "
              f"{r.get('growth_source', ''):<30} | {growth_s}")


if __name__ == "__main__":
    main()