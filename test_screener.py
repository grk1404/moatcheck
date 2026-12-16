
import streamlit as st
import warnings
import logging
warnings.filterwarnings('ignore')
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)
logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)

import sys
import time
import pandas as pd
from screener import analyze_ticker, _load_screener_cache, MIN_SCREENER_SCORE
import traceback


def main():
    print("🚀 Starting Standalone Screener Tester...")

    # 1. Load the universe cache
    try:
        df = pd.read_csv("data/screener_universe_v2.csv")
    except FileNotFoundError:
        print("❌ Error: data/screener_universe_v2.csv not found. Run the universe build in the app first.")
        return

    df["quote_type"] = df["quote_type"].fillna("").astype(str)
    df.loc[df["quote_type"].str.lower() == "nan", "quote_type"] = ""

    equities = df[df["quote_type"].isin(["", "EQUITY", "EQUITY "])]
    
    print(f"📊 Loaded {len(df):,} total tickers, {len(equities):,} are potential equities.")

    # 2. Pick a sample to test (Focusing on ones with positive EPS to trigger the ML model)
    #test_tickers = ["MSFT", "AAPL", "KO", "NVDA", "HRMY", "ASIC", "AGLM", "APMD", "ALL"]
    test_tickers = ["MSFT", "AGNC", "AIFU", "AVEX"]

    
    # 2. Pick a sample to test
    # You can change this to test specific tickers: ["ASA", "TSM", "GGAL", "CRWD", "AAPL", "MSFT"]
    #test_tickers = ["ASA", "TSM", "GGAL", "BBIO", "RBRK", "SFM", "SKWD", "AGBK", "PAYP", "CDE", "AAPL", "MSFT"]
    #test_tickers = ["MSFT", "AAPL", "KO", "NVDA"]
    #test_tickers = ["JCAP","HRMY", "MU", "MSFT", "NP", "SNDK", "RDDT","AGBK", "FLOC", "SKWD", "ALNY", "GRND", "MIAX", "PGY", "LYFT"]

    # "SMA", "JCAP", "RNG", "SNDA", "IP", "PTRN", "RELY", "SYM",
    # "TOST", "CRCL", "DEC", "CRWD", "CTRI", "SUPN", "TBBB", "BCRX",
    # "LITE", "MRP", "CZR", "SITM", "TPG", "WSC", "AHR", "BILI",
    # "BLLN", "IHS", "IREN", "QTWO", "QXO", "CROX", "ESTC", "HBNB",
    # "HUBS", "VNOM", "KLAR", 


    print(f"🔍 Testing {len(test_tickers)} tickers...\n")
    print(f"{'Ticker':<8} | {'Score':<6} | {'Verdict':<10} | {'Price':<9} | {'Value':<9} | {'ML Score':<9} | {'Error Reason'}")
    print("-" * 115)

    start_time = time.time()
    
    for ticker in test_tickers:
        try:
            # Call the exact same function the app calls
            row = analyze_ticker(
                ticker,
                thresholds=None,
                time_horizon="10y",
                discount_rate=0.15,
                mos=0.5,
            )
            
            if row is None:
                print(f"{ticker:<8} | {'-':<6} | {'DROPPED':<10} | {'-':<9} | {'-':<9} | {'-':<9} | {'Filtered out (Score < 5 or IFRS)'}")
                continue

            # Format the output
            score = f"{row.score:.1f}" if row.score is not None else "n/a"
            price = f"${row.stock_price:.2f}" if row.stock_price else "n/a"
            value = f"${row.value_price:.2f}" if row.value_price else "n/a"
            
            # Format the new ML score
            ml_score = f"{row.ml_score:.1f}%" if getattr(row, "ml_score", None) is not None else "n/a"
            
            error = row.error if row.error else ""
            
            print(f"{row.ticker:<8} | {score:<6} | {row.verdict:<10} | {price:<9} | {value:<9} | {ml_score:<9} | {error}")
            
        except Exception as e:
            print(f"{ticker:<8} | {'CRASH':<6} | {'-':<10} | {'-':<9} | {'-':<9} | {'-':<9} | {type(e).__name__}")
            traceback.print_exc()

    elapsed = time.time() - start_time
    print("-" * 115)
    print(f"✅ Test completed in {elapsed:.2f} seconds.\n")

if __name__ == "__main__":
    main()