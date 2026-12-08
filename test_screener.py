import sys
import time
import pandas as pd
from screener import analyze_ticker, _load_screener_cache, MIN_SCREENER_SCORE

import warnings
import logging
warnings.filterwarnings('ignore')
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)

def main():
    print("🚀 Starting Standalone Screener Tester...")

    # 1. Load the universe cache (this is what the app reads)
    try:
        df = pd.read_csv("data/screener_universe_v2.csv")
    except FileNotFoundError:
        print("❌ Error: data/screener_universe_v2.csv not found. Run the universe build in the app first.")
        return

    # Clean up the NaN quote types just like the app does
    df["quote_type"] = df["quote_type"].fillna("").astype(str)
    df.loc[df["quote_type"].str.lower() == "nan", "quote_type"] = ""

    # Filter to equities (mimicking the app's basic filter)
    equities = df[df["quote_type"].isin(["", "EQUITY", "EQUITY "])]
    
    print(f"📊 Loaded {len(df):,} total tickers, {len(equities):,} are potential equities.")

    # 2. Pick a sample to test
    # You can change this to test specific tickers: ["ASA", "TSM", "GGAL", "CRWD", "AAPL", "MSFT"]
    #test_tickers = ["ASA", "TSM", "GGAL", "BBIO", "RBRK", "SFM", "SKWD", "AGBK", "PAYP", "CDE", "AAPL", "MSFT"]
    test_tickers = ["JCAP","HRMY", "MU", "MSFT", "NP", "SNDK", "RDDT","AGBK", "FLOC", "SKWD", "ALNY", "GRND", "MIAX", "PGY", "LYFT"]

    # "SMA", "JCAP", "RNG", "SNDA", "IP", "PTRN", "RELY", "SYM",
    # "TOST", "CRCL", "DEC", "CRWD", "CTRI", "SUPN", "TBBB", "BCRX",
    # "LITE", "MRP", "CZR", "SITM", "TPG", "WSC", "AHR", "BILI",
    # "BLLN", "IHS", "IREN", "QTWO", "QXO", "CROX", "ESTC", "HBNB",
    # "HUBS", "VNOM", "KLAR", 
    
    # If you want to test the first 20 from the universe instead, uncomment this:
    # test_tickers = equities["ticker"].head(20).tolist()

    print(f"🔍 Testing {len(test_tickers)} tickers...\n")
    print(f"{'Ticker':<8} | {'Score':<6} | {'Verdict':<10} | {'Price':<9} | {'Value':<9} | {'Error Reason'}")
    print("-" * 95)

    start_time = time.time()
    
    for ticker in test_tickers:
        # Call the exact same function the app calls
        row = analyze_ticker(ticker, thresholds=None, time_horizon="10y")
        
        if row is None:
            # This means the taxonomy check dropped it, or the score was too low
            print(f"{ticker:<8} | {'-':<6} | {'DROPPED':<10} | {'-':<9} | {'-':<9} | {'Filtered out (Score < 5 or IFRS)'}")
            continue

        # Format the output
        score = f"{row.score:.1f}" if row.score is not None else "n/a"
        price = f"${row.stock_price:.2f}" if row.stock_price else "n/a"
        value = f"${row.value_price:.2f}" if row.value_price else "n/a"
        error = row.error if row.error else ""
        
        print(f"{row.ticker:<8} | {score:<6} | {row.verdict:<10} | {price:<9} | {value:<9} | {error}")

    elapsed = time.time() - start_time
    print("-" * 95)
    print(f"✅ Test completed in {elapsed:.2f} seconds.\n")

if __name__ == "__main__":
    main()