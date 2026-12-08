import sys
import time
import warnings
import pandas as pd
from screener import analyze_ticker

# Suppress the yfinance_cache / numpy warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# The exact list of "Unknown" tickers from your screener output
UNKNOWN_TICKERS = [
    "ASA", "GGAL", "TSM", "BBIO", "RBRK", "SFM", "SKWD", "AGBK", "PAYP", "CDE",
    "SBS", "CDLR", "LB", "SECZ", "ENLT", "RCI", "CSTM", "DAVE", "GMAB", "NTNX",
    "HG", "KSPI", "NP", "ELVN", "FLOC", "IESC", "LRN", "LUXE", "RDDT", "ALNY",
    "FSM", "PSLV", "TGS", "VVVV", "ALL-PH", "FOUR", "INCY", "LNG", "QFIN", "TMDX",
    "AZZ", "GRND", "HRMY", "PBR", "PBR-A", "RNR", "SNDK", "APA", "DUOL", "LMB",
    "ODD", "RIGL", "TASK", "AKO-A", "AKO-B", "ALAB", "BBAR", "BULL", "HBM", "LFTO",
    "TTD", "USLM", "BCAL", "IAM", "IHG", "MIAX", "NMM", "OSK", "PGY", "SMA",
    "BYD", "JCAP", "LGN", "MSGE", "PENG", "RDY", "RNG", "SNDA", "WLFC", "BELFA",
    "BELFB", "BMA", "CEF", "GORO", "IP", "PTRN", "RELY", "SYM", "TME", "TOST",
    "BIPC", "ELE", "PRIM", "SFD", "SKYW", "AFRM", "AUPH", "CRCL", "DEC", "DOCN",
    "FMS", "HGTY", "MELI", "MWH", "NU", "SCZM", "SLRC", "TBBB", "TTAM", "WING",
    "AII", "CRWD", "CTRI", "EAT", "KYIV", "PHYS", "SUPN", "TCOM", "WSE", "ALH",
    "AMCR", "APPN", "ASM", "ASTS", "ARX", "BCRX", "EXK", "EZPW", "GEN", "GTM",
    "ITRI", "LITE", "MRP", "NOW", "OIG", "PRVA", "PSIX", "QBTS", "ANAB", "APLD",
    "AVPT", "AZUL", "BIP", "CRC", "CZR", "DJCO", "IFS", "MNR", "ONDS", "SITM",
    "SON", "SPCX", "TPG", "UNIT", "VERX", "WSC", "AAUC", "AHR", "APG", "AVAV",
    "BAM", "BLLN", "CLBT", "CMPR", "GIL", "IHS", "IREN", "NYAX", "QTWO", "QXO",
    "RRC", "ARHS", "CROX", "DCBO", "CVLT", "DAL", "EIX", "ESTC", "FRPT", "GOOS",
    "GSK", "HBNB", "HUBS", "IMAX", "L", "NUTX", "PNFP", "RHLD", "TGB", "VNOM",
    "ACEL", "AMTM", "ARMK", "DDOG", "EROK", "GDDY", "GOLD", "KLAR", "LYFT",
    "MDA", "MOD", "MTSI", "OPY", "PANW", "SM", "SOUN", "SPG", "UPWK", "XERS",
    "MELI", "NOW", "CRWD", "OSK", "DAL", "MSFT", "AAPL", "TSM",
]

def main():
    print("🚀 Starting Unknown Ticker Diagnostics...")
    
    results = []
    start_time = time.time()
    
    for i, ticker in enumerate(UNKNOWN_TICKERS, 1):
        sys.stdout.write(f"\rTesting {i}/{len(UNKNOWN_TICKERS)}: {ticker}...        ")
        sys.stdout.flush()
        
        row = analyze_ticker(ticker, thresholds=None, time_horizon="10y")
        
        if row is None:
            results.append({
                "ticker": ticker,
                "company": "N/A",
                "score": None,
                "verdict": "DROPPED",
                "price": None,
                "value_price": None,
                "error": "Filtered out (Score < 5 or IFRS)"
            })
            continue
            
        results.append({
            "ticker": row.ticker,
            "company": row.company,
            "score": row.score,
            "verdict": row.verdict,
            "price": row.stock_price,
            "value_price": row.value_price,
            "error": row.error if row.error else ""
        })

    print("\n\n✅ Test completed. Writing to data/unknown_diagnostics.csv...")
    
    # Save to CSV
    df_out = pd.DataFrame(results)
    # Use a Path object just in case, though string works fine
    df_out.to_csv("data/unknown_diagnostics.csv", index=False)
    
    elapsed = time.time() - start_time
    print(f"Done in {elapsed:.2f} seconds.")
    print(f"Total tickers: {len(df_out)}")
    print(f"Unknown with 'Negative or missing EPS': {len(df_out[df_out['error'].str.contains('Negative', na=False)])}")
    print(f"Unknown with 'Intrinsic value > 5x': {len(df_out[df_out['error'].str.contains('5x', na=False)])}")
    print(f"Resolved (BUY/WATCH/AVOID): {len(df_out[df_out['verdict'].isin(['BUY', 'WATCH', 'AVOID'])])}")

if __name__ == "__main__":
    main()