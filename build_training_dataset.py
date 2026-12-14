# build_training_dataset.py
import os
os.environ["PYTHONWARNINGS"] = "ignore"

# --- ALL IMPORTS FIRST ---
import sys
import time
import warnings
import logging
from pathlib import Path
from io import StringIO

import pandas as pd
import requests
import yfinance as yf
from moatcheck import fetch, compute_big5

# --- THEN SUPPRESS WARNINGS ---
warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)
logging.getLogger("yfinance_cache").setLevel(logging.CRITICAL)
logging.captureWarnings(False)

HISTORY_PERIOD = "30y"
OUTPUT_CSV = Path("data/ml_training_data.csv")


# ============================================================
# S&P 500 TICKER LIST
# ============================================================
def get_sp500_tickers():
    print("Fetching S&P 500 ticker list from Wikipedia...")
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        tables = pd.read_html(StringIO(response.text))
        df = tables[0]
        tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
        print(f"✅ Found {len(tickers)} S&P 500 tickers.")
        return tickers
    except Exception as e:
        print(f"❌ Failed to fetch S&P 500 list: {e}")
        sys.exit(1)


# ============================================================
# CHECKPOINT (resume on restart)
# ============================================================
def load_existing_data():
    if OUTPUT_CSV.exists():
        df = pd.read_csv(OUTPUT_CSV)
        return df, set(df["ticker"].unique())
    return pd.DataFrame(), set()


# ============================================================
# CORE FEATURE LOGIC
# ============================================================
def calc_cagr(series, years=5):
    """Return CAGR or None if base is invalid or history is too short."""
    if series is None or len(series) < years + 1:
        return None
    start_val = series.iloc[-(years + 1)]
    end_val = series.iloc[-1]
    if pd.isna(start_val) or pd.isna(end_val):
        return None
    if start_val <= 0 or end_val <= 0:
        return None
    return (end_val / start_val) ** (1 / years) - 1


def compute_row(fin, year, price_t0):
    """Return (dict_of_features, 'OK') or (None, reason) if row is invalid."""
    # Rule 1: Capex & OCF are mandatory
    if fin.capex is None or fin.capex.empty:
        return None, "capex missing"
    if fin.operating_cash_flow is None or fin.operating_cash_flow.empty:
        return None, "ocf missing"

    eps_full = fin.eps.dropna()
    rev_full = fin.revenue.dropna()

    # Rule 2: Align OCF and Capex by index, then derive FCF
    aligned = pd.concat(
        [fin.operating_cash_flow, fin.capex], axis=1, keys=["ocf", "capex"]
    ).dropna()
    if aligned.empty:
        return None, "fcf align empty"
    fcf_full = aligned["ocf"] - aligned["capex"].abs()

    # Rule 3: ROIC from big5 (validated source)
    big5 = compute_big5(fin)
    roic_full = getattr(big5, "roic_by_year", None)
    if roic_full is not None:
        roic_full = roic_full.dropna()

    # Rule 4: As-of slice
    eps_asof = eps_full[eps_full.index <= year]
    rev_asof = rev_full[rev_full.index <= year]
    fcf_asof = fcf_full[fcf_full.index <= year]
    roic_asof = roic_full[roic_full.index <= year] if roic_full is not None else None

    if roic_asof is None or len(roic_asof) < 5:
        got = len(roic_asof) if roic_asof is not None else 0
        return None, f"roic_asof < 5 yrs (got {got})"

    # Rule 5: Compute the metrics
    eps_g = calc_cagr(eps_asof)
    sales_g = calc_cagr(rev_asof)
    fcf_g = calc_cagr(fcf_asof)
    roic = roic_asof.tail(5).mean()

    if eps_g is None:
        return None, "eps_g is None (negative/insufficient base)"
    if sales_g is None:
        return None, "sales_g is None"
    if fcf_g is None:
        return None, "fcf_g is None"

    # Rule 6: Clamp outliers
    if abs(roic) > 1.0:
        return None, f"roic outlier ({roic:.2f})"
    if abs(eps_g) > 2.0 or abs(fcf_g) > 2.0 or abs(sales_g) > 3.0:
        return None, "cagr outlier"

    # Rule 7: P/E requires positive EPS
    if len(eps_asof) == 0:
        return None, "no EPS at year"
    current_eps = eps_asof.iloc[-1]
    if current_eps <= 0:
        return None, f"negative EPS (${current_eps:.2f})"
    pe = price_t0 / current_eps

    return {
        "eps_5y": float(eps_g),
        "sales_5y": float(sales_g),
        "fcf_5y": float(fcf_g),
        "roic_5y": float(roic),
        "pe": float(pe),
    }, "OK"


# ============================================================
# MAIN
# ============================================================
def main():
    tickers = get_sp500_tickers()
    existing_df, completed = load_existing_data()

    if completed:
        print(f"♻️ Resuming. Skipping {len(completed)} tickers already processed.")
        tickers = [t for t in tickers if t not in completed]

    if not tickers:
        print("🎉 All tickers already processed!")
        return

    results = existing_df.to_dict("records") if not existing_df.empty else []

    # Tracking
    stats = {"kept": 0, "skipped": 0}
    skip_reasons = {}

    for idx, ticker in enumerate(tickers):
        print(f"[{idx+1}/{len(tickers)}] {ticker}...", end=" ")
        rows_added = 0

        try:
            fin = fetch(ticker, light=False, persist=False)

            if fin is None or fin.eps.empty or len(fin.eps) < 6:
                print("❌ no EPS history")
                stats["skipped"] += 1
                skip_reasons["no EPS history"] = skip_reasons.get("no EPS history", 0) + 1
                continue

            hist = yf.Ticker(ticker).history(period=HISTORY_PERIOD)
            if hist.empty:
                print("❌ no price history")
                stats["skipped"] += 1
                skip_reasons["no price history"] = skip_reasons.get("no price history", 0) + 1
                continue
            hist.index = hist.index.tz_localize(None)

            # Iterate years (need 5yr history + 3yr forward return)
            for i in range(5, len(fin.eps) - 3):
                year = fin.eps.index[i]
                try:
                    target_date = pd.Timestamp(f"{year}-12-31")
                    closest_idx = hist.index.get_indexer([target_date], method="nearest")[0]

                    if closest_idx == -1 or closest_idx + 756 >= len(hist):
                        continue

                    price_t0 = hist["Close"].iloc[closest_idx]
                    price_t3 = hist["Close"].iloc[closest_idx + 756]
                    forward_return = (price_t3 - price_t0) / price_t0

                    if pd.isna(forward_return) or abs(forward_return) > 5.0:
                        continue

                    row, reason = compute_row(fin, year, price_t0)
                    if row is None:
                        skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                        continue

                    beat_market = 1 if forward_return > 0.30 else 0
                    results.append({
                        "ticker": ticker,
                        "year": year,
                        "roic_5y": row["roic_5y"],
                        "eps_5y": row["eps_5y"],
                        "fcf_5y": row["fcf_5y"],
                        "sales_5y": row["sales_5y"],
                        "pe": row["pe"],
                        "forward_3y_return": float(forward_return),
                        "beat_sp500": beat_market,
                    })
                    rows_added += 1
                except Exception:
                    continue

            print(f"✅ {rows_added} rows")
            stats["kept"] += 1

            # Checkpoint after every ticker
            pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)

        except Exception as e:
            print(f"❌ FAILED {ticker}: {type(e).__name__}: {e}")
            stats["skipped"] += 1

        time.sleep(0.5)

    print(f"\n{'=' * 60}")
    print(f"🎉 DONE — {len(results)} total rows")
    print(f"   Tickers kept   : {stats['kept']}")
    print(f"   Tickers skipped: {stats['skipped']}")
    if skip_reasons:
        print(f"\n   Skip reason breakdown:")
        for reason, count in sorted(skip_reasons.items(), key=lambda x: -x[1]):
            print(f"     {count:5d}  {reason}")


if __name__ == "__main__":
    main()