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

import numpy as np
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

HISTORY_PERIOD = "max"
FORWARD_TRADING_DAYS = 756  # ~3 years
OUTPUT_CSV = Path("data/ml_training_data.csv")

EXPECTED_COLUMNS = [
    "ticker",
    "year",
    "t0_date",
    "t3_date",
    "roic_5y",
    "roic_10y",
    "roic_10y_min",
    "eps_5y",
    "eps_10y",
    "sales_5y",
    "sales_10y",
    "fcf_5y",
    "fcf_10y",
    "equity_5y",
    "equity_10y",
    "pe",
    "pe_vs_hist_median",
    "pe_vs_10y_median",
    "pe_pct_rank",
    "roic_trend",
    "eps_growth_accel",
    "sales_growth_accel",
    "forward_3y_return",
    "sp500_3y_return",
    "excess_3y_return",
    "beat_sp500",
]


# ============================================================
# SCHEMA GUARD
# ============================================================
def validate_schema(df):
    """Ensure DataFrame has all expected columns and consistent column order."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Schema mismatch in {OUTPUT_CSV}: missing columns {missing}")
    return df[EXPECTED_COLUMNS]


# ============================================================
# S&P 500 TICKER LIST & BENCHMARK HISTORY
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

def fetch_price_close(ticker_symbol, period=HISTORY_PERIOD):
    """Fetch sorted, deduplicated timezone-naive Close series, falling back to '30y' if needed."""
    hist = yf.Ticker(ticker_symbol).history(period=period)
    if hist.empty and period != "30y":
        hist = yf.Ticker(ticker_symbol).history(period="30y")
    if hist.empty:
        return None
    hist.index = hist.index.tz_localize(None)
    hist = hist[~hist.index.duplicated(keep="first")].sort_index()
    close = hist["Close"].dropna()
    return close if not close.empty else None

def get_sp500_history():
    print("Fetching ^GSPC benchmark history...")
    sp_close = fetch_price_close("^GSPC")
    if sp_close is None or sp_close.empty:
        print("❌ Failed to fetch ^GSPC history.")
        sys.exit(1)
    print(f"✅ Loaded ^GSPC history: {sp_close.index.min().date()} to {sp_close.index.max().date()}")
    return sp_close


def get_sp500_forward_return(sp_close, t0_date, t3_date):
    """Return S&P 500 return between exact stock t0_date and t3_date (nearest <= date)."""
    idx0 = sp_close.index.get_indexer([t0_date], method="pad")[0]
    idx3 = sp_close.index.get_indexer([t3_date], method="pad")[0]
    if idx0 == -1 or idx3 == -1 or idx3 <= idx0:
        return None
    sp_t0 = sp_close.iloc[idx0]
    sp_t3 = sp_close.iloc[idx3]
    if pd.isna(sp_t0) or pd.isna(sp_t3) or sp_t0 <= 0:
        return None
    return float((sp_t3 - sp_t0) / sp_t0)


# ============================================================
# CHECKPOINT (resume on restart)
# ============================================================
def load_existing_data():
    if OUTPUT_CSV.exists():
        df = pd.read_csv(OUTPUT_CSV)
        if df.empty:
            return pd.DataFrame(columns=EXPECTED_COLUMNS), set()
        df = validate_schema(df)
        return df, set(df["ticker"].unique())
    return pd.DataFrame(columns=EXPECTED_COLUMNS), set()


# ============================================================
# CORE FEATURE LOGIC
# ============================================================
def get_equity_series(fin):
    """Return equity Series if available on fin, else None."""
    for attr in ("equity", "shareholders_equity", "stockholders_equity", "book_value"):
        series = getattr(fin, attr, None)
        if isinstance(series, pd.Series) and not series.empty:
            return series.dropna()
    return None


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


def calc_optional_cagr(series, years=10, max_abs=2.0):
    """Return clamped CAGR as float or np.nan when history/base is insufficient or extreme."""
    val = calc_cagr(series, years=years)
    if val is None or pd.isna(val) or abs(val) > max_abs:
        return np.nan
    return float(val)


def calc_accel(series_asof, base_cagr, short_years=3):
    """Return (short_cagr - base_cagr) or np.nan if unavailable."""
    if base_cagr is None or pd.isna(base_cagr):
        return np.nan
    short_cagr = calc_cagr(series_asof, years=short_years)
    if short_cagr is None or pd.isna(short_cagr):
        return np.nan
    diff = float(short_cagr - base_cagr)
    return diff if abs(diff) <= 3.0 else np.nan


def build_annual_pe_series(eps_full, price_close):
    """Compute annual P/E once per ticker indexed by fiscal year."""
    records = {}
    for y, eps_val in eps_full.items():
        if pd.isna(eps_val) or eps_val <= 0:
            continue
        dt = pd.Timestamp(f"{int(y)}-12-31")
        pos = price_close.index.get_indexer([dt], method="pad")[0]
        if pos == -1:
            continue
        px = price_close.iloc[pos]
        if pd.isna(px) or px <= 0:
            continue
        pe_val = float(px / eps_val)
        if 0 < pe_val <= 150:
            records[y] = pe_val
    if not records:
        return pd.Series(dtype=float)
    return pd.Series(records, dtype=float).sort_index()


def compute_row(fin, year, price_t0, annual_pe_series):
    """Return (dict_of_features, 'OK') or (None, reason) if row is invalid."""
    # Rule 1: Capex & OCF are mandatory
    if fin.capex is None or fin.capex.empty:
        return None, "capex missing"
    if fin.operating_cash_flow is None or fin.operating_cash_flow.empty:
        return None, "ocf missing"

    equity_full = get_equity_series(fin)
    if equity_full is None or equity_full.empty:
        return None, "equity missing"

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
    eq_asof = equity_full[equity_full.index <= year]
    roic_asof = roic_full[roic_full.index <= year] if roic_full is not None else None

    if roic_asof is None or len(roic_asof) < 5:
        got = len(roic_asof) if roic_asof is not None else 0
        return None, f"roic_asof < 5 yrs (got {got})"

    # Rule 5: Compute core 5y metrics
    eps_g = calc_cagr(eps_asof, years=5)
    sales_g = calc_cagr(rev_asof, years=5)
    fcf_g = calc_cagr(fcf_asof, years=5)
    equity_g = calc_cagr(eq_asof, years=5)
    roic = roic_asof.tail(5).mean()

    if eps_g is None:
        return None, "eps_g is None (negative/insufficient base)"
    if sales_g is None:
        return None, "sales_g is None"
    if fcf_g is None:
        return None, "fcf_g is None"
    if equity_g is None:
        return None, "equity_g is None (negative/insufficient base)"

    # Rule 6: Clamp 5y outliers
    if abs(roic) > 1.0:
        return None, f"roic outlier ({roic:.2f})"
    if (
        abs(eps_g) > 2.0
        or abs(fcf_g) > 2.0
        or abs(equity_g) > 2.0
        or abs(sales_g) > 3.0
    ):
        return None, "cagr outlier"

    # Rule 7: P/E requires positive EPS
    if len(eps_asof) == 0:
        return None, "no EPS at year"
    current_eps = eps_asof.iloc[-1]
    if current_eps <= 0:
        return None, f"negative EPS (${current_eps:.2f})"
    pe = float(price_t0 / current_eps)

    # Rule 8: Optional 10-year metrics (np.nan if <10y available)
    eps_10y = calc_optional_cagr(eps_asof, years=10, max_abs=2.0)
    sales_10y = calc_optional_cagr(rev_asof, years=10, max_abs=3.0)
    fcf_10y = calc_optional_cagr(fcf_asof, years=10, max_abs=2.0)
    equity_10y = calc_optional_cagr(eq_asof, years=10, max_abs=2.0)

    if len(roic_asof) >= 10:
        roic_10_slice = roic_asof.tail(10)
        roic_10y_mean = float(roic_10_slice.mean())
        roic_10y_min = float(roic_10_slice.min())
        roic_10y = roic_10y_mean if abs(roic_10y_mean) <= 1.0 else np.nan
        roic_10y_min = roic_10y_min if abs(roic_10y_min) <= 1.5 else np.nan
    else:
        roic_10y = np.nan
        roic_10y_min = np.nan

    # Rule 9: Slice precomputed P/E series up to `year` (O(1) slice, no recompute)
    hist_pe = annual_pe_series[annual_pe_series.index <= year] if not annual_pe_series.empty else pd.Series(dtype=float)

    if len(hist_pe) >= 3 and hist_pe.median() > 0:
        pe_vs_hist_median = float(np.clip(pe / hist_pe.median(), 0.1, 10.0))
    else:
        pe_vs_hist_median = np.nan

    pe_10y_slice = hist_pe.tail(10)
    if len(pe_10y_slice) >= 5 and pe_10y_slice.median() > 0:
        pe_vs_10y_median = float(np.clip(pe / pe_10y_slice.median(), 0.1, 10.0))
    else:
        pe_vs_10y_median = np.nan

    if len(hist_pe) >= 5:
        pe_pct_rank = float((hist_pe <= pe).mean())
    else:
        pe_pct_rank = np.nan

    if len(roic_asof) >= 6:
        roic_recent3 = roic_asof.tail(3).mean()
        roic_prior3 = roic_asof.iloc[-6:-3].mean()
        roic_trend = float(np.clip(roic_recent3 - roic_prior3, -1.0, 1.0))
    else:
        roic_trend = np.nan

    eps_growth_accel = calc_accel(eps_asof, eps_g, short_years=3)
    sales_growth_accel = calc_accel(rev_asof, sales_g, short_years=3)

    return {
        "roic_5y": float(roic),
        "roic_10y": roic_10y,
        "roic_10y_min": roic_10y_min,
        "eps_5y": float(eps_g),
        "eps_10y": eps_10y,
        "sales_5y": float(sales_g),
        "sales_10y": sales_10y,
        "fcf_5y": float(fcf_g),
        "fcf_10y": fcf_10y,
        "equity_5y": float(equity_g),
        "equity_10y": equity_10y,
        "pe": pe,
        "pe_vs_hist_median": pe_vs_hist_median,
        "pe_vs_10y_median": pe_vs_10y_median,
        "pe_pct_rank": pe_pct_rank,
        "roic_trend": roic_trend,
        "eps_growth_accel": eps_growth_accel,
        "sales_growth_accel": sales_growth_accel,
    }, "OK"


# ============================================================
# MAIN
# ============================================================
def main():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    sp_close = get_sp500_history()
    tickers = get_sp500_tickers()
    existing_df, completed = load_existing_data()

    if completed:
        print(f"♻️ Resuming. Skipping {len(completed)} tickers already processed.")
        tickers = [t for t in tickers if t not in completed]

    if not tickers:
        print("🎉 All tickers already processed!")
        return

    results = existing_df.to_dict("records") if not existing_df.empty else []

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
            hist = hist[~hist.index.duplicated(keep="first")].sort_index()
            price_close = hist["Close"]

            eps_clean = fin.eps.dropna()
            annual_pe_series = build_annual_pe_series(eps_clean, price_close)

            # Iterate years (need 5yr history + 3yr forward return)
            for i in range(5, len(fin.eps) - 3):
                year = fin.eps.index[i]
                try:
                    target_date = pd.Timestamp(f"{year}-12-31")
                    closest_idx = price_close.index.get_indexer([target_date], method="nearest")[0]

                    if closest_idx == -1 or closest_idx + FORWARD_TRADING_DAYS >= len(price_close):
                        continue

                    t0_date = price_close.index[closest_idx]
                    t3_date = price_close.index[closest_idx + FORWARD_TRADING_DAYS]

                    price_t0 = price_close.iloc[closest_idx]
                    price_t3 = price_close.iloc[closest_idx + FORWARD_TRADING_DAYS]
                    forward_return = (price_t3 - price_t0) / price_t0

                    if pd.isna(forward_return) or abs(forward_return) > 5.0:
                        continue

                    sp500_return = get_sp500_forward_return(sp_close, t0_date, t3_date)
                    if sp500_return is None:
                        skip_reasons["missing sp500 window"] = skip_reasons.get("missing sp500 window", 0) + 1
                        continue

                    excess_return = forward_return - sp500_return

                    row, reason = compute_row(fin, year, price_t0, annual_pe_series)
                    if row is None:
                        skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                        continue

                    beat_market = 1 if excess_return > 0 else 0
                    results.append({
                        "ticker": ticker,
                        "year": year,
                        "t0_date": t0_date.strftime("%Y-%m-%d"),
                        "t3_date": t3_date.strftime("%Y-%m-%d"),
                        "roic_5y": row["roic_5y"],
                        "roic_10y": row["roic_10y"],
                        "roic_10y_min": row["roic_10y_min"],
                        "eps_5y": row["eps_5y"],
                        "eps_10y": row["eps_10y"],
                        "sales_5y": row["sales_5y"],
                        "sales_10y": row["sales_10y"],
                        "fcf_5y": row["fcf_5y"],
                        "fcf_10y": row["fcf_10y"],
                        "equity_5y": row["equity_5y"],
                        "equity_10y": row["equity_10y"],
                        "pe": row["pe"],
                        "pe_vs_hist_median": row["pe_vs_hist_median"],
                        "pe_vs_10y_median": row["pe_vs_10y_median"],
                        "pe_pct_rank": row["pe_pct_rank"],
                        "roic_trend": row["roic_trend"],
                        "eps_growth_accel": row["eps_growth_accel"],
                        "sales_growth_accel": row["sales_growth_accel"],
                        "forward_3y_return": float(forward_return),
                        "sp500_3y_return": float(sp500_return),
                        "excess_3y_return": float(excess_return),
                        "beat_sp500": beat_market,
                    })
                    rows_added += 1
                except Exception:
                    continue

            print(f"✅ {rows_added} rows")
            stats["kept"] += 1

            # Checkpoint with schema guard after every ticker
            out_df = validate_schema(pd.DataFrame(results, columns=EXPECTED_COLUMNS))
            out_df.to_csv(OUTPUT_CSV, index=False)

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