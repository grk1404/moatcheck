# debug_ml.py
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import warnings
import logging

import pandas as pd
import yfinance as yf
from moatcheck import fetch, compute_big5

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)
logging.getLogger("yfinance_cache").setLevel(logging.CRITICAL)

TEST_TICKERS = ["MSFT", "KO", "ABBV", "AAL", "JPM", "NVDA", "TSLA", "F", "GM", "XOM"]
TARGET_YEAR = 2015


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
    """Return validated feature dict for (ticker, year), or None if invalid."""
    if fin.capex is None or fin.capex.empty:
        return None, "capex missing"
    if fin.operating_cash_flow is None or fin.operating_cash_flow.empty:
        return None, "ocf missing"

    eps_full = fin.eps.dropna()
    rev_full = fin.revenue.dropna()

    aligned = pd.concat(
        [fin.operating_cash_flow, fin.capex], axis=1, keys=["ocf", "capex"]
    ).dropna()
    if aligned.empty:
        return None, "fcf align empty"
    fcf_full = aligned["ocf"] - aligned["capex"].abs()

    big5 = compute_big5(fin)
    roic_full = getattr(big5, "roic_by_year", None)
    if roic_full is not None:
        roic_full = roic_full.dropna()

    eps_asof = eps_full[eps_full.index <= year]
    rev_asof = rev_full[rev_full.index <= year]
    fcf_asof = fcf_full[fcf_full.index <= year]
    roic_asof = roic_full[roic_full.index <= year] if roic_full is not None else None

    if roic_asof is None or len(roic_asof) < 5:
        return None, f"roic_asof < 5 yrs (got {len(roic_asof) if roic_asof is not None else 0})"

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

    if abs(roic) > 1.0:
        return None, f"roic outlier ({roic:.2f})"
    if abs(eps_g) > 2.0 or abs(fcf_g) > 2.0 or abs(sales_g) > 3.0:
        return None, "cagr outlier"

    if len(eps_asof) == 0:
        return None, "no EPS at year"
    current_eps = eps_asof.iloc[-1]
    if current_eps <= 0:
        return None, f"negative EPS (${current_eps:.2f})"
    pe = price_t0 / current_eps

    return {
        "eps_5y": eps_g,
        "sales_5y": sales_g,
        "fcf_5y": fcf_g,
        "roic_5y": roic,
        "pe": pe,
    }, "OK"


def inspect_ticker(ticker, year):
    print(f"\n{'=' * 70}")
    print(f"  {ticker} @ {year}")
    print(f"{'=' * 70}")

    fin = fetch(ticker, light=False, persist=False)
    if fin is None:
        print("  ❌ fetch() returned None")
        return

    print(f"  raw: eps={len(fin.eps)}y  rev={len(fin.revenue)}y  "
          f"ocf={len(fin.operating_cash_flow) if fin.operating_cash_flow is not None else 0}y  "
          f"capex={len(fin.capex) if fin.capex is not None else 0}y")

    hist = yf.Ticker(ticker).history(period="30y")
    if hist.empty:
        print("  ❌ no price history")
        return
    hist.index = hist.index.tz_localize(None)
    target_date = pd.Timestamp(f"{year}-12-31")
    idx = hist.index.get_indexer([target_date], method='nearest')[0]
    if idx == -1:
        print("  ❌ no price near target date")
        return
    price_t0 = hist["Close"].iloc[idx]
    print(f"  price @ {hist.index[idx].date()} = ${price_t0:.2f}")

    row, reason = compute_row(fin, year, price_t0)

    if row is None:
        print(f"  ❌ SKIP: {reason}")
    else:
        print(f"  ✅ KEEP: {row}")
    print()


if __name__ == "__main__":
    for t in TEST_TICKERS:
        try:
            inspect_ticker(t, TARGET_YEAR)
        except Exception as e:
            import traceback
            print(f"\n❌ {t} crashed: {type(e).__name__}: {e}")
            traceback.print_exc()