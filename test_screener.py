# test_screener.py
"""Standalone Screener tester — runs analyze_ticker or simulates a _run_pass batch throttle."""
import os
os.environ["PYTHONWARNINGS"] = "ignore"

import argparse
import io
import logging
import sys
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
for _name in (
    "streamlit",
    "streamlit.runtime",
    "streamlit.runtime.caching",
    "streamlit.runtime.caching.cache_data_api",
    "yfinance",
    "urllib3",
    "yfinance_cache",
):
    _lg = logging.getLogger(_name)
    _lg.handlers = []
    _lg.propagate = False
    _lg.setLevel(logging.CRITICAL)

_stderr = sys.stderr
sys.stderr = io.StringIO()
try:
    import screener as sc
    import data_provider as dp
    from screener import MIN_SCREENER_SCORE, analyze_ticker
finally:
    sys.stderr = _stderr

from moatcheck.ml_features import ML_FEATURES_14, compute_ml_features, predict_beat_sp500_prob

TEST_TICKERS = ["MSFT", "NVDA", "AAPL", "KO", "HRMY", "MU", "AGNC", "AIFU", "AVEX"]


def _load_universe(csv_path: str, limit: int | None, tickers_arg: str) -> list[str]:
    if tickers_arg.strip():
        syms = [t.strip().upper() for t in tickers_arg.split(",") if t.strip()]
    else:
        p = Path(csv_path)
        syms = []
        if csv_path and p.exists():
            df = pd.read_csv(p)
            col = next((c for c in ("ticker", "symbol", "Ticker", "Symbol") if c in df.columns), None)
            if col:
                syms = [str(s).strip().upper() for s in df[col].dropna() if str(s).strip()]
        if not syms:
            syms = list(TEST_TICKERS)

    if limit is not None:
        limit = max(0, limit)
        if limit > len(syms) and not tickers_arg.strip():
            syms = (syms * ((limit // len(syms)) + 1))[:limit]
        else:
            syms = syms[:limit]
    return syms


def _install_info_blackout(after_calls: int) -> dict[str, int]:
    """Force get_ticker().info -> {} after N calls and track hit counts."""
    stats = {"calls": 0, "blackout_hits": 0, "attr_reads": 0}
    orig_get_ticker = dp.get_ticker

    def wrapped_get_ticker(symbol: str, session=None, prefer_cache: bool = True):
        t = orig_get_ticker(symbol, session=session, prefer_cache=prefer_cache)
        stats["calls"] += 1
        if stats["calls"] > after_calls:
            call_num = stats["calls"]

            class _EmptyInfoProxy:
                def __getattr__(self, name):
                    stats["attr_reads"] += 1
                    if name == "info":
                        stats["blackout_hits"] += 1
                        if stats["blackout_hits"] <= 5:
                            print(f"[SIM] info blackout hit #{stats['blackout_hits']} (sym={symbol}, call={call_num})")
                        return {}
                    return getattr(t, name)

            return _EmptyInfoProxy()
        return t

    dp.get_ticker = wrapped_get_ticker
    return stats


def _run_sim_pass(args: argparse.Namespace, batch: list[str]) -> int:
    import inspect

    orig_min_batch = getattr(sc, "PROCESS_MIN_BATCH", None)
    if args.force_threads and orig_min_batch is not None:
        sc.PROCESS_MIN_BATCH = len(batch) + 1
        print(f"[SIM] Forcing threads (PROCESS_MIN_BATCH={sc.PROCESS_MIN_BATCH})")

    stats = {"calls": 0, "blackout_hits": 0, "attr_reads": 0}
    if args.simulate_info_drop_after >= 0:
        stats = _install_info_blackout(args.simulate_info_drop_after)
        print(f"[SIM] Injecting .info blackout after {args.simulate_info_drop_after} calls")

    sig = inspect.signature(sc.deep_analyze_batch)
    kwargs = {}
    if "max_workers" in sig.parameters:
        kwargs["max_workers"] = args.sim_workers
    elif "workers" in sig.parameters:
        kwargs["workers"] = args.sim_workers

    t0 = time.time()
    try:
        res = sc.deep_analyze_batch(batch, **kwargs)
    finally:
        if args.force_threads and orig_min_batch is not None:
            sc.PROCESS_MIN_BATCH = orig_min_batch

    dt = time.time() - t0
    rows = list(res.values()) if isinstance(res, dict) else (list(res) if res else [])
    total = len(rows)
    scored = sum(1 for r in rows if getattr(r, "score", None) is not None)
    no_px = sum(1 for r in rows if getattr(r, "stock_price", None) is None)
    blank_ex = sum(1 for r in rows if not (getattr(r, "exchange", None) or "").strip())
    retries = sum(1 for r in rows if getattr(r, "verdict", "") == "Retry")

    print(
        f"DONE in {dt:.1f}s | rows={total}/{len(batch)} | scored={scored} | "
        f"missing_price={no_px} | blank_exchange={blank_ex} | verdict_retry={retries} | "
        f"get_ticker_calls={stats['calls']} | blackout_hits={stats['blackout_hits']}")
    
    return 1 if (no_px or blank_ex) else 0


def _ml_diagnostics(ticker: str) -> tuple[str, str]:
    """Return (ml_score_str, ml_detail_str) using the same feature path as the Screener."""
    try:
        import yfinance as yf
        from moatcheck import compute_big5, fetch

        fin = fetch(ticker, light=False, persist=False)
        if fin is None:
            return "n/a", "no financials"

        big5 = compute_big5(fin)
        pe = getattr(fin, "pe_ratio_ttm", None)
        if pe is None and getattr(fin, "current_price", None) and not fin.eps.empty:
            eps_non_null = fin.eps.dropna()
            eps_last = float(eps_non_null.iloc[-1]) if not eps_non_null.empty else None
            if eps_last and eps_last > 0:
                pe = float(fin.current_price) / eps_last

        price_hist = None
        try:
            h = yf.Ticker(ticker).history(period="10y")
            if not h.empty:
                h.index = h.index.tz_localize(None)
                price_hist = h["Close"].dropna().sort_index()
        except Exception:
            pass

        if pe is None or not (0 < float(pe) <= 100):
            return "n/a", f"P/E gate: {pe}"

        feats = compute_ml_features(fin, big5, float(pe), price_history=price_hist)
        n_missing = sum(1 for k in ML_FEATURES_14 if feats.get(k) is None or pd.isna(feats.get(k)))
        prob = predict_beat_sp500_prob(feats)
        return f"{prob * 100:.1f}", f"{len(ML_FEATURES_14) - n_missing}/{len(ML_FEATURES_14)} feats"
    except Exception as e:
        return "ERR", f"{type(e).__name__}: {e}"


def _run_one(ticker: str, run_diag: bool) -> dict:
    t0 = time.time()
    try:
        row = analyze_ticker(
            ticker,
            thresholds=None,
            time_horizon="10y",
            discount_rate=0.15,
            mos=0.5,
        )
        ml_diag, ml_detail = _ml_diagnostics(ticker) if run_diag else ("-", "-")
        elapsed = time.time() - t0

        if row is None:
            return {
                "ticker": ticker,
                "exchange": "",
                "transient": False,
                "missing_px": True,
                "blank_exch": True,
                "line": (
                    f"{ticker:<8} | {'':<6} | {'-':<1} | {'-':<6} | {'DROPPED':<12} | "
                    f"{'-':<10} | {'-':<10} | {'-':<11} | {ml_diag:<10} | {ml_detail:<14} | "
                    f"{elapsed:4.1f}s | Filtered (< {MIN_SCREENER_SCORE:.0f} or IFRS)"
                ),
            }

        exch = (getattr(row, "exchange", None) or "").strip()
        is_trans = bool(getattr(row, "transient", False))
        missing_px = getattr(row, "stock_price", None) is None
        blank_exch = exch == ""

        score = f"{row.score:.1f}" if row.score is not None else "n/a"
        price = f"${row.stock_price:.2f}" if not missing_px else "NONE"
        value = f"${row.value_price:.2f}" if row.value_price is not None else "n/a"
        ml_s = f"{row.ml_score:.1f}" if getattr(row, "ml_score", None) is not None else "n/a"
        err = (row.error or "")[:60]

        return {
            "ticker": row.ticker,
            "exchange": exch,
            "transient": is_trans,
            "missing_px": missing_px,
            "blank_exch": blank_exch,
            "line": (
                f"{row.ticker:<8} | {exch:<6} | {'T' if is_trans else '-':<1} | {score:<6} | "
                f"{row.verdict:<12} | {price:<10} | {value:<10} | {ml_s:<11} | "
                f"{ml_diag:<10} | {ml_detail:<14} | {elapsed:4.1f}s | {err}"
            ),
        }
    except Exception as e:
        elapsed = time.time() - t0
        traceback.print_exc()
        return {
            "ticker": ticker,
            "exchange": "",
            "transient": True,
            "missing_px": True,
            "blank_exch": True,
            "line": (
                f"{ticker:<8} | {'':<6} | {'T':<1} | {'CRASH':<6} | {'-':<12} | "
                f"{'NONE':<10} | {'-':<10} | {'-':<11} | {'-':<10} | {'-':<14} | "
                f"{elapsed:4.1f}s | {type(e).__name__}: {e}"
            ),
        }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone Screener tester.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent worker threads (default: 1).")
    parser.add_argument("--limit", type=int, default=None, help="Max tickers to test.")
    parser.add_argument("--tickers", type=str, default="", help="Comma-separated ticker override.")
    parser.add_argument("--csv", default="data/screener_results_latest.csv", help="CSV used in --sim-pass.")
    parser.add_argument("--no-diag", action="store_true", help="Skip _ml_diagnostics.")
    parser.add_argument("--sim-pass", action="store_true", help="Run screener._run_pass batch simulation.")
    parser.add_argument("--sim-workers", type=int, default=8, help="Workers for --sim-pass.")
    parser.add_argument("--force-threads", action="store_true", help="Bypass ProcessPool in --sim-pass.")
    parser.add_argument(
        "--simulate-info-drop-after",
        type=int,
        default=-1,
        help="In --sim-pass, force get_ticker().info -> {} after N calls.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    batch = _load_universe(args.csv, args.limit, args.tickers)

    if args.sim_pass:
        sys.exit(_run_sim_pass(args, batch))

    workers = max(1, args.workers)
    run_diag = not args.no_diag and workers == 1

    print("🚀 Starting Standalone Screener Tester...")
    print(f"ML features expected: {len(ML_FEATURES_14)} | workers={workers} | diag={run_diag}")
    print(f"Testing {len(batch)} tickers: {', '.join(batch)}\n")

    header = (
        f"{'Ticker':<8} | {'Exch':<6} | {'Tr':<1} | {'Score':<6} | {'Verdict':<12} | "
        f"{'Price':<10} | {'Value':<10} | {'ML Scr':<11} | {'ML Diag':<10} | "
        f"{'ML Detail':<14} | {'Time':<5} | Error"
    )
    print(header)
    print("-" * len(header))

    t0 = time.time()
    results: list[dict] = []

    if workers == 1:
        for ticker in batch:
            rec = _run_one(ticker, run_diag=run_diag)
            results.append(rec)
            print(rec["line"])
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_one, t, False): t for t in batch}
            for fut in as_completed(futures):
                rec = fut.result()
                results.append(rec)
                print(rec["line"])

    missing_px_count = sum(1 for r in results if r["missing_px"])
    blank_exch_count = sum(1 for r in results if r["blank_exch"])
    transient_count = sum(1 for r in results if r["transient"])

    print("-" * len(header))
    print(
        f"✅ Done in {time.time() - t0:.1f}s | "
        f"missing_price={missing_px_count}/{len(results)} | "
        f"blank_exchange={blank_exch_count}/{len(results)} | "
        f"transient={transient_count}/{len(results)}"
    )

    if missing_px_count or blank_exch_count:
        sys.exit(1)


if __name__ == "__main__":
    main()