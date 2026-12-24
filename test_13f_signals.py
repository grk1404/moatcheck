# test_13f_signals.py

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import institutions as inst  # noqa: E402


def _emit(msg: str) -> None:
    stream = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
    stream.write(msg + "\n")
    stream.flush()


def adapt_consensus_df(df: pd.DataFrame) -> pd.DataFrame:
    """Best-effort column normalizer for inspecting live/cached 13F output."""
    if df is None or df.empty:
        return pd.DataFrame(
            columns=["ticker", "fund", "period_of_report", "filing_date", "value_usd", "qoq_chg_pct"]
        )

    rename_map = {
        "Ticker": "ticker",
        "Symbol": "ticker",
        "Fund": "fund",
        "Manager": "fund",
        "Period": "period_of_report",
        "Report_Period": "period_of_report",
        "Filing_Date": "filing_date",
        "Filed": "filing_date",
        "Value_USD": "value_usd",
        "Total_Value": "value_usd",
        "QoQ_Pct": "qoq_chg_pct",
        "QoQ_Change_Pct": "qoq_chg_pct",
    }
    out = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}).copy()
    if "qoq_chg_pct" not in out.columns:
        out["qoq_chg_pct"] = 0.20
    if "filing_date" not in out.columns:
        out["filing_date"] = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    if "period_of_report" not in out.columns:
        out["period_of_report"] = "UNKNOWN"
    if "value_usd" not in out.columns:
        out["value_usd"] = 0.0
    return out


def test_filter_active_13f_removes_stale_passive_and_dupes() -> None:
    target_period = "2026-09-30"
    filings = pd.DataFrame(
        [
            {
                "ticker": "MA",
                "fund": "Bridgewater",
                "period_of_report": "2024-06-30",
                "filing_date": "2024-08-14",
                "value_usd": 1e9,
                "qoq_chg_pct": 0.40,
            },
            {
                "ticker": "AAPL",
                "fund": "Vanguard Group",
                "period_of_report": "2026-09-30",
                "filing_date": "2026-11-14",
                "value_usd": 5e9,
                "qoq_chg_pct": 0.30,
            },
            {
                "ticker": "HONA",
                "fund": "Citadel Advisors",
                "period_of_report": "2026-09-30",
                "filing_date": "2026-11-14",
                "value_usd": 4e8,
                "qoq_chg_pct": 0.25,
            },
            {
                "ticker": "HONA",
                "fund": "Citadel Advisors",
                "period_of_report": "2026-09-30",
                "filing_date": "2026-11-16",
                "value_usd": 4.5e8,
                "qoq_chg_pct": 0.28,
            },
        ]
    )

    _emit(f"\n[filter_active_13f] input_rows={len(filings)} target_period={target_period}")
    _emit(filings.to_string(index=False))

    filtered = inst.filter_active_13f(filings, target_period)
    _emit(f"[filter_active_13f] output_rows={len(filtered)} (dropped {len(filings) - len(filtered)})")
    _emit(filtered.to_string(index=False))

    assert len(filtered) == 1, f"Expected 1 deduplicated row, got {len(filtered)}"
    assert filtered.iloc[0]["ticker"] == "HONA"
    assert float(filtered.iloc[0]["value_usd"]) == 4.5e8


def test_build_and_backtest_13f_signals_no_lookahead() -> None:
    target_period = "2026-09-30"
    portfolio = {"MSFT", "NVDA"}
    filings = pd.DataFrame(
        [
            {
                "ticker": "HONA",
                "fund": "Citadel Advisors",
                "period_of_report": target_period,
                "filing_date": "2026-11-14",
                "value_usd": 4e8,
                "qoq_chg_pct": 0.25,
            },
            {
                "ticker": "HONA",
                "fund": "Coatue Management",
                "period_of_report": target_period,
                "filing_date": "2026-11-15",
                "value_usd": 3e8,
                "qoq_chg_pct": 0.20,
            },
            {
                "ticker": "HONA",
                "fund": "Soros Fund Management",
                "period_of_report": target_period,
                "filing_date": "2026-11-16",
                "value_usd": 2e8,
                "qoq_chg_pct": 0.18,
            },
        ]
    )

    sigs = inst.build_13f_signals(
        filings,
        latest_period=target_period,
        portfolio_tickers=portfolio,
        min_active_funds=3,
    )
    _emit(f"\n[build_13f_signals] portfolio={sorted(portfolio)} rows={len(sigs)}")
    _emit(sigs.to_string(index=False))

    assert len(sigs) == 1
    row = sigs.iloc[0]
    assert row["ticker"] == "HONA"
    assert row["signal"] == "ACT_CANDIDATE"
    assert int(row["active_funds"]) == 3

    dates = pd.bdate_range("2026-10-01", "2026-12-22")
    rng = np.random.default_rng(42)
    prices = pd.DataFrame(
        {
            "HONA": 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.015, len(dates))),
            "SPY": 500.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.010, len(dates))),
        },
        index=dates,
    )

    bt = inst.backtest_13f_signals(sigs, prices, prices["SPY"], horizons_days=(5, 10, 20))
    entry_dt = pd.Timestamp(bt.iloc[0]["entry_date"])
    sig_dt = pd.Timestamp(row["signal_date"])
    _emit(f"\n[backtest_13f_signals] signal_date={sig_dt.date()} -> entry_date={entry_dt.date()} (lag={(entry_dt - sig_dt).days}d)")
    _emit(bt.to_string(index=False))

    assert len(bt) == 1
    assert entry_dt > sig_dt


def run_live_schema_probe() -> None:
    """Opt-in probe against current institutions.compute_consensus_buys()."""
    if not hasattr(inst, "compute_consensus_buys"):
        _emit("compute_consensus_buys not found on institutions.")
        return
    res = inst.compute_consensus_buys(min_funds=2, top_n=25)
    df = res[0] if isinstance(res, tuple) else res
    _emit(f"\n[live_schema_probe] type={type(df).__name__} rows={len(df) if hasattr(df, '__len__') else 'n/a'}")
    if hasattr(df, "columns"):
        _emit(f"live_cols={list(df.columns)}")
        adapted = adapt_consensus_df(df)
        _emit(f"adapted_cols={list(adapted.columns)}")
        _emit(adapted.head(5).to_string(index=False))


def run_pit_history_backtest(history_path: str) -> None:
    """Opt-in multi-quarter PIT backtest using a local parquet/csv history file."""
    p = Path(history_path)
    if not p.exists():
        _emit(f"PIT history file not found: {p}")
        return
    filings = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    periods = sorted(filings["period_of_report"].dropna().unique().tolist())
    _emit(f"\n[pit_history] rows={len(filings)} periods={len(periods)} latest={periods[-4:]}")
    _emit(f"columns={list(filings.columns)}")


def main() -> None:
    test_filter_active_13f_removes_stale_passive_and_dupes()
    _emit("PASS: test_filter_active_13f_removes_stale_passive_and_dupes")

    test_build_and_backtest_13f_signals_no_lookahead()
    _emit("PASS: test_build_and_backtest_13f_signals_no_lookahead")

    if os.environ.get("RUN_LIVE_13F_PROBE") == "1":
        run_live_schema_probe()

    hist = os.environ.get("MOATCHECK_13F_HISTORY")
    if hist:
        run_pit_history_backtest(hist)


if __name__ == "__main__":
    main()
