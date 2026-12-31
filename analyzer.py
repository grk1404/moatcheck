from __future__ import annotations
import streamlit as st
import shutil
import os
import statistics
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
import logging
from data_provider import get_ticker
from investments import _metric_html, get_holding_tickers
from moatcheck.valuation import (
    get_ui_growth_rate, get_model_growth, calculate_intrinsic_value,
    eps_median_growth, analyze_ticker_safe,
)
from moatcheck import (
    Big5Result, Financials, compute_big5, dcf_two_stage, debt_to_fcf, fetch,
    graham_formula, graham_number, payback_time, peg_fair_value, peter_lynch_fair, value_price
)
from moatcheck.ml_features import compute_ml_features, predict_beat_sp500_prob, ml_score_band

from moatcheck.big5 import WINDOWS, PASS_THRESHOLD
from moatcheck.intrinsic import MethodResult

from jitta_client import compute_jitta_valuation, fetch_jitta_live, JittaLiveQuote, compute_jitta_mos_and_verdict
from stockinvestoriq_client import StockInvestorIQQuote, fetch_stockinvestoriq_live, compute_siq_mos_and_verdict
from gurufocus_client import GuruFocusQuote, fetch_gurufocus_quote
from alphaspread_client import AlphaSpreadQuote, fetch_alphaspread_quote

from typing import Any

warnings.filterwarnings('ignore')
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)

_COLOR_HEX = {
    "bargain": "#00E676", "green": "#4CAF50", "orange": "#FFA726", "red": "#EF5350", "gray": "#9AA0A6",
}

_COMMON_TICKER_FIXES = {"APPL": "AAPL", "GOOL": "GOOG", "MSFTT": "MSFT", "AMZNN": "AMZN"}

_SIQ_DEFAULT_DCF: dict[str, Any] = {
    "cf0": 0.0,
    "g": 10.0,
    "r": 12.0,
    "exit_mult": 39.5,
    "years": 10,
}

_VERDICT_TOOLTIPS = {
        "BARGAIN BUY": "Current price is at or below 50% of the MOS Buy Price.",
        "BUY": "Current price is below the Margin of Safety (MOS) Buy Price.",
        "WATCH": "Current price is between the MOS Buy Price and the Intrinsic Value.",
        "OVERVALUED": "Current price is at or above Intrinsic Value (OVERVALUED).",
        "Unknown": "Not enough data to compute a verdict.",
    }
_ANALYST_STYLE = {
        "strong_buy": ("STRONG BUY", "bargain"), "buy": ("BUY", "green"),
        "outperform": ("BUY", "green"), "hold": ("HOLD", "orange"),
        "underperform": ("SELL", "red"), "sell": ("SELL", "red"), "strong_sell": ("STRONG SELL", "red"),
    }

def _alphaspread_display_url(
    ticker: str,
    exchange: str | None,
    resolved_urls: dict[str, str] | None = None,
) -> str:
    sym = (ticker or "").strip().upper()
    if resolved_urls and sym in resolved_urls:
        return resolved_urls[sym]

    slug = sym.removesuffix(".BO").removesuffix(".NS").lower().replace(".", "-")
    ex = (exchange or "").strip().lower()

    if sym.endswith(".BO") or "bse" in ex or ex == "bom":
        ex_slug = "bse"
    elif sym.endswith(".NS") or "nse" in ex:
        ex_slug = "nse"
    elif "pnk" in ex or "pink" in ex:
        ex_slug = "pnk"
    elif any(k in ex for k in ("otc", "otcmkts", "otcqx", "otcqb")):
        ex_slug = "otc"
    elif "bats" in ex or "cboe" in ex:
        ex_slug = "bats"
    elif "ice" in ex:
        ex_slug = "ice"
    elif "nyse" in ex or ex == "nys":
        ex_slug = "nyse"
    elif any(k in ex for k in ("amex", "ase", "nyse mkt", "nyse american")):
        ex_slug = "amex"
    else:
        ex_slug = "nasdaq"

    return f"https://www.alphaspread.com/security/{ex_slug}/{slug}/summary"

def _render_verdict_cell(col, verdict: str, detail: str, color: str) -> None:
        norm = _normalize_verdict_label(verdict)
        tip = _VERDICT_TOOLTIPS.get(norm, _VERDICT_TOOLTIPS["Unknown"]).replace('"', "&quot;")
        hx = _COLOR_HEX.get(color, color if isinstance(color, str) and color.startswith("#") else "#9aa0a6")
        col.markdown(
            f'<div style="color:rgba(250,250,250,0.6);font-size:0.875rem;">Verdict <span title="{tip}" style="cursor:help;color:#4CAF50;">&#9432;</span></div>'
            f'<div style="font-size:2.0rem;font-weight:400;line-height:1.2;color:{hx};">{norm}</div>'
            f'<div style="font-size:0.72rem;color:#9aa0a6;line-height:1.3;margin-top:0.2rem;">{detail}</div>',
            unsafe_allow_html=True,
        )

def _render_analyst_cell(col, f) -> None:
        lbl, clr = _ANALYST_STYLE.get(f.analyst_rec_key or "", (None, "gray"))
        if not lbl or not f.analyst_count:
            col.markdown('<div style="color:rgba(250,250,250,0.6);font-size:0.875rem;">Analyst Rating</div><div style="font-size:1.5rem;color:#9AA0A6;">n/a</div>', unsafe_allow_html=True)
            return
        detail = f"{f.analyst_count} analysts"
        if f.analyst_target_mean and f.current_price and f.current_price > 0:
            detail += f" · target ${f.analyst_target_mean:.0f} ({(f.analyst_target_mean - f.current_price) / f.current_price * 100:+.0f}%)"
        col.markdown(
            f'<div style="color:rgba(250,250,250,0.6);font-size:0.875rem;">Analyst Rating</div>'
            f'<div style="font-size:2.0rem;color:{_COLOR_HEX[clr]};">{lbl}</div>'
            f'<div style="font-size:0.72rem;color:#9aa0a6;">{detail}</div>',
            unsafe_allow_html=True,
        )

def _normalize_verdict_label(verdict: str | None) -> str:
    if not verdict:
        return "Unknown"
    v = verdict.strip().upper()
    if v == "AVOID":
        return "OVERVALUED"
    if v == "BUY":
        return "BARGAIN BUY"
    return verdict

def _resolve_siq_dcf_config(
    ticker: str,
    siq_quote: StockInvestorIQQuote,
    siq_dcf_params: dict[str, dict[str, Any]],
    siq_manual_dcf_tickers: set[str],
) -> dict[str, Any]:
    """Merge defaults, scraped SIQ assumptions, and per-ticker session edits."""
    cfg = dict(_SIQ_DEFAULT_DCF)
    scraped = getattr(siq_quote, "dcf_assumptions", None) or {}

    # 1. Apply live Playwright assumptions first (never let hardcoded 12.5% override scraped r)
    for key in ("cf0", "g", "r", "exit_mult", "years"):
        val = scraped.get(key)
        if val is not None:
            cfg[key] = int(val) if key == "years" else float(val)

    # 2. Apply session params:
    #    - If user explicitly clicked "Apply DCF", honor all their fields.
    #    - Otherwise, only fill missing/zero fields from cached session params.
    session_cfg = siq_dcf_params.get(ticker) or {}
    if ticker in siq_manual_dcf_tickers:
        for key in ("cf0", "g", "r", "exit_mult", "years"):
            if key in session_cfg and session_cfg[key] is not None:
                cfg[key] = int(session_cfg[key]) if key == "years" else float(session_cfg[key])
    else:
        for key in ("cf0", "g", "r", "exit_mult", "years"):
            if scraped.get(key) is not None:
                cfg[key] = int(scraped[key]) if key == "years" else float(scraped[key])
            elif session_cfg.get(key) is not None:
                cfg[key] = int(session_cfg[key]) if key == "years" else float(session_cfg[key])

    cfg["years"] = 5 if int(cfg.get("years", 10)) == 5 else 10
    return cfg

def _derive_starting_cf_per_share(fin) -> float | None:
    """Best-effort FCF/share fallback from `fin` if present."""
    for attr in ("fcf_per_share", "free_cash_flow_per_share", "owners_earnings_per_share"):
        val = getattr(fin, attr, None)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)

    fcf = getattr(fin, "free_cash_flow", None)
    fcf_val: float | None = None
    if hasattr(fcf, "dropna"):
        cleaned = fcf.dropna()
        if not cleaned.empty:
            fcf_val = float(cleaned.iloc[-1])
    elif isinstance(fcf, (int, float)):
        fcf_val = float(fcf)

    shares = getattr(fin, "shares_outstanding", None)
    if fcf_val is not None and fcf_val > 0 and isinstance(shares, (int, float)) and shares > 0:
        return fcf_val / float(shares)
    return None

def clear_yfinance_cache(ticker: str | None = None) -> bool:
    potential_dirs = [
        Path(os.path.expanduser("~")) / "AppData" / "Local" / "py-yfinance-cache",
        Path(os.path.expanduser("~")) / ".cache" / "py-yfinance-cache",
        Path("py-yfinance-cache"),
    ]
    cleared = False
    for base_dir in potential_dirs:
        if not base_dir.exists(): continue
        if ticker:
            ticker_dir = base_dir / ticker.upper()
            if ticker_dir.exists():
                shutil.rmtree(ticker_dir)
                cleared = True
        else:
            shutil.rmtree(base_dir)
            cleared = True
    return cleared

def _first_n_sentences(text: str, n: int = 2) -> str:
    if not text: return ""
    import re
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return " ".join(parts[:n])

@st.cache_data(ttl=3600, show_spinner=False)
def _cached_fetch(symbol: str) -> Financials:
    return fetch(symbol)

def _suggest_ticker(symbol: str) -> str | None:
    return _COMMON_TICKER_FIXES.get(symbol.strip().upper())

def _fmt_pct(v: float | None) -> str:
    if v is None or pd.isna(v): return "no data"
    return f"{v * 100:.1f}%"

def get_currency_symbol(exchange: str, ticker: str = "") -> str:
    if exchange and exchange.upper() in ("NSE", "BSE"): return "₹"
    if ticker and (ticker.endswith(".NS") or ticker.endswith(".BO")): return "₹"
    return "$"

def _fmt_money(v: float | None, exchange: str = "", ticker: str = "") -> str:
    if v is None: return "n/a"
    currency = get_currency_symbol(exchange, ticker)
    if abs(v) >= 1e12: return f"{currency}{v / 1e12:.2f}T"
    if abs(v) >= 1e9: return f"{currency}{v / 1e9:.2f}B"
    if abs(v) >= 1e6: return f"{currency}{v / 1e6:.2f}M"
    return f"{currency}{v:,.2f}"

def _as_fraction(value, *, is_percent: bool) -> float | None:
    if value is None: return None
    try: v = float(value)
    except (TypeError, ValueError): return None
    return v / 100.0 if is_percent else v

def _color_pass(val: float | None) -> str:
    if val is None or pd.isna(val): return "color: #888;"
    if val >= PASS_THRESHOLD: return "background-color: #1e4620; color: #b6f0b6;"
    return "background-color: #4b1e1e; color: #f0b6b6;"

def _render_big5_table(big5: Big5Result) -> None:
    df = big5.as_dataframe()
    avg_row = {"metric": "Average (All Metrics)"}
    for w in WINDOWS:
        col = f"{w}yr"
        valid_vals = [v for v in df[col] if pd.notna(v)]
        avg_row[col] = sum(valid_vals) / len(valid_vals) if valid_vals else None
    avg_pass_count = sum(1 for w in WINDOWS if avg_row[f"{w}yr"] is not None and avg_row[f"{w}yr"] >= PASS_THRESHOLD)
    avg_row["pass"] = avg_pass_count >= len(WINDOWS) // 2
    df_with_avg = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)
    def _calc_row_avg(row):
        vals = [row[f"{w}yr"] for w in WINDOWS if pd.notna(row[f"{w}yr"])]
        return sum(vals) / len(vals) if vals else None
    df_with_avg["Average"] = df_with_avg.apply(_calc_row_avg, axis=1)
    display = df_with_avg.copy()
    for w in WINDOWS:
        display[f"{w}yr"] = display[f"{w}yr"].map(_fmt_pct)
    display["Average"] = display["Average"].map(_fmt_pct)
    display["pass"] = display["pass"].map(lambda p: "PASS" if p else "FAIL")
    cols = ["metric"] + [f"{w}yr" for w in WINDOWS] + ["Average", "pass"]
    display = display[cols].rename(columns={"metric": "Metric", "pass": "Verdict"})
    
    def _style(row):
        original = df_with_avg.loc[row.name]
        is_avg_row = row["Metric"] == "Average (All Metrics)"
        styles = pd.Series("", index=row.index)
        if is_avg_row: styles["Metric"] = "font-weight: bold; background-color: rgba(255,255,255,0.05);"
        for w in WINDOWS:
            col_name = f"{w}yr"
            if col_name in styles.index:
                cell_style = _color_pass(original[col_name])
                if is_avg_row: cell_style += " font-weight: bold;"
                styles[col_name] = cell_style
        if "Average" in styles.index:
            styles["Average"] = _color_pass(original["Average"]) + " font-weight: bold;"
        verdict_style = "background-color: #1e4620; color: #b6f0b6;" if original["pass"] else "background-color: #4b1e1e; color: #f0b6b6;"
        if is_avg_row: verdict_style += " font-weight: bold;"
        styles["Verdict"] = verdict_style
        return styles
    st.dataframe(display.style.apply(_style, axis=1), width="stretch", hide_index=True)

def _verdict_price(current: float | None, mos: float | None, value: float | None) -> tuple[str, str, str]:
    if current is None or mos is None or value is None or value <= 0 or mos <= 0: return ("Unknown", "", "gray")
    if current <= mos * 0.5: return ("BARGAIN BUY", f"{(mos - current) / mos * 100:.0f}% below MOS Buy Price — rare deep discount", "bargain")
    if current <= mos: return ("BUY", f"{(mos - current) / mos * 100:.0f}% below MOS Buy Price", "green")
    if current <= value: return ("WATCH", f"between MOS and Intrinsic Value ({(value - current) / value * 100:.0f}% below Intrinsic)", "orange")
    return ("OVERVALUED", f"above Intrinsic Value by {(current - value) / value * 100:.0f}%", "red")

def render_etf_dashboard(symbol: str, yft) -> None:
    try: info = yft.info or {}
    except: info = {}
    name = info.get("longName") or info.get("shortName") or symbol
    st.subheader(f"{name} ({symbol.upper()})")
    st.caption(f"🏦 Exchange-Traded Fund · {info.get('category', 'ETF')} · Listed on {info.get('exchange', 'n/a')}")
    st.info("ETFs don't report financial statements, so Big 5 growth, DCF, and the value-investing formulas don't apply. Below are the fund-level metrics that matter for an ETF. For entry/exit signals, use **📈 Technical Analysis**.")
    
    _last_price = info.get("regularMarketPrice") or info.get("previousClose") or info.get("navPrice")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Price", f"${_last_price:,.2f}" if _last_price else "n/a")
    m2.metric("Fund Size (AUM)", _fmt_money(info.get("totalAssets"), "USD") if info.get("totalAssets") else "n/a")
    _expense = _as_fraction(info.get("netExpenseRatio") or info.get("annualReportExpenseRatio"), is_percent=True)
    m3.metric("Expense Ratio", f"{_expense * 100:.2f}%" if _expense is not None else "n/a")
    _yield = _as_fraction(info.get("yield"), is_percent=False)
    m4.metric("Distribution Yield", f"{_yield * 100:.2f}%" if _yield is not None else "n/a")
    m5.metric("Beta (3yr)", f"{info.get('beta3Year') or info.get('beta'):.2f}" if info.get("beta3Year") or info.get("beta") else "n/a")
    _ytd = _as_fraction(info.get("ytdReturn"), is_percent=True)
    m6.metric("YTD Return", f"{_ytd * 100:+.1f}%" if _ytd is not None else "n/a")

def _render_value_diff_pill(
    current_price: float | None,
    value_price: float | None,
    label: str,
    *,
    margin_top: str = "-0.35rem",
    margin_bottom: str = "0.5rem",
) -> None:
    if value_price is None or not current_price or current_price <= 0 or value_price <= 0:
        return

    diff_pct = ((current_price - value_price) / value_price) * 100.0
    if diff_pct > 0:
        badge_bg = "rgba(239, 68, 68, 0.15)"
        badge_color = "#f87171"
        badge_text = f"Current price is {abs(diff_pct):.2f}% above {label}"
    elif diff_pct < 0:
        badge_bg = "rgba(34, 197, 94, 0.15)"
        badge_color = "#4ade80"
        badge_text = f"Current price is {abs(diff_pct):.2f}% below {label}"
    else:
        badge_bg = "rgba(148, 163, 184, 0.15)"
        badge_color = "#cbd5e1"
        badge_text = f"Current price is at {label}"

    st.markdown(
        f"<div style='margin-top:{margin_top}; margin-bottom:{margin_bottom};'>"
        f"<span style='display:inline-block; padding:2px 8px; border-radius:999px; "
        f"font-size:0.78rem; font-weight:600; background:{badge_bg}; color:{badge_color};'>"
        f"{badge_text}</span></div>",
        unsafe_allow_html=True,
    )

def _build_metrics_export_payload(
    fin,
    big5: Big5Result,
    val,
    dcf_val,
    val_res: dict,
    ml_score_display: str,
    ml_score_sub: str,
    ext_quotes: dict[str, Any],
) -> dict[str, Any]:
    ws = big5.wonderfulness(time_horizon="10y")
    fcf_latest = float(fin.free_cash_flow.iloc[-1]) if not fin.free_cash_flow.empty else None
    ltd_latest = float(fin.long_term_debt.iloc[-1]) if not fin.long_term_debt.empty else None
    eq_latest = float(fin.equity.iloc[-1]) if not fin.equity.empty else None

    payload: dict[str, Any] = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "ticker": fin.ticker,
        "company_name": fin.company_name,
        "exchange": fin.exchange,
        "sector": fin.company_sector,
        "industry": fin.company_industry,
        "current_price": fin.current_price,
        "market_cap": fin.market_cap,
        "pe_ratio_ttm": fin.pe_ratio_ttm,
        "eps_ttm": float(fin.eps.iloc[-1]) if not fin.eps.empty else None,
        "headline_eps_ttm": getattr(fin, "headline_eps_ttm", None),
        "book_value_per_share": fin.book_value_per_share,
        "long_term_debt_ttm": ltd_latest,
        "free_cash_flow_ttm": fcf_latest,
        "lt_debt_to_fcf": (ltd_latest / fcf_latest) if (ltd_latest is not None and fcf_latest and fcf_latest > 0) else None,
        "lt_debt_to_equity": (ltd_latest / eq_latest) if (ltd_latest is not None and eq_latest and eq_latest != 0) else None,
        "years_available": fin.years_available,
        "week52_low": fin.week52_low,
        "week52_high": fin.week52_high,
        "ml_score": ml_score_display,
        "ml_score_band": ml_score_sub,
        "wonderfulness_overall": ws.overall,
        "wonderfulness_label": ws.label,
        "wonderfulness_pass_rate": ws.pass_rate,
        "wonderfulness_magnitude": ws.magnitude,
        "wonderfulness_consistency": ws.consistency,
        "model_value_price": getattr(val, "value_price", None),
        "model_mos_price": getattr(val, "mos_price", None),
        "model_growth_rate": getattr(val, "growth_rate", None),
        "model_growth_source": getattr(val, "growth_source", None),
        "dcf_fair_value": getattr(dcf_val, "fair_value", None),
        "dcf_mos_price": getattr(dcf_val, "mos_price", None),
        "dcf_upside_pct": getattr(dcf_val, "upside_pct", None),
        "dcf_verdict": getattr(dcf_val, "verdict", None),
        "other_methods_count": len((val_res or {}).get("details") or {}),
        "external_quotes": ext_quotes,
    }

    big5_df = big5.as_dataframe()
    for _, row in big5_df.iterrows():
        m_key = str(row["metric"]).lower().replace(" ", "_")
        for w in WINDOWS:
            payload[f"big5_{m_key}_{w}yr"] = row.get(f"{w}yr")
        payload[f"big5_{m_key}_pass"] = bool(row.get("pass"))

    return payload

_COMPACT_VAL_CSS = """
<style>
  /* Stretch Your Model card to match the 2x2 grid height */
  .model-val-col [data-testid="stVerticalBlockBorderWrapper"] {
      height: 100%;
  }

  /* Compact 2x2 external valuation cards */
  .compact-val-card [data-testid="stVerticalBlockBorderWrapper"] {
      padding: 0.65rem 0.75rem !important;
  }
  .compact-val-card h5 {
      margin: 0 0 0.35rem 0 !important;
      font-size: 1.0rem !important;
  }
  .compact-val-card [data-testid="stMetricValue"] {
      font-size: 1.15rem !important;
      line-height: 1.1 !important;
  }
  .compact-val-card [data-testid="stMetricLabel"] {
      font-size: 0.70rem !important;
  }
  .compact-val-card .stMarkdown p {
      margin-bottom: 0.2rem !important;
  }
  .compact-val-card hr {
      margin: 0.45rem 0 !important;
  }
  .compact-val-card .stButton button,
  .compact-val-card [data-testid="stPopover"] > button {
      padding-top: 0.2rem !important;
      padding-bottom: 0.2rem !important;
      min-height: 1.9rem !important;
      font-size: 0.76rem !important;
  }
  .compact-val-card [data-testid="stCaptionContainer"] {
      margin-top: 0.15rem !important;
      font-size: 0.68rem !important;
  }
</style>
"""


def _ensure_external_quote_caches(ticker: str) -> None:
    st.session_state.setdefault("jitta_quotes_by_ticker", {})
    st.session_state.setdefault("siq_quotes_by_ticker", {})
    st.session_state.setdefault("gf_quotes_by_ticker", {})
    st.session_state.setdefault("as_quotes_by_ticker", {})
    st.session_state.setdefault("as_resolved_urls", {})
    st.session_state.setdefault("external_val_fetched_tickers", set())
    if ticker:
        st.session_state.setdefault("jitta_session_overrides", {})
        st.session_state.setdefault("siq_session_overrides", {})
        st.session_state.setdefault("gf_session_overrides", {})
        st.session_state.setdefault("as_session_overrides", {})


def _fetch_external_quotes(
    fin,
    *,
    force_refresh: bool = False,
) -> tuple[JittaLiveQuote, StockInvestorIQQuote, GuruFocusQuote, AlphaSpreadQuote]:
    """Fetch all 4 external valuation quotes on demand and cache per ticker in session_state."""
    _ensure_external_quote_caches(fin.ticker)

    j_cache = st.session_state.setdefault("jitta_quotes_by_ticker", {})
    s_cache = st.session_state.setdefault("siq_quotes_by_ticker", {})
    g_cache = st.session_state.setdefault("gf_quotes_by_ticker", {})
    a_cache = st.session_state.setdefault("as_quotes_by_ticker", {})
    fetched_set = st.session_state.setdefault("external_val_fetched_tickers", set())

    j_overrides = st.session_state.setdefault("jitta_session_overrides", {})
    s_overrides = st.session_state.setdefault("siq_session_overrides", {})
    g_overrides = st.session_state.setdefault("gf_session_overrides", {})
    a_overrides = st.session_state.setdefault("as_session_overrides", {})

    if force_refresh:
        for d in (j_overrides, s_overrides, g_overrides, a_overrides):
            d.pop(fin.ticker, None)
        fetched_set.discard(fin.ticker)

    if force_refresh or fin.ticker not in j_cache:
        with st.spinner(f"Fetching Jitta for {fin.ticker}..."):
            j_cache[fin.ticker] = fetch_jitta_live(fin.ticker, fin.exchange or "")

    if force_refresh or fin.ticker not in s_cache:
        with st.spinner(f"Fetching StockInvestorIQ for {fin.ticker}..."):
            s_cache[fin.ticker] = fetch_stockinvestoriq_live(fin.ticker, use_playwright_fallback=True)

    if force_refresh or fin.ticker not in g_cache:
        with st.spinner(f"Fetching GuruFocus for {fin.ticker}..."):
            g_cache[fin.ticker] = fetch_gurufocus_quote(fin.ticker)

    if force_refresh or fin.ticker not in a_cache:
        with st.spinner(f"Fetching Alpha Spread for {fin.ticker}..."):
            a_cache[fin.ticker] = fetch_alphaspread_quote(fin.ticker, exchange=fin.exchange or "")
            _as_quote_fetched = a_cache[fin.ticker]
            if getattr(_as_quote_fetched, "url", None) and getattr(_as_quote_fetched, "source", None) not in ("error", "blocked", "unavailable"):
                st.session_state["as_resolved_urls"][fin.ticker] = _as_quote_fetched.url

    fetched_set.add(fin.ticker)

    return (
        j_overrides.get(fin.ticker, j_cache[fin.ticker]),
        s_overrides.get(fin.ticker, s_cache[fin.ticker]),
        g_overrides.get(fin.ticker, g_cache[fin.ticker]),
        a_overrides.get(fin.ticker, a_cache[fin.ticker]),
    )


def _render_unfetched_card(title: str, link_label: str, url: str) -> None:
    with st.container(border=True):
        st.markdown(f"##### {title}")
        st.caption("Not fetched yet — click **Load All 4 Valuations**.")
        st.divider()
        st.markdown(f"[{link_label}]({url})")


def _render_compact_external_card(
    *,
    title: str,
    value_label: str,
    value_price: float | None,
    curr_price: float | None,
    fin,
    score_label: str,
    score_text: str,
    url: str,
    link_label: str,
    popover_label: str,
    override_key_prefix: str,
    overrides_dict: dict,
    build_override_quote,
    footer_note: str | None = None,
) -> None:
    """Shared compact card renderer for GuruFocus and Trendlyne."""
    with st.container(border=True):
        st.markdown(f"##### {title}")
        mos_price = (value_price * 0.5) if (value_price is not None and value_price > 0) else None
        verdict, detail, color = _verdict_price(curr_price, mos_price, value_price)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                _metric_html(value_label, _fmt_money(value_price, fin.exchange, fin.ticker) if value_price else "n/a"),
                unsafe_allow_html=True,
            )
            _render_value_diff_pill(curr_price, value_price, value_label)
        c2.metric("MOS Buy Price", _fmt_money(mos_price, fin.exchange, fin.ticker) if mos_price else "n/a")

        c3, c4 = st.columns(2)
        _render_verdict_cell(c3, verdict, detail, color)
        c4.metric(score_label, score_text)

        st.divider()
        st.markdown(f"[{link_label}]({url})")
        with st.popover(popover_label, use_container_width=True):
            val_in = st.number_input(
                value_label,
                min_value=0.0,
                value=float(value_price or 0.0),
                step=0.5,
                key=f"{override_key_prefix}_val_{fin.ticker}",
            )
            if st.button("Apply for session", key=f"{override_key_prefix}_save_{fin.ticker}"):
                overrides_dict[fin.ticker] = build_override_quote(val_in or None)
                st.rerun()

        if footer_note:
            st.caption(footer_note)

def render_analyzer() -> None:
    st.markdown(
        '<h2 style="margin-bottom: 0.25rem;">🔍 Stock Analyzer '
        '<span style="font-size: 0.95rem; font-weight: 500; color: #4CAF50; letter-spacing: 0.03em;">'
        '— Separating Wonderful Businesses from the Merely Good</span></h2>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Enter a US-listed ticker (e.g. AAPL, AMZN, KO, NVDA) or an Indian ticker (e.g. RELIANCE, TCS). "
        "Results cover 5 key growth rates, five valuation methods, plus Buffett-style health checks."
    )

    _holdings = get_holding_tickers()
    _NONE = "(none)"
    st.session_state.setdefault("analyzer_ticker_box", "MSFT")

    def _apply_pick() -> None:
        chosen = st.session_state.get("analyzer_pick", _NONE)
        if chosen and chosen != _NONE:
            st.session_state["analyzer_ticker_box"] = chosen
        st.session_state["analyzer_pick"] = _NONE

    st.session_state.setdefault("analyzing", False)
    with st.form("analyze"):
        col_a, col_h, col_b, _ = st.columns([2, 3, 1, 3])
        with col_a:
            ticker = st.text_input("Ticker symbol", max_chars=10, key="analyzer_ticker_box").strip().upper()
        with col_h:
            st.selectbox(
                "Or pick from My Investments",
                key="analyzer_pick",
                options=[_NONE] + [sym for sym, _ in _holdings],
                format_func=lambda s_: s_ if s_ == _NONE else f"{s_}  -  {dict(_holdings).get(s_, '')[:28]}",
                disabled=not _holdings,
            )
        with col_b:
            st.markdown("<div style='height: 28px;color: #FFFFFF'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button(
                "Analyze",
                width="stretch",
                on_click=_apply_pick,)

    if submitted:
        st.session_state["analyzing"] = True
        if st.session_state.get("last_ticker") != ticker:
            st.cache_data.clear()
            st.session_state["valuation_ticker"] = None
            st.session_state["valuation_growth_result"] = None
        suggestion = _suggest_ticker(ticker)
        if suggestion and suggestion != ticker:
            st.warning(f"'{ticker}' looks like a typo. Using '{suggestion}' instead.")
            ticker = suggestion
        st.session_state["last_ticker"] = ticker
        if not ticker:
          st.warning("Please enter a ticker symbol.")
          st.session_state["analyzing"] = False
          return

    if not submitted and "last_ticker" not in st.session_state:
        st.info("Enter a US-listed ticker (e.g. AAPL, MSFT, KO) OR Indian stock ticker (e.g. RELIANCE, TCS, HDFC) and click **Analyze**.")
        return

    symbol = st.session_state.get("last_ticker", ticker)
    if st.session_state.get("valuation_ticker") != symbol:
        st.session_state["valuation_ticker"] = symbol
        st.session_state.pop("valuation_growth_mode", None)
        st.session_state["valuation_growth_result"] = None
        st.session_state.pop("valuation_calculated_mode", None)

    with st.spinner(f"Looking up {symbol}..."):
        try:
            _qtype = (get_ticker(symbol).info or {}).get("quoteType", "").upper()
        except Exception:
            _qtype = ""

    if _qtype in ("ETF", "MUTUALFUND", "INDEX", "CRYPTOCURRENCY", "CURRENCY"):
        st.session_state["analyzing"] = False
        render_etf_dashboard(symbol, get_ticker(symbol))
        return

    try:
        with st.spinner(f"Fetching 10-year financials for {symbol}..."):
            fin = _cached_fetch(symbol)

        _ensure_external_quote_caches(fin.ticker)
        if submitted:
         for k in ("jitta_session_overrides", "siq_session_overrides", "gf_session_overrides", "as_session_overrides"):
             st.session_state[k].pop(fin.ticker, None)
         st.session_state.get("as_resolved_urls", {}).pop(fin.ticker, None)
         st.session_state["external_val_fetched_tickers"].discard(fin.ticker)
    except Exception as e:
        st.session_state["analyzing"] = False
        st.error(f"Unexpected error fetching {symbol}: {e}")
        if st.button(f"🧹 Clear cache for {symbol} and try again", key=f"fix_{symbol}") and clear_yfinance_cache(symbol):
            st.cache_data.clear()
            st.rerun()
        return

    st.subheader(f"{fin.company_name} ({fin.ticker})")
    if fin.company_summary or fin.company_sector or fin.company_industry or fin.company_country:
        with st.expander("Company Summary:", expanded=True):
            _label = " · ".join(
                p for p in [
                    fin.company_industry or fin.company_sector,
                    {"United States": "USA", "USA": "USA", "US": "USA"}.get(fin.company_country, fin.company_country),
                ] if p
            )
            if _label:
                st.markdown(f'<div style="color:#9aa0a6; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:0.5rem;">{_label}</div>', unsafe_allow_html=True)
            if fin.company_summary:
                st.markdown(_first_n_sentences(fin.company_summary, 2))
            else:
                st.caption("Detailed summary unavailable for this ticker.")
    else:
        with st.expander("Company Summary:", expanded=False):
            st.caption("Company Description not available for this ticker.")

    _eps_ttm = float(fin.eps.iloc[-1]) if not fin.eps.empty else None
    big5 = compute_big5(fin)
    _all_big5 = {
        "eps": big5.eps.values, "fcf": big5.fcf.values, "sales": big5.sales.values,
        "equity": big5.equity.values, "roic": big5.roic.values,
    }
    _cached_model_growth, _ = get_model_growth(fin, _all_big5)
    big5_eps_g = eps_median_growth(_all_big5["eps"])

    _fg = getattr(fin, "analyst_forward_growth", None)
    fin._analyst_growth_for_model = _cached_model_growth
    fin._analyst_growth_raw_display = _fg if _fg is not None else getattr(fin, "analyst_5yr_growth", None)
    fin._analyst_growth_label_src = getattr(fin, "analyst_forward_growth_source", "") or ("+1y" if _fg is not None else "trailing")

    _headline_eps = getattr(fin, "headline_eps_ttm", None)
    _latest_eps = float(_headline_eps) if (_headline_eps is not None and _headline_eps > 0) else _eps_ttm
    _normalized_eps = None
    if _latest_eps is not None and _latest_eps <= 0 and not fin.eps.empty:
        pos = fin.eps[fin.eps > 0]
        if not pos.empty:
            _normalized_eps = float(pos.mean())
    current_eps = _normalized_eps if _normalized_eps is not None else _latest_eps
    eps_for_valuation = current_eps

    _MODEL_MODE = "Model (lower of Big 5 & analyst)"
    mode_options = (
        ([_MODEL_MODE] if _cached_model_growth is not None else [])
        + ["Value conservative"]
        + (["Big 5 EPS growth"] if big5_eps_g is not None else [])
        + (["Analyst 5Y growth"] if fin.analyst_5yr_growth is not None else [])
        + ["Custom"]
    )
    st.session_state.setdefault("valuation_growth_result", None)
    st.session_state.setdefault("custom_growth_rate", 0)
    if st.session_state.get("valuation_growth_mode") not in mode_options:
        st.session_state["valuation_growth_mode"] = mode_options[0]
    selected_growth_mode = st.session_state["valuation_growth_mode"]

    _growth_override = None if selected_growth_mode == _MODEL_MODE else get_ui_growth_rate(
        mode=selected_growth_mode,
        fin=fin,
        big5_values=_all_big5,
        custom_pct=float(st.session_state.get("custom_growth_rate", 0) or 0),
    )

    val = st.session_state.get("valuation_growth_result")
    _res = None
    if val is None:
        _res = analyze_ticker_safe(
            symbol,
            fin=fin,
            time_horizon="10y",
            discount_rate=st.session_state.get("valuation_discount_rate", 0.15),
            mos=st.session_state.get("valuation_mos_pct", 50) / 100.0,
            growth_override=_growth_override,
            valuation_method="model",
            include_ml=False,
            is_custom_growth=(selected_growth_mode == "Custom"),
        )
        st.session_state["valuation_analysis_res"] = _res
        if _res.details and "Value Price" in _res.details:
            val = _res.details["Value Price"]
            st.session_state["valuation_calculated_mode"] = selected_growth_mode
        elif _res.value_price is not None:
            from dataclasses import dataclass as _dc
            @_dc
            class FallbackVal:
                value_price: float
                mos_price: float
                growth_rate: float
                future_pe: float = 0.0
                future_eps: float = 0.0
                future_price: float = 0.0
                discount_rate: float = 0.15
                horizon_years: int = 10
                growth_source: str = "Median Fallback"
                current_eps: float = 0.0
            val = FallbackVal(
                value_price=_res.value_price,
                mos_price=_res.mos_price or (_res.value_price * (1 - st.session_state.get("valuation_mos_pct", 50) / 100.0)),
                growth_rate=_res.growth_rate or 0.0,
                growth_source=_res.growth_source or "Median Fallback",
                current_eps=_res.current_eps or 0.0,
            )
            st.session_state["valuation_calculated_mode"] = "Median (Fallback)"
        st.session_state["valuation_growth_result"] = val



    v_verdict, v_detail, v_color = _verdict_price(fin.current_price, val.mos_price if val else None, val.value_price if val else None)

    _show_split_warning = False
    if getattr(fin, "data_source", "").startswith("edgar") and not fin.eps.empty and len(fin.eps) >= 3:
        ratios = fin.eps.diff() / fin.eps.shift(1).abs()
        _show_split_warning = bool((ratios.abs() > 0.5).any())

    if _show_split_warning:
        st.caption("Note: EDGAR reports EPS as-filed (not split-adjusted); large year-over-year jumps may reflect a stock split.")

    st.markdown('### Big 5 Growth Rates — <span style="color: #00E676;">Is this a Wonderful Company?</span>', unsafe_allow_html=True)
    st.caption('As per Buffett, a wonderful business has a durable competitive advantage — a "wide moat". Ideally, all five metrics below should show historical growth rates of 10% or more per year over the 10, 5, 3, and 1-year windows. All these numbers are Compounded Annual Growth Rates (CAGRs).')
    st.caption("Note: ROIC is shown as a period-average return, not a CAGR.")



    _render_big5_table(big5)
    
    _intrinsic_sub = ""
    _intrinsic_color = "#9aa0a6"
    if val and fin.current_price and getattr(val, "value_price", None) and val.value_price > 0:
        if fin.current_price >= val.value_price:
            _pct_above = ((fin.current_price - val.value_price) / val.value_price) * 100.0
            _multiple = fin.current_price / val.value_price
            _intrinsic_sub = f"{_multiple:.1f}x Value Price ({_pct_above:,.0f}% above)" if _pct_above >= 200.0 else f"{_pct_above:.1f}% above Value Price"
            _intrinsic_color = "#FFA726"
        else:
            _pct_below = ((val.value_price - fin.current_price) / val.value_price) * 100.0
            _intrinsic_sub = f"{_pct_below:.1f}% below Value Price"
            _intrinsic_color = "#00E676"

    top1, top2, top3, top4, top5, top6, top7, top8 = st.columns([1, 1.4, 1, 1, 1, 1, 1, 1.2])
    top1.markdown(_metric_html("Current Price", _fmt_money(fin.current_price, fin.exchange, fin.ticker), sub=_intrinsic_sub, sub_color=_intrinsic_color), unsafe_allow_html=True)
    top2.metric("Market Cap", _fmt_money(fin.market_cap, fin.exchange, fin.ticker))

    _eps_sub = ""
    if (
        _eps_ttm is not None and _eps_ttm != 0
        and getattr(fin, "headline_eps_ttm", None) is not None
        and abs(fin.headline_eps_ttm - _eps_ttm) / abs(_eps_ttm) > 0.02
    ):
        _eps_sub = f"Non-GAAP: {_fmt_money(fin.headline_eps_ttm, fin.exchange or 'USD')}"
    top3.markdown(
        _metric_html(
            "EPS (Diluted)",
            _fmt_money(_eps_ttm, fin.exchange or "USD"),
            sub=_eps_sub,
            sub_color="#9aa0a6",
            help_text="Diluted EPS from SEC filings (GAAP). Non-GAAP is headline adjusted EPS.",
        ),
        unsafe_allow_html=True,
    )
    top4.metric("TTM P/E", f"{fin.pe_ratio_ttm:.1f}" if fin.pe_ratio_ttm else "n/a")

    _ltd_ttm = float(fin.long_term_debt.iloc[-1]) if not fin.long_term_debt.empty else None
    _fcf_ttm = float(fin.free_cash_flow.iloc[-1]) if not fin.free_cash_flow.empty else None
    if _ltd_ttm is None:
        _debt_value, _debt_color, _debt_sub = "n/a", "#9AA0A6", ""
    elif _ltd_ttm <= 0:
        _debt_value, _debt_color, _debt_sub = "$0", "#9AA0A6", "debt-free"
    elif _fcf_ttm is None:
        _debt_value, _debt_color, _debt_sub = _fmt_money(_ltd_ttm, fin.exchange, fin.ticker), "#9AA0A6", "no FCF data"
    elif _fcf_ttm <= 0:
        _debt_value, _debt_color, _debt_sub = _fmt_money(_ltd_ttm, fin.exchange, fin.ticker), "#EF5350", "⚠ SEVERE · negative FCF"
    else:
        _years_to_pay = _ltd_ttm / _fcf_ttm
        _debt_value = _fmt_money(_ltd_ttm, fin.exchange, fin.ticker)
        if _years_to_pay > 5:
            _debt_color, _debt_sub = "#EF5350", f"{_years_to_pay:.1f}× FCF · Heavy"
        elif _years_to_pay > 3:
            _debt_color, _debt_sub = "#FFC107", f"{_years_to_pay:.1f}× FCF · Elevated"
        else:
            _debt_color, _debt_sub = "#00E676", f"{_years_to_pay:.1f}× FCF · Healthy"
    top5.markdown(_metric_html("LT Debt", _debt_value, sub=_debt_sub, sub_color=_debt_color, help_text="Long-term debt ÷ TTM FCF."), unsafe_allow_html=True)
    top6.metric("BVPS", _fmt_money(fin.book_value_per_share, fin.exchange, fin.ticker))

    _hist_high = _hist_low = None
    if getattr(fin, "years_available", 0) > 0:
        try:
            _hist = get_ticker(symbol).history(period=f"{fin.years_available}y")
            if not _hist.empty:
                _hist_high = float(_hist["High"].max())
                _hist_low = float(_hist["Low"].min())
        except Exception:
            pass
    _yr_sub = f"High: {_fmt_money(_hist_high, fin.exchange, fin.ticker)} | Low: {_fmt_money(_hist_low, fin.exchange, fin.ticker)}" if (_hist_high and _hist_low) else ""
    top7.markdown(_metric_html("Years of data", str(fin.years_available), sub=_yr_sub, sub_color="#9aa0a6"), unsafe_allow_html=True)

    if getattr(fin, "week52_high", None) and getattr(fin, "week52_low", None) and fin.week52_high > fin.week52_low:
        _w52_pct = (fin.current_price - fin.week52_low) / (fin.week52_high - fin.week52_low) * 100 if fin.current_price else None
        _w52_sub = f"Current ${fin.current_price:,.2f} ({_w52_pct:.0f}%)" if (fin.current_price and _w52_pct is not None) else ""
        top8.markdown(_metric_html("52-Week Range", f"${fin.week52_low:,.0f} – ${fin.week52_high:,.0f}", sub=_w52_sub, sub_color="#9aa0a6"), unsafe_allow_html=True)
    elif getattr(fin, "week52_high", None) and getattr(fin, "week52_low", None):
        top8.markdown(_metric_html("52-Week Range", f"${fin.week52_low:,.0f} – ${fin.week52_high:,.0f}"), unsafe_allow_html=True)
    else:
        top8.metric("52-Week Range", "n/a")

    ml_score_display = "n/a"
    ml_score_sub = "Not enough data to score."
    _band_color = "#9aa0a6"
    ml_score_help = "Estimated probability (0–100) that this stock beats the S&P 500 over the next 3 years."
    try:
        import yfinance as yf
        _pe = fin.pe_ratio_ttm
        if _pe is None and getattr(fin, "current_price", None) and not fin.eps.empty:
            _eps_last = float(fin.eps.iloc[-1])
            if _eps_last > 0:
                _pe = fin.current_price / _eps_last
        if _pe is not None and 0 < float(_pe) <= 100:
            price_hist = None
            try:
                _hist = yf.Ticker(symbol).history(period="10y")
                if not _hist.empty:
                    _hist.index = _hist.index.tz_localize(None)
                    price_hist = _hist["Close"].dropna().sort_index()
            except Exception:
                price_hist = None
            feats = compute_ml_features(fin, big5, float(_pe), price_history=price_hist)
            ml_prob = predict_beat_sp500_prob(feats)
            ml_score_display = f"{ml_prob * 100:.0f}"
            _band_label, _band_meaning = ml_score_band(ml_prob * 100)
            _band_color = {"Strong": "#00E676", "Favorable": "#A5D6A7", "Neutral": "#9aa0a6", "Below average": "#FFC107", "Weak": "#EF5350"}.get(_band_label, "#9aa0a6")
            ml_score_sub = f"{_band_label} — {_band_meaning}"
    except Exception as e:
        ml_score_help = f"ML Score unavailable: {type(e).__name__}"
    st.markdown(_metric_html("ML Score (P beat S&P 3y)", ml_score_display, sub=ml_score_sub, sub_color=_band_color, help_text=ml_score_help), unsafe_allow_html=True)

    def _build_quality_card(label, metric, threshold, is_pct=True):
        if metric is None or metric.values.get(10) is None:
            return f'<div style="flex:1;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.1);border-radius:8px;padding:0.6rem 1rem;"><div style="font-size:0.75rem;color:#9aa0a6;">{label}</div><div style="font-size:1.1rem;color:#9aa0a6;">n/a</div></div>'
        v = metric.values.get(10)
        passed = v >= threshold
        val_str = f"{v * 100:.1f}%" if is_pct else f"{v:.2f}x"
        tgt_str = f"Target: >{threshold * 100:.0f}%" if is_pct else f"Target: >{threshold:.2f}x"
        color = "#00E676" if passed else "#EF5350"
        status = "PASS" if passed else "FAIL"
        return f'<div style="flex:1;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.1);border-left:3px solid {color};border-radius:8px;padding:0.6rem 1rem;"><div style="font-size:0.75rem;color:#9aa0a6;">{label}</div><div style="display:flex;justify-content:space-between;"><div style="font-size:1.2rem;font-weight:600;color:{color};">{val_str}</div><div style="font-size:0.75rem;font-weight:600;color:{color};">{status}</div></div><div style="font-size:0.65rem;color:#9aa0a6;">{tgt_str}</div></div>'

    st.markdown(
        f'<div style="display:flex;gap:1rem;margin:0.75rem 0 1rem;">'
        f'{_build_quality_card("Cash Conversion", big5.cash_conversion, 0.80, True)}'
        f'{_build_quality_card("Discount to Fair Value (FCF)", big5.discount_fcf, 0.30, True)}'
        f'{_build_quality_card("Discount to Fair Value (NP)", big5.discount_np, 0.30, True)}'
        f'</div>',
        unsafe_allow_html=True,
    )

    _ws = big5.wonderfulness(time_horizon="10y")
    _ws_color_hex = _COLOR_HEX[_ws.color]
    _bar_pct = int(round(_ws.overall * 10))
    _strength_html = " · ".join(f"<span style='color:#b6f0b6'>{s}</span>" for s in _ws.strengths) if _ws.strengths else "<span style='color:#9aa0a6'>—</span>"
    _weakness_html = " · ".join(f"<span style='color:#f0b6b6'>{s}</span>" for s in _ws.weaknesses) if _ws.weaknesses else "<span style='color:#9aa0a6'>—</span>"
    st.markdown(
        f'<div style="border-radius:10px;padding:1rem 1.25rem;margin:0.5rem 0 1rem;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);">'
        f'<div style="font-size:0.8rem;color:#9aa0a6;text-transform:uppercase;">How wonderful is the company:</div>'
        f'<div style="display:flex;align-items:baseline;gap:1rem;">'
        f'<div style="font-size:2.5rem;font-weight:700;color:{_ws_color_hex};">{_ws.overall:.1f}<span style="font-size:1.1rem;color:#9aa0a6;">/10</span></div>'
        f'<div><div style="font-size:1.2rem;font-weight:600;color:{_ws_color_hex};">{_ws.label}</div><div style="font-size:0.8rem;color:#9aa0a6;">{_ws.checks_passed}/{_ws.checks_total} checks pass 10%</div></div>'
        f'</div>'
        f'<div style="height:6px;background:rgba(255,255,255,0.08);border-radius:4px;margin:0.6rem 0;overflow:hidden;"><div style="height:100%;width:{_bar_pct}%;background:{_ws_color_hex};"></div></div>'
        f'<div style="font-size:0.8rem;color:#c5c8cd;"><strong>Strengths:</strong> {_strength_html} · <strong>Weaknesses:</strong> {_weakness_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    val_hdr_l, val_hdr_r = st.columns([3, 1.3], vertical_alignment="center")
    with val_hdr_l:
        st.markdown("### Valuation")
    with val_hdr_r:
        _ensure_external_quote_caches(fin.ticker)
        _ext_loaded = fin.ticker in st.session_state["external_val_fetched_tickers"]
        _btn_label = "🔄 Compute or Refresh 4 Valuations" if _ext_loaded else "⚡ Load All 4 Valuations"
        load_externals_btn = st.button(_btn_label, key=f"load_ext_vals_{fin.ticker}", use_container_width=True)

    st.session_state.setdefault("valuation_discount_rate", 0.15)
    st.session_state.setdefault("valuation_mos_pct", 50)
    st.markdown(_COMPACT_VAL_CSS, unsafe_allow_html=True)

    if load_externals_btn:
        _fetch_external_quotes(fin, force_refresh=_ext_loaded)
        st.rerun()

    _ext_loaded = fin.ticker in st.session_state["external_val_fetched_tickers"]
    j_overrides = st.session_state["jitta_session_overrides"]
    siq_overrides = st.session_state["siq_session_overrides"]
    gf_overrides = st.session_state["gf_session_overrides"]
    as_overrides = st.session_state["as_session_overrides"]

    j_quote = siq_quote = gf_quote = as_quote = None
    j_val = {"line_price": None}
    if _ext_loaded:
        j_quote = j_overrides.get(fin.ticker, st.session_state["jitta_quotes_by_ticker"][fin.ticker])
        siq_quote = siq_overrides.get(fin.ticker, st.session_state["siq_quotes_by_ticker"][fin.ticker])
        gf_quote = gf_overrides.get(fin.ticker, st.session_state["gf_quotes_by_ticker"][fin.ticker])
        as_quote = as_overrides.get(fin.ticker, st.session_state["as_quotes_by_ticker"][fin.ticker])
        
        j_val = compute_jitta_valuation(
            jitta_price=j_quote.jitta_price,
            offset_pct=j_quote.offset_pct,
            is_over=j_quote.is_over,
            live_price=fin.current_price,
        )

    col_model, col_ext = st.columns([1.22, 1.78], gap="medium")
    curr_price = getattr(fin, "current_price", None)

    with col_model:
        st.markdown('<div class="model-val-col">', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("#### Your Model (Rule #1)")
            m1, m2 = st.columns(2)
            with m1:
                st.markdown(_metric_html("Value Price", _fmt_money(val.value_price, fin.exchange, fin.ticker) if val else "n/a"), unsafe_allow_html=True)
                _render_value_diff_pill(curr_price, val.value_price if val else None, "Model Value")
            m2.metric("MOS Buy Price", _fmt_money(val.mos_price, fin.exchange, fin.ticker) if val else "n/a")

            m3, m4, m5 = st.columns(3)
            m3.metric("Current Price", _fmt_money(curr_price, fin.exchange, fin.ticker))
            _render_verdict_cell(m4, v_verdict, v_detail, v_color)
            _render_analyst_cell(m5, fin)

            st.divider()
            selected_growth_mode = st.radio(
                "Growth source",
                options=mode_options,
                format_func=lambda mode: {
                    _MODEL_MODE: f"Model: {_fmt_pct(_cached_model_growth)}",
                    "Value conservative": "Value Conservative: 15.0%",
                    "Big 5 EPS growth": f"Big 5 EPS: {_fmt_pct(big5_eps_g)}",
                    "Analyst 5Y growth": f"Analyst 5Y: {_fmt_pct(fin.analyst_5yr_growth)}",
                    "Custom": "Custom",
                }.get(mode, mode),
                key="valuation_growth_mode",
            )
            c_inp, c_btn = st.columns([1.2, 1.3], vertical_alignment="center")
            with c_inp:
                st.number_input("Custom %", value=10, min_value=1, max_value=500, step=1, key="custom_growth_rate", disabled=(selected_growth_mode != "Custom"), label_visibility="collapsed")
            with c_btn:
                revalue_button = st.button("RE-VALUATE", key="revaluate_btn", use_container_width=True)

            discount_options = [0.15, 0.10]
            _prev_disc = st.session_state["valuation_discount_rate"] if st.session_state["valuation_discount_rate"] in discount_options else 0.15
            selected_discount = st.selectbox(
                "Discount rate",
                options=discount_options,
                index=discount_options.index(_prev_disc),
                format_func=lambda r: "15% (Rule #1)" if r == 0.15 else "10% (Buffett)",
                key="valuation_discount_select",
            )
            selected_mos_pct = int(st.session_state["valuation_mos_pct"])
            st.markdown("<div style='height: 3.2rem;'></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_ext:
        st.markdown('<div class="compact-val-card">', unsafe_allow_html=True)
        top_l, top_r = st.columns(2, gap="small")

        with top_l:
            if not _ext_loaded or j_quote is None:
                _render_unfetched_card("Jitta", "Open on Jitta", f"https://www.jitta.com/stock/{fin.ticker.lower()}")
            else:
                with st.container(border=True):
                    st.markdown("##### Jitta")
                    j_mos, j_verdict, j_detail, j_color = compute_jitta_mos_and_verdict(curr_price, j_val.get("line_price"), j_quote.score, 0.50)
                    jm1, jm2 = st.columns(2)
                    with jm1:
                        st.markdown(_metric_html("Jitta Value", _fmt_money(j_val["line_price"], fin.exchange, fin.ticker) if j_val["line_price"] is not None else "n/a"), unsafe_allow_html=True)
                        _render_value_diff_pill(curr_price, j_val.get("line_price"), "Jitta Value")
                    jm2.metric("MOS Buy Price", _fmt_money(j_mos, fin.exchange, fin.ticker) if j_mos is not None else "n/a")
                    jm3, jm4 = st.columns(2)
                    _render_verdict_cell(jm3, j_verdict, j_detail, j_color)
                    jm4.metric("Jitta Score", f"{j_quote.score:.2f}" if j_quote.score is not None else "n/a")
                    st.divider()
                    st.markdown(f"[Open on Jitta]({j_quote.url})")
                    with st.popover("Set Jitta values (session)", use_container_width=True):
                        m_score = st.number_input("Score", value=float(j_quote.score or 0.0), step=0.01, key=f"j_score_{fin.ticker}")
                        m_price = st.number_input("Jitta ref price", value=float(j_quote.jitta_price or curr_price or 0.0), step=0.01, key=f"j_px_{fin.ticker}")
                        m_pct = st.number_input("% Over/Under Line", value=float(abs(j_quote.offset_pct or 0.0)), step=0.01, key=f"j_pct_{fin.ticker}")
                        m_dir = st.selectbox("Position", options=["Over Jitta Line", "Under Jitta Line"], index=0 if j_quote.is_over else 1, key=f"j_dir_{fin.ticker}")
                        if st.button("Apply for session", key=f"j_save_{fin.ticker}"):
                            j_overrides[fin.ticker] = JittaLiveQuote(score=m_score or None, jitta_price=m_price or None, offset_pct=m_pct or None, is_over=(m_dir == "Over Jitta Line"), url=j_quote.url, source="manual_session")
                            st.rerun()

        with top_r:
            if not _ext_loaded or siq_quote is None:
                _render_unfetched_card("StockInvestorIQ", "Open StockInvestorIQ", f"https://www.stockinvestoriq.com/stocks/{fin.ticker}")
            else:
                siq_override = siq_overrides.get(fin.ticker)
                scraped_base = getattr(siq_quote, "base_price", None)
                scraped_val = scraped_base if scraped_base is not None else getattr(siq_quote, "value_price", None)
                siq_val = siq_override.value_price if (siq_override and siq_override.value_price is not None) else scraped_val
                with st.container(border=True):
                    st.markdown("##### StockInvestorIQ")
                    s_mos, s_verdict, s_detail, s_color = compute_siq_mos_and_verdict(curr_price, siq_val, siq_quote.value_score, siq_quote.quality_score, 0.50)
                    sm1, sm2 = st.columns(2)
                    with sm1:
                        st.markdown(_metric_html("SIQ Value", _fmt_money(siq_val, fin.exchange, fin.ticker) if siq_val is not None else "—"), unsafe_allow_html=True)
                        _render_value_diff_pill(curr_price, siq_val, "SIQ Value")
                    sm2.metric("MOS Buy Price", _fmt_money(s_mos, fin.exchange, fin.ticker) if s_mos is not None else "—")
                    sm3, sm4 = st.columns(2)
                    _render_verdict_cell(sm3, s_verdict, s_detail, s_color)
                    sm4.metric("SIQ IQ", f"{siq_quote.value_score or '—'} / {siq_quote.quality_score or '—'}")
                    st.divider()
                    st.markdown(f"[Open StockInvestorIQ]({siq_quote.url})")
                    with st.popover("SIQ override (session)", use_container_width=True):
                        m_val = st.number_input("Hard Value Price override", min_value=0.0, value=float(siq_val or 0.0), step=0.01, key=f"siq_val_{fin.ticker}")
                        if st.button("Apply for session", key=f"siq_save_{fin.ticker}"):
                            siq_overrides[fin.ticker] = StockInvestorIQQuote(value_price=m_val or None, mos_price=None, quality_score=siq_quote.quality_score, value_score=siq_quote.value_score, url=siq_quote.url, source="manual_session")
                            st.rerun()
                    if any(x is not None for x in (siq_quote.bear_price, siq_quote.base_price, siq_quote.bull_price)):
                        st.caption(f"Bear/Base/Bull: {siq_quote.bear_price or '—'}/{siq_quote.base_price or '—'}/{siq_quote.bull_price or '—'}")

        bot_l, bot_r = st.columns(2, gap="small")
        with bot_l:
            if not _ext_loaded or gf_quote is None:
                _render_unfetched_card("GuruFocus", "Open on GuruFocus", f"https://www.gurufocus.com/stock/{fin.ticker}/valuation")
            else:
                _render_compact_external_card(
                    title="GuruFocus",
                    value_label="GF Value",
                    value_price=gf_quote.value_price,
                    curr_price=curr_price,
                    fin=fin,
                    score_label="GF Score",
                    score_text=f"{gf_quote.gf_score}/100" if gf_quote.gf_score is not None else "n/a",
                    url=gf_quote.url,
                    link_label="Open on GuruFocus",
                    popover_label="Set GF Value (session)",
                    override_key_prefix="gf",
                    overrides_dict=gf_overrides,
                    build_override_quote=lambda v: GuruFocusQuote(ticker=fin.ticker, url=gf_quote.url, value_price=v, gf_score=gf_quote.gf_score, source="manual_session"),
                    footer_note=gf_quote.error if gf_quote.source == "error" else gf_quote.status,
                )
        with bot_r:
            if not _ext_loaded or as_quote is None:
                _as_url = _alphaspread_display_url(
                    fin.ticker,
                    fin.exchange,
                    resolved_urls=st.session_state.get("as_resolved_urls"),
                )
                _render_unfetched_card("Alpha Spread", "Open on Alpha Spread", _as_url)
            else:
                _footer = " · ".join(
                    x for x in (
                        as_quote.method_note,
                        as_quote.updated_label,
                        as_quote.error if as_quote.source in ("error", "blocked", "partial") else None,
                    ) if x
                ) or None
                _render_compact_external_card(
                    title="Alpha Spread",
                    value_label="Intrinsic Value",
                    value_price=as_quote.value_price,
                    curr_price=curr_price,
                    fin=fin,
                    score_label="Model",
                    score_text="Base Case" if as_quote.value_price is not None else "n/a",
                    url=as_quote.url,
                    link_label="Open on Alpha Spread",
                    popover_label="Set Alpha Spread (session)",
                    override_key_prefix="as",
                    overrides_dict=as_overrides,
                    build_override_quote=lambda v: AlphaSpreadQuote(
                        ticker=fin.ticker,
                        url=as_quote.url,
                        value_price=v,
                        method_note="Manual Override",
                        source="manual_session",
                    ),
                    footer_note=_footer,
                )
        st.markdown("</div>", unsafe_allow_html=True)

    _current_inputs = (selected_growth_mode, st.session_state.get("custom_growth_rate"), selected_discount, selected_mos_pct)
    if st.session_state.get("_last_valuation_inputs") != _current_inputs or revalue_button:
        st.session_state["_last_valuation_inputs"] = _current_inputs
        st.session_state["valuation_discount_rate"] = selected_discount
        st.session_state["valuation_mos_pct"] = selected_mos_pct
        st.session_state["valuation_growth_result"] = None
        st.session_state.pop("valuation_analysis_res", None)
        if revalue_button:
            st.rerun()
    
    # -- Old Code as is ----
    if val is not None:
        with st.expander("How the value Price was calculated"):
            _model_g, _ = get_model_growth(fin, _all_big5)
            _big5_g_txt = _fmt_pct(_model_g)
            _analyst_g_txt = _fmt_pct(fin.analyst_5yr_growth)
            _hist_pe_txt = f"{fin.pe_ratio_ttm:.1f}" if fin.pe_ratio_ttm else "no data"
            _pe_from_growth = val.growth_rate * 100 * 2
            _mos_pct_int = int(round(100 * (1 - val.mos_price / val.value_price))) if val.value_price else 50
            _source_txt = val.growth_source or selected_growth_mode

            st.markdown(f"""
**Step 1 — Growth rate (from the selected source; "Model" uses the lower of Big 5 & analyst)**
- Big 5 EPS growth (median of the 10/5/3-year windows): **{_big5_g_txt}**
- Analyst growth: **{_analyst_g_txt}**
- Selected / used: **{_fmt_pct(val.growth_rate)}** *(source: `{_source_txt}`; "Value conservative" fixes this at 15%)*

**Step 2 — Estimate future P/E (Rule #1 uses the lower of historical P/E and 2 × growth rate)**
- Historical TTM P/E: **{_hist_pe_txt}**
- 2 × growth rate ({val.growth_rate * 100:.1f}%): **{_pe_from_growth:.1f}**
- Chosen future P/E: **{val.future_pe:.2f}**

**Step 3 — Project EPS {val.horizon_years} years forward (Rule #1 single-stage compounding)**
- = {val.current_eps:.2f} × (1 + {val.growth_rate:.4f})^{val.horizon_years}
- = **{val.future_eps:.2f}**

**Step 4 — Future stock price**
- Future EPS × Future P/E
- = {val.future_eps:.2f} × {val.future_pe:.2f}
- = **{_fmt_money(val.future_price, fin.exchange, fin.ticker)}**

**Step 5 — Discount back to today at {_fmt_pct(val.discount_rate)} (MARR)**
- Future price ÷ (1 + {val.discount_rate:.2f})^{val.horizon_years}
- = **{_fmt_money(val.value_price, fin.exchange, fin.ticker)}**  ← *Value Price*

**Step 6 — Apply {_mos_pct_int}% Margin of Safety**
- Value Price × {1 - _mos_pct_int / 100:.2f}
- = **{_fmt_money(val.mos_price, fin.exchange, fin.ticker)}**  ← *MOS Buy Price*
""".strip())

    st.markdown("#### DCF Method Valuation")
    st.caption("Discounted Cash Flow — projects free cash flow forward and discounts it back to today. Adjust the two assumptions below; only this section reacts to the sliders. Note:DCF growth is capped at a maximum of 30% to prevent unrealistic valuations.")
    dcf_col1, dcf_col2 = st.columns(2)
    with dcf_col1: dcf_discount = st.slider("DCF discount rate", min_value=6.0, max_value=15.0, value=10.0, step=0.5, format="%.1f%%", help="Required annual return.", key="dcf_discount_slider") / 100
    with dcf_col2: dcf_terminal = st.slider("DCF terminal growth", min_value=0.0, max_value=4.0, value=2.5, step=0.5, format="%.1f%%", help="Perpetual growth rate after the fade period.", key="dcf_terminal_slider") / 100

    _fcf_ttm_dcf = float(fin.free_cash_flow.iloc[-1]) if not fin.free_cash_flow.empty else None
    # Use the growth rate from the radio button (or custom input), not the historical Big 5
    _growth_dcf = _growth_override if _growth_override is not None else big5_eps_g
    _dcf_val = dcf_two_stage(fcf_ttm=_fcf_ttm_dcf, shares_out=fin.shares_outstanding, current_price=fin.current_price, growth_rate=_growth_dcf, discount_rate=dcf_discount, terminal_growth=dcf_terminal)
    if _dcf_val is None: st.info("DCF not computable — needs positive TTM free cash flow and shares outstanding.")
    else:
        d1, d2, d3, d4 = st.columns(4)
        with d1: st.metric("DCF Fair Value", _fmt_money(_dcf_val.fair_value, fin.exchange, fin.ticker))
        with d2: st.metric("DCF MOS Buy Price", _fmt_money(_dcf_val.mos_price, fin.exchange, fin.ticker))
        with d3: st.metric("DCF Upside", _fmt_pct(_dcf_val.upside_pct) if _dcf_val.upside_pct is not None else "n/a")        
        with d4: st.metric("DCF Verdict", _normalize_verdict_label(_dcf_val.verdict))

    st.markdown("---")
    if current_eps is None or current_eps <= 0:
        st.markdown("#### Price-to-Sales (P/S) Valuation")
        st.caption("Since this company has negative earnings or missing data, we use a Price-to-Sales multiple to estimate fair value.")
        _revenue_ttm = float(fin.revenue.iloc[-1]) if not fin.revenue.empty else None
        _shares = fin.shares_outstanding
        if _revenue_ttm and _revenue_ttm > 0 and _shares and _shares > 0:
            _sales_per_share = _revenue_ttm / _shares
            ps_col1, ps_col2 = st.columns(2)
            with ps_col1: _fair_ps_multiple = st.slider("Fair P/S Multiple", min_value=1.0, max_value=30.0, value=10.0, step=1.0, help="A 10x multiple means you are willing to pay $10 for every $1 of revenue.")
            _fair_value_ps = _sales_per_share * _fair_ps_multiple
            _mos_ps = _fair_value_ps * 0.75
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Revenue (TTM)", _fmt_money(_revenue_ttm, fin.exchange, fin.ticker))
            col2.metric("Sales Per Share", _fmt_money(_sales_per_share, fin.exchange, fin.ticker))
            col3.metric("Fair Value (P/S)", _fmt_money(_fair_value_ps, fin.exchange, fin.ticker))
            col4.metric("P/S MOS Buy", _fmt_money(_mos_ps, fin.exchange, fin.ticker))
            if fin.current_price:
                _upside_ps = (_fair_value_ps - fin.current_price) / fin.current_price
                if _upside_ps > 0: st.success(f"Stock is **{_upside_ps*100:.1f}% below** its P/S fair value.")
                else: st.warning(f"Stock is **{abs(_upside_ps)*100:.1f}% above** its P/S fair value.")
        else: st.info("Cannot calculate P/S — missing Revenue or Shares Outstanding.")
        st.markdown("---")

    with st.expander("⚙️ Assumptions for the other methods", expanded=False):
        a_col1, a_col2 = st.columns(2)
        with a_col1: aaa_yield = st.slider("AAA corporate bond yield (Graham Formula)", min_value=2.0, max_value=10.0, value=4.5, step=0.5, format="%.1f%%", help="Used in Graham's revised 1974 formula.", key="aaa_yield_slider") / 100
        with a_col2: mos_pct = st.slider("Margin of Safety (Lynch/Graham/PEG)", min_value=10.0, max_value=60.0, value=25.0, step=5.0, format="%.1f%%", help="Discount applied to fair value to get a buy price.", key="mos_pct_slider") / 100

    _tip_other = _VERDICT_TOOLTIPS.get("BUY", "").replace('"', "&quot;")
    st.markdown(f'<h3 style="margin-bottom: 0.25rem;">Other Intrinsic Value Methods <span title="{_tip_other}" style="cursor: help; color: #4CAF50; font-size: 0.9rem; margin-left: 6px;">&#9432;</span></h3>', unsafe_allow_html=True)
    st.caption("Multiple valuation lenses on the same ticker. Each shows fair value, a margin-of-safety buy price, upside vs current, and a verdict. No single method is right — look for consensus. Hover the ⓘ icon for how to interpret the verdicts.")

    _fcf_ttm_for_dcf = float(fin.free_cash_flow.iloc[-1]) if not fin.free_cash_flow.empty else None
    _growth_for_intrinsic = big5_eps_g if big5_eps_g is not None else fin.analyst_5yr_growth
    
    val_res = calculate_intrinsic_value(current_eps=eps_for_valuation,
                                        fcf_ttm=_fcf_ttm_for_dcf, shares_outstanding=fin.shares_outstanding,
                                        book_value_per_share=fin.book_value_per_share, dividend_yield=fin.dividend_yield,
                                        current_price=fin.current_price, growth_rate=_growth_for_intrinsic,
                                        historical_pe=fin.pe_ratio_ttm, discount_rate=dcf_discount,
                                        terminal_growth=dcf_terminal, aaa_bond_yield=aaa_yield,
                                        mos=mos_pct, valuation_method="median")

    if not val_res["details"]: st.info("No intrinsic-value methods computable.")
    else:
        def _verdict_with_pct(m: MethodResult) -> str:
          lbl = _normalize_verdict_label(m.verdict)
          if m.upside_pct is None: return lbl
          pct = m.upside_pct * 100
          if lbl in ("BUY", "BARGAIN BUY"): return f"{lbl} ({pct:+.0f}% below fair)"
          if lbl == "WATCH": return f"{lbl} ({pct:+.0f}% vs fair)"
          if lbl in ("AVOID", "OVERVALUED"): return f"{lbl} ({-pct:.0f}% above fair)"
          return lbl

        methods_rows = [{"Method": name, "Fair Value": _fmt_money(getattr(m, "fair_value", getattr(m, "value_price", None)), fin.exchange, fin.ticker), "MOS Buy": _fmt_money(m.mos_price, fin.exchange, fin.ticker), "Upside vs Current": _fmt_pct(m.upside_pct), "Verdict": _verdict_with_pct(m)} for name, m in val_res["details"].items()]
        methods_df = pd.DataFrame(methods_rows)

        def _style_row(row):
          v = row["Verdict"]
          if v.startswith(("BUY", "BARGAIN BUY")): return ["background-color: #1e4620; color: #b6f0b6;"] * len(row)
          if v.startswith("WATCH"): return ["background-color: #4a3a1e; color: #f0d8a6;"] * len(row)
          if v.startswith(("AVOID", "OVERVALUED")): return ["background-color: #4b1e1e; color: #f0b6b6;"] * len(row)
          return [""] * len(row)

        st.dataframe(methods_df.style.apply(_style_row, axis=1), width="stretch", hide_index=True)
        vals = [m.fair_value for m in val_res["details"].values() if m.fair_value is not None]
        if vals:
          median_val = statistics.median(vals)
          average_val = sum(vals) / len(vals)
          st.markdown(f'<div style="background-color: rgba(255,255,255,0.05); padding: 1rem; border-radius: 8px; margin-bottom: 1rem; display: flex; justify-content: space-around;"><div style="text-align: center;"><div style="color: #9aa0a6; font-size: 0.8rem; text-transform: uppercase;">Median Fair Value</div><div style="font-size: 1.5rem; font-weight: 600; color: #e8eaed;">{_fmt_money(median_val, fin.exchange, fin.ticker)}</div></div><div style="text-align: center;"><div style="color: #9aa0a6; font-size: 0.8rem; text-transform: uppercase;">Average Fair Value</div><div style="font-size: 1.5rem; font-weight: 600; color: #e8eaed;">{_fmt_money(average_val, fin.exchange, fin.ticker)}</div></div></div>', unsafe_allow_html=True)

        buys = sum(1 for m in val_res["details"].values() if m.verdict == "BUY")
        watches = sum(1 for m in val_res["details"].values() if m.verdict == "WATCH")
        avoids = sum(1 for m in val_res["details"].values() if _normalize_verdict_label(m.verdict) == "OVERVALUED")
        total = buys + watches + avoids
        if total:
            if buys >= total / 2: st.success(f"Consensus: **BUY** ({buys}/{total} methods say below MOS)")
            elif avoids >= total / 2: st.error(f"Consensus: **OVERVALUED** ({avoids}/{total} methods say above fair value)")
            else: st.warning(f"Consensus: **WATCH** ({buys} buy / {watches} watch / {avoids} avoid)")

            with st.expander("Per-method assumptions"):
                for name, m in val_res["details"].items():
                    st.markdown(f"**{name}**")
                    st.write(m.assumptions)

    st.markdown("### Health checks")
    fcf_ttm = float(fin.free_cash_flow.iloc[-1]) if not fin.free_cash_flow.empty else None
    ltd_ttm = float(fin.long_term_debt.iloc[-1]) if not fin.long_term_debt.empty else None
    big5_growth_for_payback = big5_eps_g if big5_eps_g is not None else fin.analyst_5yr_growth
    pay = payback_time(fcf_ttm, big5_growth_for_payback, fin.market_cap)
    dtf = debt_to_fcf(ltd_ttm, fcf_ttm)

    h1, h2 = st.columns(2)
    with h1:
        if pay is None: st.metric("Payback Time", "n/a"); st.caption("Needs positive TTM FCF and a valid market cap.")
        else: st.metric("Payback Time", f"{pay:.0f} years", delta=("PASS" if pay <= 8 else "FAIL")); st.caption("Buffett's rule: 8 years or fewer.")
    with h2:
        if dtf is None: st.metric("Debt / FCF", "n/a"); st.caption("Needs positive TTM FCF.")
        else: st.metric("Debt / FCF", f"{dtf:.2f}", delta=("PASS" if dtf < 3 else "FAIL")); st.caption("Buffett's rule: less than 3 years to pay off all long-term debt.")

    st.markdown("### Underlying data (annual)")
    with st.expander("Show raw statement values used"):
        frames = {"Revenue": fin.revenue, "Net Income": fin.net_income, "EPS (Diluted)": fin.eps, "Equity": fin.equity, "Long-Term Debt": fin.long_term_debt, "Operating Cash Flow": fin.operating_cash_flow, "CapEx": fin.capex, "Free Cash Flow": fin.free_cash_flow, "ROIC (per year)": big5.roic_by_year}
        combined = pd.DataFrame({k: v for k, v in frames.items() if not v.empty})
        combined.index.name = "Year"
        st.dataframe(combined.sort_index(ascending=False), width="stretch")
    import json as _json
    _ext_export = {
        k: getattr(v, "__dict__", None)
        for k, v in (
            ("jitta", locals().get("j_quote")),
            ("stockinvestoriq", locals().get("siq_quote")),
            ("gurufocus", locals().get("gf_quote")),
            ("alphaspread", locals().get("as_quote")),
        )
        if v is not None
    }
    _export_payload = _build_metrics_export_payload(
        fin=fin,
        big5=big5,
        val=val,
        dcf_val=locals().get("_dcf_val"),
        val_res=locals().get("val_res") or {},
        ml_score_display=ml_score_display,
        ml_score_sub=ml_score_sub,
        ext_quotes=_ext_export,
    )
    _flat_export = {k: v for k, v in _export_payload.items() if k != "external_quotes"}
    _exp_c1, _exp_c2 = st.columns(2)
    _exp_c1.download_button(
        "⬇️ Export All Metrics (JSON)",
        data=_json.dumps(_export_payload, indent=2, default=str),
        file_name=f"{fin.ticker}_metrics.json",
        mime="application/json",
        use_container_width=True,
    )
    _exp_c2.download_button(
        "⬇️ Export Summary Metrics (CSV)",
        data=pd.DataFrame([_flat_export]).to_csv(index=False),
        file_name=f"{fin.ticker}_metrics.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.divider()
    _split_warning = (
      getattr(fin, "data_source", "").startswith("edgar")
      and not fin.eps.empty
      and len(fin.eps) >= 3
      and bool(((fin.eps.diff() / fin.eps.shift(1).abs()).abs() > 0.5).any())
    )  
    _split_line = "EDGAR reports EPS as-filed (not split-adjusted); large year-over-year EPS jumps may reflect a stock split rather than an earnings change. " if _split_warning else ""
    st.markdown(f'<div style="color: #6c6f75; font-size: 0.72rem; line-height: 1.5; margin-top: 0.5rem;"><em>{fin.data_source_note} {_split_line} Not investment advice. Cross-check with 10-K filings before any capital decision.</em></div>', unsafe_allow_html=True)