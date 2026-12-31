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
from moatcheck.big5 import WINDOWS, PASS_THRESHOLD
from moatcheck.fetcher import FetchError
from moatcheck.intrinsic import MethodResult

from moatcheck.ml_features import compute_ml_features, predict_beat_sp500_prob, ml_score_band
from jitta_client import compute_jitta_valuation, fetch_jitta_live, JittaLiveQuote, compute_jitta_mos_and_verdict
from stockinvestoriq_client import StockInvestorIQQuote, fetch_stockinvestoriq_live, compute_siq_dcf_value_price, _format_reverse_dcf_note, compute_siq_mos_and_verdict, compute_siq_dcf_value_price, _solve_implied_fcf_growth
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

def render_analyzer() -> None:
    st.markdown('<h2 style="margin-bottom: 0.25rem;">🔍 Stock Analyzer <span style="font-size: 0.95rem; font-weight: 500; color: #4CAF50; letter-spacing: 0.03em;">— Separating Wonderful Businesses from the Merely Good</span></h2>', unsafe_allow_html=True)
    st.caption("Enter a US-listed ticker (e.g. AAPL, AMZN, KO, NVDA) or an Indian ticker (e.g. RELIANCE, TCS). Results cover 5 key growth rates, five valuation methods, plus Buffett-style health checks.")
    
    _holdings = get_holding_tickers()
    _NONE = "(none)"
    st.session_state.setdefault("analyzer_ticker_box", "MSFT")

    def _apply_pick() -> None:
        chosen = st.session_state.get("analyzer_pick", _NONE)
        if chosen and chosen != _NONE: st.session_state["analyzer_ticker_box"] = chosen
        st.session_state["analyzer_pick"] = _NONE

    with st.form("analyze"):
        col_a, col_h, col_b, col_c = st.columns([2, 3, 1, 3])
        with col_a: ticker = st.text_input("Ticker symbol", max_chars=10, key="analyzer_ticker_box").strip().upper()
        with col_h: st.selectbox("Or pick from My Investments", key="analyzer_pick", options=[_NONE] + [sym for sym, _ in _holdings], format_func=lambda s_: s_ if s_ == _NONE else f"{s_}  -  {dict(_holdings).get(s_, '')[:28]}", disabled=not _holdings)
        with col_b:
            st.markdown("<div style='height: 28px;color: #FFFFFF'></div>", unsafe_allow_html=True)
            if "analyzing" in st.session_state and st.session_state["analyzing"]:
                submitted = st.form_submit_button("⏳ Analyzing...", width="stretch", disabled=True)
            else:
                submitted = st.form_submit_button("Analyze", width="stretch", on_click=_apply_pick)

    if submitted:
        st.session_state["analyzing"] = True
        if st.session_state.get("last_ticker") != ticker:
            st.cache_data.clear()
            st.session_state["valuation_ticker"] = None
            st.session_state["valuation_growth_result"] = None
        st.session_state["last_ticker"] = ticker
        suggestion = _suggest_ticker(ticker)
        if suggestion and suggestion != ticker:
            st.warning(f"'{ticker}' looks like a typo. Using '{suggestion}' instead.")
            ticker = suggestion
            st.session_state["last_ticker"] = ticker

    if not submitted and "last_ticker" not in st.session_state:
        st.info("Enter a US-listed ticker (e.g. AAPL, MSFT, KO) OR Indian stock ticker (e.g. RELIANCE, TCS, HDFC) and click **Analyze**.")
        return

    if submitted: st.session_state["last_ticker"] = ticker
    symbol = st.session_state.get("last_ticker", ticker)

    if "valuation_ticker" not in st.session_state or st.session_state["valuation_ticker"] != symbol:
        st.session_state["valuation_ticker"] = symbol
        st.session_state.pop("valuation_growth_mode", None)
        st.session_state["valuation_growth_result"] = None
        st.session_state.pop("valuation_calculated_mode", None)

    with st.spinner(f"Looking up {symbol}..."):
        try: _qtype = (get_ticker(symbol).info or {}).get("quoteType", "").upper()
        except: _qtype = ""

    if _qtype in ("ETF", "MUTUALFUND", "INDEX", "CRYPTOCURRENCY", "CURRENCY"):
        st.session_state["analyzing"] = False
        render_etf_dashboard(symbol, get_ticker(symbol))
        return

    with st.spinner(f"Fetching 10-year financials for {symbol}..."):
        try:        
            if st.session_state.get("valuation_ticker") != symbol:
                st.cache_data.clear()
                st.session_state["valuation_ticker"] = symbol

            with st.spinner(f"Fetching 10-year financials for {symbol}..."):
                fin = _cached_fetch(symbol)

            overrides = st.session_state.setdefault("jitta_session_overrides", {})
            siq_overrides = st.session_state.setdefault("siq_session_overrides", {})
            if submitted:
                overrides.pop(fin.ticker, None)
                siq_overrides.pop(fin.ticker, None)

            if submitted or st.session_state.get("jitta_quote_ticker") != fin.ticker:
                with st.spinner(f"Fetching live Jitta quote for {fin.ticker}..."):
                    st.session_state["jitta_live_quote"] = fetch_jitta_live(fin.ticker, fin.exchange or "")
                    st.session_state["jitta_quote_ticker"] = fin.ticker

            j_quote: JittaLiveQuote = overrides.get(fin.ticker, st.session_state["jitta_live_quote"])
            j_val = compute_jitta_valuation(
                jitta_price=j_quote.jitta_price,
                offset_pct=j_quote.offset_pct,
                is_over=j_quote.is_over,
                live_price=fin.current_price,
            )

            if submitted or st.session_state.get("siq_quote_ticker") != fin.ticker:
                with st.spinner(f"Fetching StockInvestorIQ valuation for {fin.ticker}..."):
                    st.session_state["siq_live_quote"] = fetch_stockinvestoriq_live(fin.ticker, use_playwright_fallback=True,)
                    st.session_state["siq_quote_ticker"] = fin.ticker

            siq_quote: StockInvestorIQQuote = siq_overrides.get(fin.ticker, st.session_state["siq_live_quote"])
            siq_dcf_params: dict[str, dict] = st.session_state.setdefault("siq_dcf_params", {})
            _siq_cf0_default = _derive_starting_cf_per_share(fin) or 0.0
            _siq_g_default = float((_cached_model_growth * 100.0) if " _cached_model_growth" in locals() else 10.0) if False else 10.0
            siq_dcf_cfg = siq_dcf_params.setdefault(
                fin.ticker,
                {"cf0": _siq_cf0_default, "g": _siq_g_default, "r": 12.5, "exit_mult": 39.5, "years": 10},
            )
            siq_computed_dcf = compute_siq_dcf_value_price(
                starting_cf_per_share=siq_dcf_cfg["cf0"],
                growth_rate_pct=siq_dcf_cfg["g"],
                discount_rate_pct=siq_dcf_cfg["r"],
                exit_multiple=siq_dcf_cfg["exit_mult"],
                years=int(siq_dcf_cfg["years"]),
            )
            if siq_quote.source == "manual_session" and siq_quote.value_price is not None:
                siq_effective_value_price = siq_quote.value_price
                siq_value_source = "manual_session"
            elif siq_computed_dcf is not None:
                siq_effective_value_price = siq_computed_dcf
                siq_value_source = "dcf_calc"
            else:
                siq_effective_value_price = siq_quote.value_price
                siq_value_source = siq_quote.source
            st.session_state["analyzing"] = False
        except Exception as e:
            st.session_state["analyzing"] = False
            st.error(f"Unexpected error fetching {symbol}: {e}")
            if st.button(f"🧹 Clear cache for {symbol} and try again", key=f"fix_{symbol}"):
                if clear_yfinance_cache(symbol):
                    st.cache_data.clear()
                    st.rerun()
            return 
    st.subheader(f"{fin.company_name} ({fin.ticker})")
    
    if fin.company_summary or fin.company_sector or fin.company_industry or fin.company_country:
        with st.expander("Company Summary:", expanded=True):
            _label_parts = [fin.company_industry or fin.company_sector]
            if fin.company_country:
                _label_parts.append({"United States": "USA", "USA": "USA", "US": "USA"}.get(fin.company_country, fin.company_country))
            _label = " · ".join(p for p in _label_parts if p)
            if _label: st.markdown(f'<div style="color:#9aa0a6; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:0.5rem;">{_label}</div>', unsafe_allow_html=True)
            if fin.company_summary: st.markdown(_first_n_sentences(fin.company_summary, 2))
            else: st.caption("Detailed summary unavailable for this ticker (common for foreign filers and small caps).")
    else:
        with st.expander("Company Summary:", expanded=False):
            st.caption("Company Description not available for this ticker (Yahoo metadata unavailable).")

    if fin.exchange in ("NSE", "BSE"): st.caption(f"🇮🇳 Listed on {fin.exchange} (₹ INR)")
    elif fin.exchange: st.caption(f"US Listed on {fin.exchange}  ($ USD)")
    _eps_ttm = float(fin.eps.iloc[-1]) if not fin.eps.empty else None

    big5 = compute_big5(fin)
   
    # Define this ONCE and reuse it
    _all_big5 = {
        "eps": big5.eps.values, "fcf": big5.fcf.values, "sales": big5.sales.values,
        "equity": big5.equity.values, "roic": big5.roic.values,
    }
    
    _cached_model_growth, _ = get_model_growth(fin, _all_big5)
    big5_eps_g = eps_median_growth(_all_big5["eps"]) #Lets use the MEDIAN growth of 3, 5, and 10-year values for Big 5 EPS

    _fg = getattr(fin, "analyst_forward_growth", None)
    if _fg is not None:
        _analyst_growth_raw_display = _fg
        _analyst_growth_label_src = getattr(fin, "analyst_forward_growth_source", "") or "+1y"
    elif getattr(fin, "analyst_5yr_growth", None) is not None:
        _analyst_growth_raw_display = fin.analyst_5yr_growth
        _analyst_growth_label_src = "trailing"
    else:
        _analyst_growth_raw_display = None
        _analyst_growth_label_src = ""

    fin._analyst_growth_for_model = _cached_model_growth
    fin._analyst_growth_raw_display = _analyst_growth_raw_display
    fin._analyst_growth_label_src = _analyst_growth_label_src    

    _eps_ttm_raw = float(fin.eps.iloc[-1]) if not fin.eps.empty else None
    _headline_eps = getattr(fin, "headline_eps_ttm", None)
    _latest_eps = (
        float(_headline_eps)
        if _headline_eps is not None and _headline_eps > 0
        else _eps_ttm_raw
    )

    _normalized_eps = None
    _normalized_years: list[int] = []
    if _latest_eps is not None and _latest_eps <= 0 and not fin.eps.empty:
        positive_history = fin.eps[fin.eps > 0]
        if not positive_history.empty:
            _normalized_eps = float(positive_history.mean())
            _normalized_years = [int(y) for y in positive_history.index]

    current_eps = _normalized_eps if _normalized_eps is not None else _latest_eps
    eps_for_valuation = _normalized_eps if _normalized_eps is not None else _latest_eps

    if _normalized_eps is not None:
        yrs_txt = ", ".join(str(y) for y in _normalized_years)
        st.warning(f":warning: Latest reported EPS is negative (${_eps_ttm_raw:.2f}). To calculate intrinsic value, the app has substituted a **historical average EPS of ${_normalized_eps:.2f}**, computed from the last {len(_normalized_years)} profitable years ({yrs_txt}). Treat these valuations as guidance about what this business *could* be worth if it returns to prior profitability, not what it's worth today.")

    def _moat_conservative_growth() -> float | None: return 0.15
    _MODEL_MODE = "Model (lower of Big 5 & analyst)"
    def _model_growth() -> float | None:         
        return get_model_growth(fin, _all_big5)[0]


    def _valuation_growth_rate_label(mode: str) -> str:
        gap2 = "\u00A0" * 2
        gap4 = "\u00A0" * 4
        if mode == _MODEL_MODE: return f"Model: Lower of EPS & Analyst:{gap2}{_fmt_pct(_cached_model_growth) if _cached_model_growth is not None else 'n/a'}{gap4}{gap4}{gap4}{gap4}"
        if mode == "Value conservative": return f"Value Conservative:{gap2}{_fmt_pct(_moat_conservative_growth())}"
        if mode == "Big 5 EPS growth": return f"Big 5 EPS (median 3,5,10 yrs):{gap2}{_fmt_pct(big5_eps_g) if big5_eps_g is not None else 'n/a'}{gap4}"
        if mode == "Analyst 5Y growth": return f"Analyst 5Y Growth:{gap2}{_fmt_pct(fin.analyst_5yr_growth) if fin.analyst_5yr_growth is not None else 'n/a'}"
        if mode == "Custom": return "Custom"
        return mode



    def _valuation_growth_mode_options() -> list[str]:
        options = [_MODEL_MODE] if _model_growth() is not None else []
        options.append("Value conservative")
        if big5_eps_g is not None: options.append("Big 5 EPS growth")
        if fin.analyst_5yr_growth is not None: options.append("Analyst 5Y growth")
        options.append("Custom")
        return options

    if "valuation_growth_result" not in st.session_state: st.session_state["valuation_growth_result"] = None
    if "custom_growth_rate" not in st.session_state: st.session_state["custom_growth_rate"] = 0
    if isinstance(st.session_state["custom_growth_rate"], float): st.session_state["custom_growth_rate"] = int(round(st.session_state["custom_growth_rate"] * 100))

    mode_options = _valuation_growth_mode_options()
    if "valuation_growth_mode" not in st.session_state or st.session_state["valuation_growth_mode"] not in mode_options:
        st.session_state["valuation_growth_mode"] = mode_options[0]
    selected_growth_mode = st.session_state.get("valuation_growth_mode", _MODEL_MODE)
    
    val = st.session_state.get("valuation_growth_result")
    _res = None

    # Resolve the radio button to a growth override (None = use Model growth)
    if selected_growth_mode == _MODEL_MODE:
        _growth_override = None
    else:
        _growth_override = get_ui_growth_rate(
            mode=selected_growth_mode, fin=fin,
            big5_values=_all_big5,
            custom_pct=float(st.session_state.get("custom_growth_rate", 0) or 0),
        )

    if val is None:
        _is_custom = selected_growth_mode == "Custom"
        _res = analyze_ticker_safe(
            symbol,
            fin=fin,
            time_horizon="10y",
            discount_rate=st.session_state.get("valuation_discount_rate", 0.15),
            mos=st.session_state.get("valuation_mos_pct", 50) / 100.0,
            growth_override=_growth_override,
            valuation_method="model",
            include_ml=False,
            is_custom_growth=_is_custom,
        )
        st.session_state["valuation_analysis_res"] = _res
        
        print(
            f"[ANALYZER] {symbol} | mode={selected_growth_mode} | "
            f"growth_override={_growth_override} | "
            f"verdict={_res.verdict} | value={_res.value_price} | "
            f"mos={_res.mos_price} | growth={_res.growth_rate} | "
            f"source={_res.growth_source} | method={_res.method} | "
            f"error={_res.error!r} | "
            f"details_keys={list((_res.details or {}).keys())}"
        )

        if _res.details and "Value Price" in _res.details:
            val = _res.details["Value Price"]
            st.session_state["valuation_calculated_mode"] = selected_growth_mode
        elif _res.value_price is not None:
            # Median fallback path (negative EPS / no Model result) — build the
            # lightweight wrapper the UI expects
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
                growth_rate=_res.growth_rate if _res.growth_rate is not None else 0.0,
                growth_source=_res.growth_source or "Median Fallback",
                current_eps=_res.current_eps or 0.0,
            )
            st.session_state["valuation_calculated_mode"] = "Median (Fallback)"

        if val is not None:
            st.session_state["valuation_growth_result"] = val
            print(f"[ANALYZER] {symbol} | val SET -> value={val.value_price} growth={val.growth_rate}")
        else:
            print(f"[ANALYZER] {symbol} | val STAYED None (no value_price, no details)")
    
    _VERDICT_TOOLTIPS = {
        "BARGAIN BUY": "Current price is at or below 50% of the MOS Buy Price...",
        "BUY": "Current price is below the Margin of Safety (MOS) Buy Price...",
        "WATCH": "Current price is between the MOS Buy Price and the Intrinsic Value...",
        "AVOID": "AVOID here doesn't mean the stock is a bad buy...",
        "OVERVALUED": "Current price is at or above Intrinsic Value (OVERVALUED).",
        "Unknown": "Not enough data to compute a verdict.",
    }
    _ANALYST_STYLE = {"strong_buy": ("STRONG BUY", "bargain"), "buy": ("BUY", "green"), "outperform": ("BUY", "green"), "hold": ("HOLD", "orange"), "underperform": ("SELL", "red"), "sell": ("SELL", "red"), "strong_sell": ("STRONG SELL", "red")}

    def _render_analyst_cell(col, fin) -> None:
        key = fin.analyst_rec_key
        count = fin.analyst_count
        label, color = _ANALYST_STYLE.get(key or "", (None, "gray"))
        if label is None or not count:
            _ag = getattr(fin, "_analyst_growth_for_model", None)
            _src = getattr(fin, "_analyst_growth_label_src", "")
            _growth_html = ""
            if _ag is not None:
                if _src == "trailing": _growth_html = f'<div style="font-size: 0.72rem; color: #9aa0a6;">Trailing EPS growth: {_ag * 100:.1f}%</div>'
                else:
                    _src_label = {"+1y": "FY+1", "0y": "FY0"}.get(_src, _src)
                    _growth_html = f'<div style="font-size: 0.72rem; color: #9aa0a6;">Est. growth ({_src_label}): {_ag * 100:.1f}%</div>'
            col.markdown('<div style="color: rgba(250,250,250,0.6); font-size: 0.875rem;">Analyst Rating</div><div style="font-size: 1.5rem; color: #9AA0A6;">n/a</div><div style="font-size: 0.72rem; color: #9aa0a6;">no analyst coverage</div>' + _growth_html, unsafe_allow_html=True)
            return
        color_hex = _COLOR_HEX[color]
        detail_parts = [f"{count} analyst{'s' if count != 1 else ''}"]
        if fin.analyst_target_mean and fin.current_price and fin.current_price > 0: detail_parts.append(f"target ${fin.analyst_target_mean:.0f} ({(fin.analyst_target_mean - fin.current_price) / fin.current_price * 100:+.0f}%)")
        detail = " · ".join(detail_parts)
        _ag = getattr(fin, "_analyst_growth_for_model", None)
        _raw = getattr(fin, "_analyst_growth_raw_display", None)
        _src = getattr(fin, "_analyst_growth_label_src", "")
        if _ag is not None:
            if _src == "trailing": _label = "Trailing EPS growth"
            else:
                _src_label = {"+1y": "FY+1", "0y": "FY0"}.get(_src, _src)
                _label = f"Est. growth ({_src_label})"
            if _raw is not None and abs(_raw - _ag) > 1e-9: detail += f"<br>{_label}: {_raw * 100:.1f}% → capped {_ag * 100:.1f}%"
            else: detail += f"<br>{_label}: {_ag * 100:.1f}%"
        col.markdown(f'<div style="color: rgba(250,250,250,0.6); font-size: 0.875rem;">Analyst Rating</div><div style="font-size: 2.0rem; font-weight: 400; line-height: 1.2; color: {color_hex};">{label}</div><div style="font-size: 0.72rem; color: #9aa0a6; line-height: 1.3; margin-top: 0.2rem;">{detail}</div>', unsafe_allow_html=True)

    def _render_verdict_cell(col, verdict: str, detail: str, color: str) -> None:
        verdict = _normalize_verdict_label(verdict)
        tip_raw = _VERDICT_TOOLTIPS.get(verdict, _VERDICT_TOOLTIPS["Unknown"])
        tip = tip_raw.replace('"', "&quot;")
        _resolved_color = (
            _COLOR_HEX.get(color)
            if isinstance(color, str) and color in _COLOR_HEX
            else (color if isinstance(color, str) and color.startswith("#") else "#9aa0a6"))        
        col.markdown(f'<div style="color: rgba(250,250,250,0.6); font-size: 0.875rem;">Verdict <span title="{tip}" style="cursor: help; color: #4CAF50; margin-left: 4px; font-size: 0.9rem;">&#9432;</span></div><div style="font-size: 2.0rem; font-weight: 400; line-height: 1.2; color: {_resolved_color};">{verdict}</div><div style="font-size: 0.72rem; color: #9aa0a6; line-height: 1.3; margin-top: 0.2rem;">{detail}</div>', unsafe_allow_html=True)

    _analysis_res = locals().get("_res")
    if _analysis_res is not None:
        st.session_state["valuation_analysis_res"] = _analysis_res
    else:
        _analysis_res = st.session_state.get("valuation_analysis_res")

    if val is None:
        _g_src = getattr(_analysis_res, "growth_source", "") if _analysis_res is not None else ""
        _err = getattr(_analysis_res, "error", None) if _analysis_res is not None else None
        if _g_src.startswith("Runway Check"):
            st.info("ℹ️ **Negative EPS detected.** The EPS growth model doesn't apply. Scroll down to the **DCF Method Valuation** and **Other Intrinsic Value Methods** sections below to see the cash-flow based valuations.")
        elif _err:
            st.warning(f"⚠️ Cannot compute a Value Price: {_err}")
        else:
            _has_positive_eps = (not fin.eps.empty) and bool((fin.eps > 0).any())
            if not _has_positive_eps:
                st.warning("⚠️ No Value Price: no positive annual EPS in fetched history (common on foreign/ADR tickers or incomplete statements).")
            else:
                st.warning("⚠️ Cannot compute a Value Price with the selected growth source.")

    v_verdict, v_detail, v_color = _verdict_price(fin.current_price, val.mos_price if val else None, val.value_price if val else None)

    _intrinsic_sub = ""
    _intrinsic_color = "#9aa0a6"
    if val and fin.current_price and val.value_price and val.value_price > 0:
        if fin.current_price >= val.value_price:
            _pct_above = ((fin.current_price - val.value_price) / val.value_price) * 100.0
            _multiple = fin.current_price / val.value_price
            if _pct_above >= 200.0:
                _intrinsic_sub = f"{_multiple:.1f}x Value Price ({_pct_above:,.0f}% above)"
            else:
                _intrinsic_sub = f"{_pct_above:.1f}% above Value Price"
            _intrinsic_color = "#FFA726"
        else:
            _pct_below = ((val.value_price - fin.current_price) / val.value_price) * 100.0
            _intrinsic_sub = f"{_pct_below:.1f}% below Value Price"
            _intrinsic_color = "#00E676"

    top1, top2, top3, top4, top5, top6, top7, top8 = st.columns([1, 1.4, 1, 1, 1, 1, 1, 1.2])
    top1.markdown(_metric_html("Current Price", _fmt_money(fin.current_price, fin.exchange, fin.ticker), sub=_intrinsic_sub, sub_color=_intrinsic_color), unsafe_allow_html=True)
    top2.metric("Market Cap", _fmt_money(fin.market_cap, fin.exchange, fin.ticker))
    
    _eps_sub = ""
    if (_eps_ttm is not None and _eps_ttm != 0
        and getattr(fin, "headline_eps_ttm", None) is not None
        and abs(fin.headline_eps_ttm - _eps_ttm) / abs(_eps_ttm) > 0.02):
        _eps_sub = f"Non-GAAP: {_fmt_money(fin.headline_eps_ttm, fin.exchange or 'USD')}"

    top3.markdown(_metric_html("EPS (Diluted)", _fmt_money(_eps_ttm, fin.exchange or "USD"), sub=_eps_sub, sub_color="#9aa0a6", help_text="Diluted EPS is pulled directly from the SEC 10-K/10-Q income statement (GAAP). Non-GAAP is Yahoo's headline adjusted EPS."), unsafe_allow_html=True)
    top4.metric("TTM P/E", f"{fin.pe_ratio_ttm:.1f}" if fin.pe_ratio_ttm else "n/a")

    _ltd_ttm = float(fin.long_term_debt.iloc[-1]) if not fin.long_term_debt.empty else None
    _fcf_ttm = float(fin.free_cash_flow.iloc[-1]) if not fin.free_cash_flow.empty else None

    if _ltd_ttm is None: _debt_value, _debt_color, _debt_sub = "n/a", "#9AA0A6", ""
    elif _ltd_ttm <= 0: _debt_value, _debt_color, _debt_sub = "$0", "#9AA0A6", "debt-free"
    elif _fcf_ttm is None: _debt_value, _debt_color, _debt_sub = _fmt_money(_ltd_ttm, fin.exchange, fin.ticker), "#9AA0A6", "no FCF data"
    elif _fcf_ttm <= 0: _debt_value, _debt_color, _debt_sub = _fmt_money(_ltd_ttm, fin.exchange, fin.ticker), "#EF5350", "⚠ SEVERE · negative FCF"
    else:
        _years_to_pay = _ltd_ttm / _fcf_ttm
        _debt_value = _fmt_money(_ltd_ttm, fin.exchange, fin.ticker)
        if _years_to_pay > 5: _debt_color, _debt_sub = "#EF5350", f"{_years_to_pay:.1f}× FCF · Heavy"
        elif _years_to_pay > 3: _debt_color, _debt_sub = "#FFC107", f"{_years_to_pay:.1f}× FCF · Elevated"
        else: _debt_color, _debt_sub = "#00E676", f"{_years_to_pay:.1f}× FCF · Healthy"

    top5.markdown(_metric_html("LT Debt", _debt_value, sub=_debt_sub, sub_color=_debt_color, help_text="Long-term debt ÷ TTM free cash flow, shown as 'years to pay off'. Green ≤ 3×, yellow 3–5×, red > 5×."), unsafe_allow_html=True)
    top6.metric("BVPS", _fmt_money(fin.book_value_per_share, fin.exchange, fin.ticker))
    
    _hist_high, _hist_low = None, None
    if fin.years_available > 0:
        try:
            _hist = get_ticker(symbol).history(period=f"{fin.years_available}y")
            if not _hist.empty:
                _hist_high = float(_hist["High"].max())
                _hist_low = float(_hist["Low"].min())
        except: pass

    _yr_sub = f"High: {_fmt_money(_hist_high, fin.exchange, fin.ticker)} | Low: {_fmt_money(_hist_low, fin.exchange, fin.ticker)}" if _hist_high and _hist_low else ""
    top7.markdown(_metric_html("Years of data", str(fin.years_available), sub=_yr_sub, sub_color="#9aa0a6", help_text=f"Stock price range over the {fin.years_available} years of available SEC data."), unsafe_allow_html=True)

    if fin.week52_high and fin.week52_low and fin.week52_high > fin.week52_low:
        _w52_pct = (fin.current_price - fin.week52_low) / (fin.week52_high - fin.week52_low) * 100 if fin.current_price else None
        _w52_sub = f"Current ${fin.current_price:,.2f} ({_w52_pct:.0f}%)" if fin.current_price and _w52_pct is not None else ""
        top8.markdown(_metric_html("52-Week Range", f"${fin.week52_low:,.0f} – ${fin.week52_high:,.0f}", sub=_w52_sub, sub_color="#9aa0a6", help_text=f"52-week low ${fin.week52_low:,.2f}, high ${fin.week52_high:,.2f}."), unsafe_allow_html=True)
    elif fin.week52_high and fin.week52_low: top8.markdown(_metric_html("52-Week Range", f"${fin.week52_low:,.0f} – ${fin.week52_high:,.0f}"), unsafe_allow_html=True)
    else: top8.metric("52-Week Range", "n/a")

    # --- ML Score (14-feature model) ---
    ml_score_display = "n/a"
    ml_score_sub = "Not enough data to score."
    _band_color = "#9aa0a6"
    ml_score_help = ("Machine Learning Score: estimated probability between 0–100 that this stock beats the S&P 500 over the next 3 years.")
    try:
        from moatcheck.ml_features import compute_ml_features, predict_beat_sp500_prob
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
            _band_color = {
                "Strong": "#00E676", "Favorable": "#A5D6A7",
                "Neutral": "#9aa0a6", "Below average": "#FFC107", "Weak": "#EF5350",
            }.get(_band_label, "#9aa0a6")
            # Compose the sub line: label + short meaning
            ml_score_sub = f"{_band_label} — {_band_meaning}"
            ml_score_help = (
                "Estimated probability (0–100) that this stock beats the S&P 500 over the "
                "next 3 years. Walk-forward validated AUC 0.58 across 8 annual folds "
                "(2015–2022). Ranking signal, not a buy/sell call — combine with the Verdict. "
                "Blank = not enough 5-year metrics or P/E outside 0–100."
            )
    except Exception as e:
        ml_score_help = f"ML Score unavailable: {type(e).__name__}"

    st.markdown(_metric_html("ML Score (P beat S&P 3y)",
                ml_score_display,
                sub=ml_score_sub,
                sub_color=_band_color,
                help_text=ml_score_help,),
            unsafe_allow_html=True,
            )
    # --- ML Score (14-feature model) End ---
    _show_split_warning = False
    if fin.data_source.startswith("edgar") and not fin.eps.empty and len(fin.eps) >= 3:
        ratios = fin.eps.diff() / fin.eps.shift(1).abs()
        _show_split_warning = bool((ratios.abs() > 0.5).any())

    st.markdown('### Big 5 Growth Rates — <span style="color: #00E676;">Is this a Wonderful Company?</span>', unsafe_allow_html=True)
    st.caption(f'As per Buffett, a wonderful business has a durable competitive advantage — a "moat". Ideally, all five metrics below should show historical growth rates of 10% or more per year over the 10, 5, 3, and 1-year windows. All these numbers are Compounded Annual Growth Rates (CAGRs).')
    st.caption("Note: ROIC is shown as a period-average return, not a CAGR.")
    _render_big5_table(big5)

    st.markdown("##### Quality Metrics")
    
    def _build_quality_card(label, metric, threshold, is_pct=True):
        if metric is None or metric.values.get(10) is None: return f'<div style="flex: 1; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-radius: 8px; padding: 0.6rem 1rem;"><div style="font-size: 0.75rem; color: #9aa0a6; text-transform: uppercase; letter-spacing: 0.05em;">{label}</div><div style="font-size: 1.1rem; font-weight: 600; color: #9aa0a6; margin: 0.2rem 0;">n/a</div></div>'
        val = metric.values.get(10)
        passed = val >= threshold
        val_str = f"{val * 100:.1f}%" if is_pct else f"{val:.2f}x"
        tgt_str = f"Target: >{threshold * 100:.0f}%" if is_pct else f"Target: >{threshold:.2f}x"
        color = "#00E676" if passed else "#EF5350"
        status = "PASS" if passed else "FAIL"
        return f'<div style="flex: 1; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.1); border-left: 3px solid {color}; border-radius: 8px; padding: 0.6rem 1rem;"><div style="font-size: 0.75rem; color: #9aa0a6; text-transform: uppercase; letter-spacing: 0.05em;">{label}</div><div style="display: flex; align-items: baseline; justify-content: space-between; margin: 0.2rem 0;"><div style="font-size: 1.2rem; font-weight: 600; color: {color};">{val_str}</div><div style="font-size: 0.75rem; font-weight: 600; color: {color};">{status}</div></div><div style="font-size: 0.65rem; color: #9aa0a6;">{tgt_str}</div></div>'

    card_cc = _build_quality_card("Cash Conversion", big5.cash_conversion, 0.80, is_pct=True)
    card_fcf = _build_quality_card("Discount to Fair Value (FCF)", big5.discount_fcf, 0.30, is_pct=True)
    card_np = _build_quality_card("Discount to Fair Value (NP)", big5.discount_np, 0.30, is_pct=True)
    st.markdown(f'<div style="display: flex; gap: 1rem; margin-bottom: 1.5rem;">{card_cc}{card_fcf}{card_np}</div>', unsafe_allow_html=True)

    _ws = big5.wonderfulness(time_horizon="10y")
    _ws_color_hex = _COLOR_HEX[_ws.color]
    _bar_pct = int(round(_ws.overall * 10))
    _strength_html = " · ".join(f"<span style='color:#b6f0b6'>{s}</span>" for s in _ws.strengths) if _ws.strengths else "<span style='color:#9aa0a6'>—</span>"
    _weakness_html = " · ".join(f"<span style='color:#f0b6b6'>{s}</span>" for s in _ws.weaknesses) if _ws.weaknesses else "<span style='color:#9aa0a6'>—</span>"

    st.markdown(f"""
        <div style="border-radius: 10px; padding: 1.25rem 1.5rem; margin: 0.75rem 0 1rem; background: linear-gradient(135deg, rgba(255,255,255,0.03), rgba(255,255,255,0.06)); border: 1px solid rgba(255,255,255,0.08);">
            <div style="font-size: 0.85rem; color: #9aa0a6; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.4rem;">How wonderful is the company:</div>
            <div style="display: flex; align-items: baseline; gap: 1rem; flex-wrap: wrap;">
                <div style="font-size: 3.5rem; font-weight: 700; line-height: 1; color: {_ws_color_hex};">{_ws.overall:.1f}<span style="font-size: 1.5rem; color: #9aa0a6; font-weight: 400;">/10</span></div>
                <div style="flex: 1;"><div style="font-size: 1.5rem; font-weight: 600; color: {_ws_color_hex};">{_ws.label}</div><div style="font-size: 0.85rem; color: #9aa0a6; margin-top: 0.15rem;">{_ws.checks_passed}/{_ws.checks_total} checks pass the 10% bar</div></div>
            </div>
            <div style="height: 8px; background: rgba(255,255,255,0.06); border-radius: 4px; margin: 0.75rem 0 0.9rem; overflow: hidden;"><div style="height: 100%; width: {_bar_pct}%; background: {_ws_color_hex}; border-radius: 4px;"></div></div>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; font-size: 0.85rem;">
                <div><div style="color:#9aa0a6; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em;">Pass Rate</div><div style="font-size: 1.25rem; color: {_ws_color_hex};">{_ws.pass_rate:.1f}/10</div><div style="color:#9aa0a6; font-size: 0.7rem;">How many checks beat 10%</div></div>
                <div><div style="color:#9aa0a6; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em;">Magnitude</div><div style="font-size: 1.25rem; color: {_ws_color_hex};">{_ws.magnitude:.1f}/10</div><div style="color:#9aa0a6; font-size: 0.7rem;">How far above 10% they sit</div></div>
                <div><div style="color:#9aa0a6; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em;">Consistency</div><div style="font-size: 1.25rem; color: {_ws_color_hex};">{_ws.consistency:.1f}/10</div><div style="color:#9aa0a6; font-size: 0.7rem;">How stable growth is across four time windows</div><div style="color:#FFFFFF; font-size: 0.7rem;">{_ws.consistency_reason}</div></div>
            </div>
            <div style="margin-top: 0.9rem; font-size: 0.8rem; color: #c5c8cd;"><div><strong style="color:#4CAF50;">Strengths:</strong> {_strength_html}</div><div style="margin-top: 0.2rem;"><strong style="color:#EF5350;">Weaknesses:</strong> {_weakness_html}</div></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Valuation")
    st.session_state.setdefault("valuation_discount_rate", 0.15)
    st.session_state.setdefault("valuation_mos_pct", 50)

    col_model, col_jitta, col_siq = st.columns([1.55, 1.0, 1.05], gap="medium")

    curr_price = getattr(fin, "current_price", None)

    # ============================================================
    # COLUMN 1: Your Model (Rule #1 / Intrinsic Value + Controls)
    # ============================================================
    with col_model:
        with st.container(border=True):
            st.markdown("#### Your Model (Rule #1)")

            _growth_sub = ""
            if val:
                _calc_mode = st.session_state.get("valuation_calculated_mode") or ""
                _is_custom = (selected_growth_mode == "Custom") or (_calc_mode == "Custom")
                _src_label = {
                    _MODEL_MODE: "model",
                    "Value conservative": "conservative",
                    "Custom": "custom",
                    "Big 5 EPS growth": "Big 5 EPS",
                    "Analyst 5Y growth": "analyst",
                }.get("Custom" if _is_custom else _calc_mode, val.growth_source)

                _raw_g = val.growth_rate
                _src_text = val.growth_source or _calc_mode
                if _is_custom:
                    _effective_g = _raw_g
                    _cap_note = ""
                elif _raw_g > 0.40 + 1e-6 and ("capped" in _src_text.lower() or "runway check" in _src_text.lower()):
                    _effective_g = 0.40
                    _cap_note = f" (capped from {_raw_g * 100:.1f}%)"
                else:
                    _effective_g = _raw_g
                    _cap_note = ""
                _growth_sub = f"Growth used: {_effective_g * 100:.1f}%{_cap_note} ({_src_label})"

            m1, m2 = st.columns(2)
            with m1:
                st.markdown(
                    _metric_html(
                        "Value Price",
                        _fmt_money(val.value_price, fin.exchange, fin.ticker) if val else "n/a",
                    ),
                    unsafe_allow_html=True,
                )
                _render_value_diff_pill(
                    curr_price,
                    val.value_price if val else None,
                    "Model Value",
                )
            m2.metric(
                "MOS Buy Price",
                _fmt_money(val.mos_price, fin.exchange, fin.ticker) if val else "n/a",
            )

            m3, m4, m5 = st.columns(3)
            m3.metric("Current Price", _fmt_money(fin.current_price, fin.exchange, fin.ticker))
            _render_verdict_cell(m4, v_verdict, v_detail, v_color)
            _render_analyst_cell(m5, fin)

            _g_src = getattr(val, "growth_source", "") if val else ""
            if _g_src == "Runway Check (Negative EPS -> Median)":
                st.info("Negative EPS detected — using median of Cash Flow (DCF) and Buffett DCF.")
            elif _g_src.startswith("Runway Check"):
                st.info("Non-positive growth rate — using median of Cash Flow (DCF) and Buffett DCF.")

            st.divider()
            if _growth_sub:
                st.markdown(
                    f"<div style='font-size: 0.80rem; color: #ACE1AF; margin-bottom: 0.15rem;'>{_growth_sub}</div>",
                    unsafe_allow_html=True,
                )
            st.markdown(
                "<div style='font-size: 0.85rem; color: #9aa0a6; margin-bottom: 0.25rem;'>Growth source & custom options</div>",
                unsafe_allow_html=True,
            )
            selected_growth_mode = st.radio(
                "Growth source",
                options=mode_options,
                horizontal=False,
                format_func=_valuation_growth_rate_label,
                key="valuation_growth_mode",
                label_visibility="collapsed",
            )

            c_inp, c_pct, c_btn = st.columns([1.2, 0.25, 1.3], vertical_alignment="center")
            with c_inp:
                st.number_input(
                    "Custom %",
                    value=10,
                    key="custom_growth_rate",
                    min_value=1,
                    max_value=500,
                    step=1,
                    format="%d",
                    disabled=(selected_growth_mode != "Custom"),
                    label_visibility="collapsed",
                )
            with c_pct:
                pct_color = "#A3B899" if selected_growth_mode == "Custom" else "#9aa0a6"
                st.markdown(f"<div style='font-size: 0.875rem; color: {pct_color};'>%</div>", unsafe_allow_html=True)
            with c_btn:
                revalue_button = st.button(
                    "RE-VALUATE",
                    key="revaluate_btn",
                    help="Recalculate with selected growth rate, discount rate, and margin of safety",
                    use_container_width=True,
                )

            discount_options = [0.15, 0.10]
            _prev_disc = st.session_state.get("valuation_discount_rate", 0.15)
            if _prev_disc not in discount_options:
                _prev_disc = 0.15
            _prev_mos_pct = int(st.session_state.get("valuation_mos_pct", 50))

            c_disc, c_mos = st.columns([1.1, 1.4], vertical_alignment="center")
            with c_disc:
                selected_discount = st.selectbox(
                    "Discount rate",
                    options=discount_options,
                    index=discount_options.index(_prev_disc),
                    format_func=lambda r: {0.15: "15% (Rule #1)", 0.10: "10% (Buffett)"}.get(r, f"{r * 100:.0f}%"),
                    key="valuation_discount_select",
                )
            with c_mos:
                selected_mos_pct = st.slider(
                    "Margin of Safety (%)",
                    min_value=10,
                    max_value=75,
                    value=_prev_mos_pct,
                    step=5,
                    key="valuation_mos_slider",
                )

    # ============================================================
    # COLUMN 2: Jitta
    # ============================================================
    with col_jitta:
        with st.container(border=True):
            st.markdown("#### Jitta")

            j_mos_price, j_verdict, j_v_detail, j_v_color = compute_jitta_mos_and_verdict(
                current_price=curr_price,
                jitta_line_price=j_val.get("line_price"),
                jitta_score=j_quote.score,
                mos_pct=0.50,
            )

            jm1, jm2 = st.columns(2)
            with jm1:
                st.markdown(
                    _metric_html("Jitta Value Price", _fmt_money(j_val["line_price"], fin.exchange, fin.ticker)
                        if j_val["line_price"] is not None
                        else "n/a",
                        help_text="Back-calculated from Jitta's reference price and % Over/Under Jitta Line.",
                    ),
                    unsafe_allow_html=True,
                )
                _render_value_diff_pill(curr_price, j_val.get("line_price"), "Jitta Value")
            jm2.metric(
                "MOS Buy Price",
                _fmt_money(j_mos_price, fin.exchange, fin.ticker) if j_mos_price is not None else "n/a",
            )

            jm3, jm4 = st.columns(2)
            _render_verdict_cell(jm3, j_verdict, j_v_detail, j_v_color)
            jm4.metric("Jitta Score", f"{j_quote.score:.2f}" if j_quote.score is not None else "n/a")

            if j_val["live_vs_line_pct"] is not None:
                pct = float(j_val["live_vs_line_pct"])
                status = "Over Jitta Line" if pct >= 0 else "Under Jitta Line"
                st.metric("Live vs. Jitta Line", f"{abs(pct):.2f}%", delta=f"{pct:+.2f}% ({status})", delta_color="inverse")
            else:
                st.metric("Live vs. Jitta Line", "n/a")

            st.divider()
            st.markdown(f"[Open on Jitta]({j_quote.url})")
            with st.popover("Set Jitta values (session)", use_container_width=True):
                m_score = st.number_input("Score", value=float(j_quote.score or 0.0), step=0.01, key=f"j_score_{fin.ticker}")
                m_price = st.number_input("Jitta ref price", value=float(j_quote.jitta_price or fin.current_price or 0.0), step=0.01, key=f"j_px_{fin.ticker}")
                m_pct = st.number_input("% Over/Under Line", value=float(abs(j_quote.offset_pct or 0.0)), step=0.01, key=f"j_pct_{fin.ticker}")
                m_dir = st.selectbox("Position", options=["Over Jitta Line", "Under Jitta Line"], index=0 if j_quote.is_over else 1, key=f"j_dir_{fin.ticker}")
                if st.button("Apply for session", key=f"j_save_{fin.ticker}"):
                    overrides[fin.ticker] = JittaLiveQuote(
                        score=m_score or None,
                        jitta_price=m_price or None,
                        offset_pct=m_pct or None,
                        is_over=(m_dir == "Over Jitta Line"),
                        url=j_quote.url,
                        source="manual_session",
                    )
                    st.rerun()

            if j_quote.source == "unavailable" and j_quote.error:
                st.caption(f"Live fetch unavailable ({j_quote.error})")

    # ============================================================
    # COLUMN 3: StockInvestorIQ
    # ============================================================
    # --- INSERT RIGHT HERE (immediately before `with col_siq:`) ---
    siq_manual_dcf_tickers: set[str] = st.session_state.setdefault("siq_manual_dcf_tickers", set())
    last_good_siq = st.session_state.setdefault("siq_last_good_quotes", {})

    if getattr(siq_quote, "source", None) != "unavailable" and getattr(siq_quote, "dcf_assumptions", None):
        last_good_siq[fin.ticker] = siq_quote
    elif getattr(siq_quote, "source", None) == "unavailable" and fin.ticker in last_good_siq:
        siq_quote = last_good_siq[fin.ticker]

    print(
        "[SIQ-RAW]",
        fin.ticker,
        getattr(siq_quote, "source", None),
        getattr(siq_quote, "dcf_assumptions", None),
        getattr(siq_quote, "error", None),
    )
    siq_dcf_cfg = _resolve_siq_dcf_config(
        ticker=fin.ticker,
        siq_quote=siq_quote,
        siq_dcf_params=siq_dcf_params,
        siq_manual_dcf_tickers=siq_manual_dcf_tickers,
    )

    curr_price = getattr(fin, "current_price", None)
    scraped_assumptions = getattr(siq_quote, "dcf_assumptions", None) or {}

    if fin.ticker not in siq_manual_dcf_tickers:
        if scraped_assumptions:
            siq_dcf_params[fin.ticker] = dict(siq_dcf_cfg)
        else:
            # No scraped DCF fields for this ticker; keep any existing session entry,
            # or clear stale auto-seeded entries if needed.
            siq_dcf_params.setdefault(fin.ticker, dict(siq_dcf_cfg))

    if st.session_state.get("debug_siq") or fin.ticker == "TGLS":
        print(
            f"[SIQ:{fin.ticker}] manual={fin.ticker in siq_manual_dcf_tickers} "
            f"scraped={scraped_assumptions} resolved={siq_dcf_cfg}"
        )

    siq_implied_g = _solve_implied_fcf_growth(
        current_price=curr_price,
        cf0=siq_dcf_cfg["cf0"] if siq_dcf_cfg["cf0"] > 0 else None,
        r_pct=float(siq_dcf_cfg["r"]),
        years=int(siq_dcf_cfg["years"]),
        exit_mult=float(siq_dcf_cfg["exit_mult"]),
    )
    if siq_implied_g is None and scraped_assumptions.get("g") is not None:
        siq_implied_g = float(scraped_assumptions["g"])

    siq_override = siq_overrides.get(fin.ticker)
    scraped_base = getattr(siq_quote, "base_price", None)
    scraped_val = scraped_base if scraped_base is not None else getattr(siq_quote, "value_price", None)

    if siq_override and siq_override.value_price is not None:
        siq_effective_value_price = siq_override.value_price
        siq_value_source = "manual_session"
    elif scraped_val is not None:
        siq_effective_value_price = float(scraped_val)
        siq_value_source = "siq_standard_dcf" if scraped_base is not None else "live_quote"
    elif fin.ticker in siq_manual_dcf_tickers and float(siq_dcf_cfg.get("cf0") or 0.0) > 0:
        siq_effective_value_price = compute_siq_dcf_value_price(
            starting_cf_per_share=float(siq_dcf_cfg["cf0"]),
            growth_rate_pct=float(siq_dcf_cfg["g"]),
            discount_rate_pct=float(siq_dcf_cfg["r"]),
            exit_multiple=float(siq_dcf_cfg["exit_mult"]),
            years=int(siq_dcf_cfg["years"]),
        )
        siq_value_source = "dcf_calc"
    else:
        siq_effective_value_price = None
        siq_value_source = "reverse_dcf_only"

    if st.session_state.get("debug_siq"):
        print(
            f"[SIQ:{fin.ticker}] scraped={scraped_assumptions} cfg={siq_dcf_cfg} "
            f"implied_g={siq_implied_g} val={siq_effective_value_price} src={siq_value_source}"
        )    
    
    with col_siq:
        with st.container(border=True):
            st.markdown("#### StockInvestorIQ")

            s_mos_price, s_verdict, s_v_detail, s_v_color = compute_siq_mos_and_verdict(
                current_price=curr_price,
                siq_value_price=siq_effective_value_price,
                value_score=siq_quote.value_score,
                quality_score=siq_quote.quality_score,
                mos_pct=0.50,
            )

            sm1, sm2 = st.columns(2)
            with sm1:
                st.markdown(
                    _metric_html(
                        "SIQ Value Price",
                        _fmt_money(siq_effective_value_price, fin.exchange, fin.ticker)
                        if siq_effective_value_price is not None
                        else "—",
                        help_text=(
                            "Manual session override"
                            if siq_value_source == "manual_session"
                            else f"SIQ DCF est. (g={siq_dcf_cfg['g']:.1f}%, r={siq_dcf_cfg['r']:.1f}%, "
                            f"{int(siq_dcf_cfg['years'])}y, {siq_dcf_cfg['exit_mult']:.1f}x)"
                            if siq_value_source == "dcf_calc"
                            else "No DCF inputs or session override"
                        ),
                    ),
                    unsafe_allow_html=True,
                )
                _render_value_diff_pill(curr_price, siq_effective_value_price, "SIQ Value")
            sm2.metric(
                "MOS Buy Price",
                _fmt_money(s_mos_price, fin.exchange, fin.ticker) if s_mos_price is not None else "—",
            )

            if siq_effective_value_price is None and siq_dcf_cfg.get("cf0", 0.0) <= 0:
                st.caption(
                    f"SIQ DCF: N/A for {fin.ticker} (negative or missing FCF/share "
                    f"[CF₀={siq_dcf_cfg.get('cf0', 0.0):.2f}]) · Live ({siq_quote.source})"
                )

            sm3, sm4 = st.columns(2)
            _render_verdict_cell(sm3, s_verdict, s_v_detail, s_v_color)
            has_siq_scores = (siq_quote.value_score is not None) or (siq_quote.quality_score is not None)
            sm4.metric(
                "SIQ IQ (Val / Qual)",
                f"{f'{siq_quote.value_score:.0f}' if siq_quote.value_score is not None else '—'} / "
                f"{f'{siq_quote.quality_score:.0f}' if siq_quote.quality_score is not None else '—'}"
                if has_siq_scores
                else "—",
            )

            st.divider()
            st.markdown(f"[Open StockInvestorIQ]({siq_quote.url})")
            
            with st.popover("SIQ DCF / override (session)", use_container_width=True):
                cf0_in = st.number_input("Starting FCF / share", min_value=0.0, value=float(siq_dcf_cfg["cf0"]), step=0.1, key=f"siq_cf0_{fin.ticker}")
                g_in = st.number_input("Growth rate g (%)", value=float(siq_dcf_cfg["g"]), step=0.5, key=f"siq_g_{fin.ticker}")
                r_in = st.number_input("Discount rate r (%)", value=float(siq_dcf_cfg["r"]), step=0.5, key=f"siq_r_{fin.ticker}")
                m_in = st.number_input("Exit multiple (x)", min_value=0.1, value=float(siq_dcf_cfg["exit_mult"]), step=0.5, key=f"siq_m_{fin.ticker}")
                y_in = st.selectbox("Projection years", options=[5, 10], index=0 if int(siq_dcf_cfg["years"]) == 5 else 1, key=f"siq_y_{fin.ticker}")

                c_apply, c_reset = st.columns(2)
                if c_apply.button("Apply DCF", key=f"siq_dcf_apply_{fin.ticker}"):
                    siq_dcf_params[fin.ticker] = {
                        "cf0": cf0_in,
                        "g": g_in,
                        "r": r_in,
                        "exit_mult": m_in,
                        "years": int(y_in),
                    }
                    siq_manual_dcf_tickers.add(fin.ticker)
                    siq_overrides.pop(fin.ticker, None)
                    st.rerun()
                if c_reset.button("Reset", key=f"siq_dcf_reset_{fin.ticker}"):
                    siq_dcf_params.pop(fin.ticker, None)
                    siq_manual_dcf_tickers.discard(fin.ticker)
                    siq_overrides.pop(fin.ticker, None)
                    st.rerun()

                st.divider()
                override_default = (
                    float(siq_override.value_price)
                    if siq_override and siq_override.value_price is not None
                    else 0.0)
                m_val = st.number_input(
                    "Hard Value Price override",
                    min_value=0.0,
                    value=override_default,
                    step=0.01,
                    key=f"siq_val_{fin.ticker}",
                )
                if st.button("Apply for session", key=f"siq_save_{fin.ticker}"):
                    siq_overrides[fin.ticker] = StockInvestorIQQuote(
                        value_price=m_val if m_val > 0 else None,
                        mos_price=None,
                        quality_score=siq_quote.quality_score,
                        value_score=siq_quote.value_score,
                        url=siq_quote.url,
                        source="manual_session",
                    )
                    st.rerun()

            # --- REPLACE EXISTING siq_value_source / caption BLOCK WITH THIS ---
            if siq_value_source == "dcf_calc":
                _n = int(siq_dcf_cfg["years"])
                _cf0 = float(siq_dcf_cfg["cf0"])
                _g = float(siq_dcf_cfg["g"])
                _r = float(siq_dcf_cfg["r"])
                _m = float(siq_dcf_cfg["exit_mult"])
                st.caption(
                    f"SIQ DCF est. ({_g:.1f}% g, {_r:.1f}% r, {_n}y, {_m:.1f}x)\n"
                    f"Formula: Σ CF_t/(1+r)^t + (M·CF_{_n})/(1+r)^{_n} "
                    f"[CF₀={_cf0:.2f}] · Live ({siq_quote.source})"
                )
                st.caption(
                    _format_reverse_dcf_note(
                        ticker=fin.ticker,
                        current_price=curr_price,
                        cf0=_cf0 if _cf0 > 0 else None,
                        r_pct=_r,
                        years=_n,
                        exit_mult=_m,
                    )
                )
            elif siq_value_source == "reverse_dcf_only":
                implied_str = f"{siq_implied_g:.1f}%" if siq_implied_g is not None else "n/a"
                st.caption(
                    f"Market-implied FCF growth: {implied_str} "
                    f"(CF₀=${siq_dcf_cfg['cf0']:.2f}, r={siq_dcf_cfg['r']:.1f}%, "
                    f"{int(siq_dcf_cfg['years'])}y, {siq_dcf_cfg['exit_mult']:.1f}x) · Live ({siq_quote.source})"
                )
                st.caption(
                    _format_reverse_dcf_note(
                        ticker=fin.ticker,
                        current_price=curr_price,
                        cf0=siq_dcf_cfg["cf0"] if siq_dcf_cfg["cf0"] > 0 else None,
                        r_pct=float(siq_dcf_cfg["r"]),
                        years=int(siq_dcf_cfg["years"]),
                        exit_mult=float(siq_dcf_cfg["exit_mult"]),
                    )
                )
            elif siq_value_source == "manual_session":
                st.caption(f"Manual session override · Live ({siq_quote.source})")
            elif siq_value_source in ("siq_standard_dcf", "live_quote"):
                scenarios_txt = ""
                if any(x is not None for x in (siq_quote.bear_price, siq_quote.base_price, siq_quote.bull_price)):
                    scenarios_txt = (
                        f" · Bear/Base/Bull: "
                        f"{siq_quote.bear_price or '—'}/"
                        f"{siq_quote.base_price or '—'}/"
                        f"{siq_quote.bull_price or '—'}"
                    )
                label = "SIQ Standard DCF" if siq_value_source == "siq_standard_dcf" else "SIQ live quote"
                st.caption(f"{label}{scenarios_txt} · Live ({siq_quote.source})")
            elif siq_quote.source == "unavailable" and siq_quote.error not in (None, "spa_shell_only", "playwright_not_installed"):
                st.caption(f"Note: {siq_quote.error}")

    if siq_effective_value_price is None:
        print(
            f"[SIQ] {fin.ticker} | NO value price | "
            f"quote_val={siq_quote.value_price} | "
            f"base_price={scraped_base} | "
            f"cf0={siq_dcf_cfg.get('cf0')} | "
            f"source={siq_quote.source} | "
            f"error={siq_quote.error!r} | "
            f"scores=({siq_quote.value_score}, {siq_quote.quality_score})")
        
    # Keep existing re-valuation trigger unchanged
    _current_inputs = (
        selected_growth_mode,
        st.session_state.get("custom_growth_rate"),
        selected_discount,
        selected_mos_pct,
    )
    if st.session_state.get("_last_valuation_inputs") != _current_inputs or revalue_button:
        st.session_state["_last_valuation_inputs"] = _current_inputs
        st.session_state["valuation_discount_rate"] = selected_discount
        st.session_state["valuation_mos_pct"] = selected_mos_pct
        st.session_state["valuation_growth_result"] = None
        st.session_state.pop("valuation_analysis_res", None)
        if revalue_button:
            st.rerun()

    #---- StockInvestorIQ End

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

    st.divider()
    _split_line = "EDGAR reports EPS as-filed (not split-adjusted); large year-over-year EPS jumps may reflect a stock split rather than an earnings change. " if _show_split_warning else ""
    st.markdown(f'<div style="color: #6c6f75; font-size: 0.72rem; line-height: 1.5; margin-top: 0.5rem;"><em>{fin.data_source_note} {_split_line} Not investment advice. Cross-check with 10-K filings before any capital decision.</em></div>', unsafe_allow_html=True)