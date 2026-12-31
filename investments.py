"""My Investments page — read a Fidelity positions CSV and render a portfolio dashboard."""
from __future__ import annotations

from pathlib import Path

import sys
import traceback
import pandas as pd
import streamlit as st
from datetime import datetime
import json
import statistics
from pathlib import Path
from data_provider import get_live_prices

from moatcheck.valuation import get_model_growth, calculate_intrinsic_value, classify_discount_tier
from golden_cross import CrossSignal, scan_crosses

DATA_DIR = Path("data")
# Look for any of these in priority order; first one that exists wins.
CSV_CANDIDATES = [DATA_DIR / "fidelity_positions.csv",]
VANGUARD_CANDIDATES = [DATA_DIR / "vanguard_positions.csv",]

STANDARD_COLS = [
    "Account name",
    "Broker",
    "Symbol",
    "Description",
    "Quantity",
    "Last price",
    "Current value",
    "Cost basis total",
    "Today's gain/loss dollar",
    "Today's gain/loss percent",
    "Total gain/loss dollar",
    "Total gain/loss percent",
    "Investment type",
]


def _find_fidelity_csv() -> Path | None:
    for p in CSV_CANDIDATES:
        if p.exists():
            return p
    if DATA_DIR.exists():
        matches = sorted(DATA_DIR.glob("Fidelity*.csv"), key=lambda p: p.stat().st_mtime)
        if matches:
            return matches[-1]
    return None


def _find_vanguard_csv() -> Path | None:
    for p in VANGUARD_CANDIDATES:
        if p.exists():
            return p
    if DATA_DIR.exists():
        matches = sorted(DATA_DIR.glob("*vanguard*.csv"), key=lambda p: p.stat().st_mtime)
        if matches:
            return matches[-1]
    return None


def _parse_num_series(series: pd.Series) -> pd.Series:
    s = (
        series.astype(str)
        .str.strip()
        .str.replace(r"[$,%+]", "", regex=True)
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
        .replace({"": None, "--": None, "—": None, "n/a": None, "N/A": None, "Cash": None})
    )
    return pd.to_numeric(s, errors="coerce")


def _normalize_fidelity_df(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["Broker"] = "Fidelity"
    if "Account name" not in df.columns:
        df["Account name"] = "Fidelity"
    if "Description" not in df.columns:
        df["Description"] = df.get("Symbol", "")
    for col in STANDARD_COLS:
        if col not in df.columns:
            df[col] = None
    return df


def _parse_vanguard_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        skipinitialspace=True,
        engine="python",
        on_bad_lines="skip",
        index_col=False,
    )
    df.columns = [c.lstrip("\ufeff").strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df[df["Symbol"].astype(str).str.strip() != ""]

    price_col = next((c for c in df.columns if "Current price" in c), None)
    chg_col = next((c for c in df.columns if "Last price change" in c), None)

    qty = _parse_num_series(df.get("Quantity", pd.Series(dtype=str)))
    value = _parse_num_series(df.get("Current balance", pd.Series(dtype=str)))
    last_px = _parse_num_series(df[price_col]) if price_col else pd.Series(index=df.index, dtype=float)
    total_gl = _parse_num_series(df.get("Total unrealized gain/loss ($)", pd.Series(dtype=str)))
    raw_basis = _parse_num_series(df.get("Cost basis total", pd.Series(dtype=str)))

    chg_dollar = pd.Series(index=df.index, dtype=float)
    chg_pct = pd.Series(index=df.index, dtype=float)
    if chg_col:
        raw_chg = df[chg_col].astype(str)
        chg_dollar = _parse_num_series(raw_chg.str.extract(r"([+-]?\$?[0-9,.]+)")[0])
        chg_pct = pd.to_numeric(raw_chg.str.extract(r"\(([+-]?[0-9,.]+)%\)")[0], errors="coerce")

    today_gl = qty * chg_dollar
    # Vanguard sometimes puts $1.00 on money-market sweeps; derive basis from balance - unrealized gain when available.
    basis = raw_basis.copy()
    has_gl = value.notna() & total_gl.notna()
    basis = basis.where(~has_gl, value - total_gl)

    total_gl_pct = pd.Series(index=df.index, dtype=float)
    valid_basis = basis.notna() & (basis > 0) & total_gl.notna()
    total_gl_pct[valid_basis] = (total_gl[valid_basis] / basis[valid_basis]) * 100.0

    out = pd.DataFrame({
        "Account name": "Vanguard",
        "Broker": "Vanguard",
        "Symbol": df["Symbol"].astype(str).str.strip().str.upper(),
        "Description": df.get("Name", df["Symbol"]).astype(str).str.strip(),
        "Quantity": qty,
        "Last price": last_px,
        "Current value": value,
        "Cost basis total": basis,
        "Today's gain/loss dollar": today_gl,
        "Today's gain/loss percent": chg_pct,
        "Total gain/loss dollar": total_gl,
        "Total gain/loss percent": total_gl_pct,
        "Investment type": df.get("Investment type", "").astype(str).str.strip(),
    })
    return out

@st.cache_data(ttl=900, show_spinner=False)
def _cached_scan_crosses(
    symbols: tuple[str, ...],
    lookback_days: int = 10,
    history_period: str = "2y",
) -> dict[str, dict[str, CrossSignal]]:
    return scan_crosses(
        symbols=symbols,
        lookback_days=lookback_days,
        history_period=history_period,
    )

def _scan_52w_highs(df: pd.DataFrame) -> list[dict]:
    """Scan equity positions for those trading near their 52-week high.

    Returns a list of dicts: {Symbol, Current, High52, PctOfHigh, Account}.
    Uses yfinance's info dict for the 52-week high (same source as the tile).
    """
    from data_provider import get_ticker

    view = df[
        df["Symbol"].str.match(r"^[A-Z]{1,5}$", na=False)
        & (df["_value"] > 0)
        & (df["Quantity"] > 0)
    ]
    if view.empty:
        return []

    # Aggregate quantity by symbol across accounts
    agg = view.groupby("Symbol").agg(
        value=("_value", "sum"),
        accounts=("Account name", lambda s: list(s.unique())),
    )

    hits = []
    for sym, row in agg.iterrows():
        try:
            info = get_ticker(sym).info or {}
            high = info.get("fiftyTwoWeekHigh")
            price = info.get("currentPrice") or info.get("regularMarketPrice")
            if high is None or price is None:
                continue
            high = float(high)
            price = float(price)
            if high <= 0:
                continue
            # "At or near the high" = within 2%
            pct_of_high = price / high
            if pct_of_high >= 0.98:
                hits.append({
                    "Symbol": sym,
                    "Current": price,
                    "High52": high,
                    "PctOfHigh": pct_of_high,
                    "Account": row["accounts"][0] if row["accounts"] else "",
                })
        except Exception:
            continue

    # Sort by proximity to high (closest first)
    hits.sort(key=lambda h: h["PctOfHigh"], reverse=True)
    return hits

def _render_52w_alert(df: pd.DataFrame) -> None:
    """Check for positions near their 52-week high and display a prominent alert."""
    with st.spinner("Checking 52-week highs…"):
        hits = _scan_52w_highs(df)

    if not hits:
        return

    # Build the message body
    lines = [f"52-Week High Alert — {len(hits)} position(s)"]
    for h in hits:
        pct = h["PctOfHigh"] * 100
        lines.append(f"  {h['Symbol']}: ${h['Current']:.2f} ({(pct):.1f}% of 52w high ${h['High52']:.2f})")
    message = "\n".join(lines)

    st.error(
        f"🚨 **52-Week High Alert** — {len(hits)} position(s) at or above 98% of their 52-week high"
    )

    # Table of hits
    hits_df = pd.DataFrame([
        {
            "Symbol": h["Symbol"],
            "Current": f"${h['Current']:.2f}",
            "52W High": f"${h['High52']:.2f}",
            "% of High": f"{h['PctOfHigh'] * 100:.1f}%",
            "Account": h["Account"],
        }
        for h in hits
    ])
    st.dataframe(hits_df, width="stretch", hide_index=True)

    # Copy-to-clipboard convenience (Streamlit's code block has a built-in copy button)
    with st.expander("📋 Copy alert text"):
        st.code(message, language=None)
    st.divider()  

def _market_is_open() -> bool:
    """Return True if US equity markets are currently open (ET, Mon–Fri, 9:30–16:00)."""
    from datetime import datetime, time as dtime
    from zoneinfo import ZoneInfo

    try:
        now_et = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        return False

    if now_et.weekday() >= 5:          # Sat / Sun
        return False
    open_t = dtime(9, 30)
    close_t = dtime(16, 0)
    return open_t <= now_et.time() <= close_t

def _portfolio_returns(df: pd.DataFrame, windows: tuple[int, ...] = (10, 5, 3)) -> dict:
    """Cost-basis-weighted CAGR of current holdings over each window.

    For each position with at least N years of price history, compute the N-year
    CAGR of that position, then weight by the cost basis you have in it.
    Positions younger than N years are excluded from that window — not
    zero-filled, not short-windowed. Coverage is reported per window.
    """
    from data_provider import get_ticker
    import pandas as pd

    view = df[
        df["Symbol"].str.match(r"^[A-Z]{1,5}$", na=False)
        & (df["_value"] > 0)
        & (df["Quantity"] > 0)
    ]
    if view.empty:
        return {}

    # Aggregate across accounts: quantity, value, and cost basis
    agg = view.groupby("Symbol").agg(
        qty=("Quantity", "sum"),
        value=("_value", "sum"),
        basis=("_basis", "sum"),
    )

    total_basis = float(agg["basis"].sum())
    n_total = int(len(agg))

    results = {
        w: {
            "cagr": None,
            "coverage_basis": 0.0,
            "total_basis": total_basis,
            "n_included": 0,
            "n_total": n_total,
        }
        for w in windows
    }

    for sym, row in agg.iterrows():
        try:
            hist = get_ticker(sym).history(period="max")
        except Exception:
            continue
        if hist is None or hist.empty or "Close" not in hist.columns:
            continue
        closes = hist["Close"].dropna()
        if closes.empty:
            continue

        closes.index = pd.to_datetime(closes.index).tz_localize(None)
        end_date = closes.index[-1]
        end_price = float(closes.iloc[-1])
        if end_price <= 0:
            continue

        basis = float(row["basis"])

        for w in windows:
            target = end_date - pd.DateOffset(years=w)
            past = closes[closes.index <= target]
            if past.empty:
                continue  # position doesn't have N years of history — exclude
            start_price = float(past.iloc[-1])
            if start_price <= 0:
                continue

            try:
                cagr = (end_price / start_price) ** (1.0 / w) - 1.0
            except Exception:
                continue

            r = results[w]
            if r["cagr"] is None:
                r["cagr"] = 0.0
            r["cagr"] += basis * cagr
            r["coverage_basis"] += basis
            r["n_included"] += 1

    for w in windows:
        r = results[w]
        if r["coverage_basis"] > 0:
            r["cagr"] = r["cagr"] / r["coverage_basis"]
        else:
            r["cagr"] = None

    return results

def _fetch_mover_data(symbol: str, quantity: float, position_value: float) -> dict | None:
    """Fetch OHLCV and compute mover metrics for one symbol.

    Returns None if the symbol can't be fetched or has no usable data.
    """
    from data_provider import get_ticker
    import math

    try:
        hist = get_ticker(symbol).history(period="30d")
    except Exception:
        return None

    if hist is None or len(hist) < 2:
        return None

    # Which bar to use for "today"?
    # - If market is open, today's partial bar is the current session.
    # - Otherwise, the last complete bar (yesterday) is what matters.
    # We use the last row either way — yfinance returns the most recent bar.
    today = hist.iloc[-1]
    yesterday = hist.iloc[-2]

    prev_close = float(yesterday["Close"])
    current = float(today["Close"])
    if prev_close <= 0:
        return None

    pct_change = (current - prev_close) / prev_close * 100.0
    dollar_impact = position_value * pct_change / 100.0

    # RVOL: today's volume so far vs. what we'd expect by now.  During the session, we scale the 20-day average by the fraction of
    # the trading day that has elapsed. Without this, every stock looks like RVOL 0.4–0.6 until 4 PM.
    rvol = 1.0
    try:
        vol_today = float(today["Volume"])
        tail = hist["Volume"].iloc[-21:-1]
        vol_avg = float(tail.mean()) if len(tail) > 0 else 0.0
        elapsed = _elapsed_session_fraction()
        vol_expected = vol_avg * elapsed if vol_avg > 0 else 0.0
        if vol_expected > 0 and vol_today > 0:
            rvol = vol_today / vol_expected
    except Exception:
        pass

    # RVOL multiplier: normalized log, floors at 0.5 for very thin volume
    # ln(rvol + 1) / ln(2) maps rvol=1 to 1.0, rvol=2 to ~1.58, rvol=5 to ~2.58
    rvol_mult = max(0.5, math.log(rvol + 1.0) / math.log(2.0)) if rvol > 0 else 1.0

    # Freshness: where is the current price within today's range?
    # For gainers, near the high = fresh; for losers, near the low = fresh.
    high = float(today["High"])
    low = float(today["Low"])
    rng = high - low
    if rng > 0:
        pos_in_range = (current - low) / rng            # 0 = at low, 1 = at high
    else:
        pos_in_range = 0.5

    if pct_change >= 0:
        freshness = 0.5 + pos_in_range                  # [0.5, 1.5]
    else:
        freshness = 1.5 - pos_in_range                  # [0.5, 1.5]
    freshness = max(0.5, min(1.5, freshness))

    # Composite score
    score = pct_change * rvol_mult * freshness

    return {
        "Symbol": symbol,
        "Quantity": quantity,
        "Value": position_value,
        "Pct": pct_change,
        "Dollar": dollar_impact,
        "RVOL": rvol,
        "Freshness": freshness,
        "Score": score,
        "AtHigh": pct_change >= 0 and pos_in_range >= 0.9,
        "AtLow": pct_change < 0 and pos_in_range <= 0.1,
    }

def _top_movers(
    df: pd.DataFrame,
    n: int = 7,
    rank_by: str = "Dollar Impact",
) -> tuple[list[dict], list[dict], dict]:
    """Rank positions by mover score, aggregated across accounts.

    rank_by:
      "Dollar Impact" — sort by |dollar move| (what moved your P&L)
      "Percent Change" — sort by |percent move| (what moved in the market)
      "Portfolio Impact" — sort by |portfolio move| (what moved your overall portfolio)

    Returns (gainers, losers, summary). Each mover is a dict with
    Symbol, Pct, Dollar, RVOL, Freshness, Score, AtHigh, AtLow, Accounts.
    """
    # Only real equity symbols with non-zero value
    view = df[
        df["Symbol"].str.match(r"^[A-Z]{1,5}$", na=False)
        & (df["_value"] > 0)
        & (df["Quantity"] > 0)
    ]

    if view.empty:
        return [], [], {}

    # Aggregate across accounts: NVDA in Rollover + Roth is one row
    agg: dict[str, dict] = {}
    for _, r in view.iterrows():
        sym = str(r["Symbol"])
        qty = float(r["Quantity"]) if r["Quantity"] == r["Quantity"] else 0.0
        val = float(r["_value"])
        if sym not in agg:
            agg[sym] = {"qty": 0.0, "value": 0.0, "accounts": []}
        agg[sym]["qty"] += qty
        agg[sym]["value"] += val
        agg[sym]["accounts"].append(str(r["Account name"]))

    # Fetch + score
    rows = []
    for sym, info in agg.items():
        m = _fetch_mover_data(sym, info["qty"], info["value"])
        if m is None:
            continue
        m["Accounts"] = info["accounts"]
        rows.append(m)

    if not rows:
        return [], [], {}

    movers = pd.DataFrame(rows)

    # Choose the ranking key    
    sort_col = "Pct" if "percent" in (rank_by or "").lower() else "Dollar"

    gainers = (
        movers[movers[sort_col] > 0]
        .sort_values(sort_col, ascending=False)
        .head(n)
        .to_dict("records")
    )
    losers = (
        movers[movers[sort_col] < 0]
        .sort_values(sort_col, ascending=True)
        .head(n)
        .to_dict("records")
    )

    total_value = float(movers["Value"].sum())
    net_dollar = float(movers["Dollar"].sum())
    denom = total_value - net_dollar
    net_pct = (net_dollar / denom * 100.0) if denom > 0 else 0.0    

    summary = {
        "net_dollar": net_dollar,
        "net_pct": net_pct,
        "n_up": int((movers["Pct"] > 0).sum()),
        "n_down": int((movers["Pct"] < 0).sum()),
        "rank_by": rank_by,
    }
    return gainers, losers, summary

def _elapsed_session_fraction() -> float:
    """Fraction of the 6.5-hour US trading session that has elapsed (0.0–1.0).

    Returns 1.0 outside market hours (so the calc falls back to full-day
    comparison on weekends, after-hours, and pre-market).
    """
    from datetime import datetime, time as dtime
    from zoneinfo import ZoneInfo

    try:
        now_et = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        return 1.0

    if now_et.weekday() >= 5:
        return 1.0

    t = now_et.time()
    if t < dtime(9, 30):
        return 1.0          # pre-market — treat as full day (yesterday's close)
    if t >= dtime(16, 0):
        return 1.0          # after hours — full day

    # Minutes since 9:30 ET
    minutes = (now_et.hour * 60 + now_et.minute) - (9 * 60 + 30)
    minutes = max(0, min(int(6.5 * 60), minutes))
    return max(0.05, minutes / (6.5 * 60))


def _rvol_html(rvol: float) -> str:
    """Format the RVOL cell with a plain-English hover tooltip."""
    if rvol >= 2.0:
        msg = "Heavy volume — well above normal. This move has real participation behind it."
        color = "#FFA726"
        label = f"{rvol:.1f}×"
    elif rvol >= 1.5:
        msg = "Above-average volume. More participation than usual."
        color = "#9aa0a6"
        label = f"{rvol:.1f}×"
    elif rvol >= 0.7:
        msg = "Normal volume for this time of day."
        color = "#9aa0a6"
        label = f"{rvol:.1f}×"
    else:
        msg = "Extremely light volume. Nothing meaningful is happening in this position — treat the move as noise."
        color = "#9aa0a6"
        label = f"{rvol:.1f}× 💤"

    tip = msg.replace('"', "&quot;")
    return (
        f'<span title="{tip}" style="color:{color}; cursor: help; '
        f'font-size:0.85rem;">{label}</span>'
    )

def _render_top_movers(df: pd.DataFrame) -> None:
    st.markdown("#### Top Movers")
    if _market_is_open():
        st.caption("Showing live intraday data.")
    else:
        st.caption("Market closed — showing last session's close.")

    st.caption(
        "**RVOL** = Relative Volume Factor (today's volume ÷ expected volume by this time of day). "
        "RVOL ≥ 2× means the move has real volume behind it."
    )
    st.caption(
        "**HOD** = High of Day · **LOD** = Low of Day. "
        "Stocks trading near their **HOD** show intraday bullish momentum, "
        "while stocks near their **LOD** show intraday weakness."
    )

    c1, c2 = st.columns([1, 6])
    with c1:
        st.markdown(
            '<div style="padding-top:0.5rem; font-weight:600;">Rank by:</div>',
            unsafe_allow_html=True,
        )
    with c2:
        view_mode = st.radio(
            "Rank by:",
            options=["Percentage Change", "Portfolio Impact"],
            index=0,
            horizontal=True,
            key="movers_view_mode",
            label_visibility="collapsed",
        )

    with st.spinner("Computing movers…"):
        gainers, losers, summary = _top_movers(df, n=7, rank_by=view_mode)

    if not gainers and not losers:
        st.info("No mover data available (yfinance may be down or tickers unlisted).")
        return

    left, mid, right = st.columns([2, 1, 2])

    def _card(row: dict) -> str:
        pct = row["Pct"]
        dollar = row["Dollar"]
        color = "#4CAF50" if pct >= 0 else "#EF5350"
        arrow = "▲" if pct >= 0 else "▼"

        rvol_html = _rvol_html(row["RVOL"])

        fresh = ""
        if row.get("AtHigh"):
            fresh = ' <span style="color:#00E676; font-size:0.7rem;">HOD</span>'
        elif row.get("AtLow"):
            fresh = ' <span style="color:#EF5350; font-size:0.7rem;">LOD</span>'

        accounts = row.get("Accounts", [])
        acct_txt = accounts[0][:22] if accounts else ""

        return f"""
        <div style="padding:0.4rem 0; border-bottom:1px solid rgba(255,255,255,0.05);">
            <div style="display:flex; justify-content:space-between; align-items:baseline;">
                <div style="font-weight:600;">{row['Symbol']}{fresh}</div>
                <div style="color:{color}; font-weight:600;">{arrow} {pct:+.2f}%</div>
            </div>
            <div style="display:flex; justify-content:space-between;
                        font-size:0.72rem; color:#9aa0a6; margin-top:0.15rem;">
                <div>{acct_txt}</div>
                <div>${dollar:+,.0f} {rvol_html}</div>
            </div>
        </div>
        """

    with left:
        st.markdown(
            '<div style="font-weight:600; color:#4CAF50; margin-bottom:0.4rem;">🟢 Top Gainers</div>',
            unsafe_allow_html=True,
        )
        if gainers:
            for g in gainers:
                st.markdown(_card(g), unsafe_allow_html=True)
        else:
            st.caption("No gainers today.")

    with mid:
        net = summary.get("net_dollar", 0.0)
        net_pct = summary.get("net_pct", 0.0)
        color = "#4CAF50" if net >= 0 else "#EF5350"
        st.markdown(
            f"""
            <div style="text-align:center; padding:1.25rem 0.5rem;
                        border:1px solid rgba(255,255,255,0.08); border-radius:10px;">
                <div style="font-size:0.7rem; color:#9aa0a6;
                            text-transform:uppercase; letter-spacing:0.05em;">
                    Net Portfolio Move
                </div>
                <div style="font-size:1.9rem; font-weight:700; color:{color}; margin-top:0.5rem;">
                    ${net:+,.0f}
                </div>
                <div style="font-size:1.1rem; color:{color};">
                    {net_pct:+.2f}%
                </div>
                <div style="font-size:0.72rem; color:#9aa0a6; margin-top:0.7rem;">
                    {summary.get('n_up', 0)} up · {summary.get('n_down', 0)} down
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            '<div style="font-weight:600; color:#EF5350; margin-bottom:0.4rem;">🔴 Top Losers</div>',
            unsafe_allow_html=True,
        )
        if losers:
            for l in losers:
                st.markdown(_card(l), unsafe_allow_html=True)
        else:
            st.caption("No losers today.")

_TIER_STYLES = {
    "BARGAIN BUY":   ("#00E676", "rgba(0, 230, 118, 0.28)", "#E8FFF3"),
    "DEEP DISCOUNT": ("#26C6DA", "rgba(0, 188, 212, 0.28)", "#E0FAFF"),
    "BUY ZONE":      ("#66BB6A", "rgba(76, 175, 80, 0.28)", "#EAF9EC"),
    "MILD DISCOUNT": ("#FFCA28", "rgba(255, 193, 7, 0.28)", "#FFF8E1"),
}

def _render_bargain_buys(df: pd.DataFrame, signals: dict) -> None:
    """Scan positions for stocks trading at least 10% below their Intrinsic Value."""
    if not signals:
        return

    priced = df[df["Last price"].notna() & (pd.to_numeric(df["Last price"], errors="coerce") > 0)]
    if priced.empty:
        return

    agg = priced.groupby("Symbol", as_index=False).agg({
        "Last price": "first",
        "Description": "first",
    })

    bargains = []
    for _, r in agg.iterrows():
        sym = str(r["Symbol"]).strip().upper()
        if len(sym) > 5 or not sym.isalpha():
            continue

        sig = signals.get(sym, {}) or {}
        intrinsic = sig.get("intrinsic_value")
        price = float(r["Last price"])

        if (intrinsic is not None and intrinsic == intrinsic
            and intrinsic > 0 and price == price and price > 0):
            pct_discount = (intrinsic - price) / intrinsic
            discount_pct = pct_discount * 100.0
            tier_info = classify_discount_tier(discount_pct)
            if tier_info is None:
                continue
            discount = round(discount_pct)
            accent, bg, text_color = _TIER_STYLES.get(
                tier_info.label,
                ("#FFCA28", "rgba(255, 193, 7, 0.28)", "#FFF8E1"),
            )

            bargains.append({
                    "Symbol": sym,
                    "Name": str(r.get("Description", "") or "")[:24],
                    "Price": price,
                    "Intrinsic": float(intrinsic),
                    "Discount": discount,
                    "Tier": tier_info.label,
                    "Accent": accent,
                    "Bg": bg,
                    "Text": text_color,
                })

    if not bargains:
        return

    bargains.sort(key=lambda x: x["Discount"], reverse=True)

    st.markdown("#### 🟢 Buying Opportunities (Trading ≥10% below Intrinsic Value)")
    st.markdown(
    """
    <div style="font-size: 0.98rem; line-height: 1.45; color: rgba(250, 250, 250, 0.78); margin-bottom: 0.75rem;">
        Holdings trading ≥10% below model intrinsic value. Tiers by discount below intrinsic:
        <strong>MILD DISCOUNT</strong> = 10%–14% below · <strong>BUY ZONE</strong> = 15%–29% below ·
        <strong>DEEP DISCOUNT</strong> = 30%–49% below · <strong>BARGAIN BUY</strong> = ≥50% below (50% Margin of Safety).
        <strong>Price</strong> = current share price · <strong>Intrinsic</strong> = estimated fair value per share.
    </div>
    """,
    unsafe_allow_html=True,
    )

    cols = st.columns(5)
    for i, b in enumerate(bargains):
        with cols[i % 5]:
            st.markdown(
                f"""
                <div style="background-color: {b['Bg']}; border: 1.5px solid {b['Accent']};
                            border-radius: 7px; padding: 0.6rem 0.7rem; margin-bottom: 0.65rem;">
                    <div style="display: flex; justify-content: space-between; align-items: baseline;">
                        <span style="font-size: 1rem; font-weight: 700; color: {b['Text']};">{b['Symbol']}</span>
                        <span style="font-size: 0.9rem; font-weight: 700; color: {b['Accent']};">-{b['Discount']}%</span>
                    </div>
                    <div style="font-size: 0.68rem; font-weight: 700; letter-spacing: 0.04em;
                                color: {b['Accent']}; text-transform: uppercase; margin-top: 0.1rem;">
                        {b['Tier']}
                    </div>
                    <div style="font-size: 0.7rem; color: rgba(255,255,255,0.72); white-space: nowrap;
                                overflow: hidden; text-overflow: ellipsis; margin: 0.2rem 0 0.35rem 0;">
                        {b['Name']}
                    </div>
                    <div style="display: flex; justify-content: space-between; font-size: 0.76rem; color: {b['Text']};">
                        <span>Price: <strong>${b['Price']:.2f}</strong></span>
                        <span>Intrinsic: <strong>${b['Intrinsic']:.2f}</strong></span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.divider()

def _money(v) -> str:
    """Compact dollar formatter: $1.23T, $2.52M, $12.1K, $45.00."""
    if v is None or v != v:
        return "—"
    av = abs(v)
    if av >= 1e12:
        return f"${v / 1e12:.2f}T"
    if av >= 1e9:
        return f"${v / 1e9:.2f}B"
    if av >= 1e6:
        return f"${v / 1e6:.2f}M"
    if av >= 1e3:
        return f"${v / 1e3:.1f}K"
    return f"${v:,.2f}"


def _pct_frac(v) -> str:
    """Growth rates stored as fractions: 0.224 → +22.4%."""
    return f"{v * 100:+.1f}%" if v is not None and v == v else "—"


def _pct_num(v) -> str:
    """Fidelity's Total gain/loss percent, already a percent number."""
    return f"{v:+.1f}%" if v is not None and v == v else "—"

def _color_vs_intrinsic(v):
    """Color the vs Intrinsic cell.

    Convention: negative = price below fair value = cheap = GREEN.
                positive = price above fair value = expensive = RED.

    Thresholds are on the absolute gap:
      <= -15%  bright green  (clearly undervalued)
      <=  -5%  green         (modest discount)
      -5..+5%  grey          (near fair value)
      >=  +5%  orange        (modest premium)
      >= +15%  red           (clearly overvalued)
    """
    if v is None or v != v:
        return ""
    if v <= -0.15:
        return "color: #00E676;"   # bright green — undervalued
    if v <= -0.05:
        return "color: #4CAF50;"   # green — modest discount
    if v >= 0.15:
        return "color: #EF5350;"   # red — overvalued
    if v >= 0.05:
        return "color: #FFA726;"   # orange — modest premium
    return "color: #9AA0A6;"       # grey — near fair value


def _color_wonder(v):
    """Green when wonderfullness is high, red when low."""
    if v is None or v != v:
        return ""
    if v >= 8.0:
        return "color: #00E676;"
    if v >= 6.5:
        return "color: #4CAF50;"
    if v >= 5.0:
        return "color: #FFA726;"
    return "color: #EF5350;"

def _build_signals(df: pd.DataFrame) -> dict:
    """Compute Big5 growth + multi-method valuation for every equity symbol.

    Slow on first run (~1–3 min for 30–40 symbols). Writes nothing itself;
    the caller caches the returned dict.
    """
    from moatcheck import (
        fetch, compute_big5
    )
    from moatcheck.fetcher import FetchError

    symbols = sorted({
        s for s in df["Symbol"].dropna().unique()
        if isinstance(s, str) and s.isalpha() and 1 <= len(s) <= 5
    })

    out: dict[str, dict] = {}
    if not symbols:
        return out

    progress = st.progress(0.0, text="Analyzing positions…")
    for i, sym in enumerate(symbols):
        progress.progress(
            (i + 1) / len(symbols),
            text=f"Analyzing {sym} ({i+1}/{len(symbols)})…",
        )

        try:
            fin = fetch(sym)
        except FetchError as e:            
            print(f"[signals] {sym} FetchError: {e}", file=sys.stdout, flush=True)
            traceback.print_exc(file=sys.stdout)
            out[sym] = {}
            continue
        except Exception as e:
            print(f"[signals] {sym} EXCEPTION: {type(e).__name__}: {e}")
            traceback.print_exc()
            out[sym] = {}
            continue

        try:
            big5 = compute_big5(fin)
            eps_w = big5.eps.values          # {10: v, 5: v, 3: v, 1: v}
            rev_w = big5.sales.values

            eps_ttm = float(fin.eps.iloc[-1]) if not fin.eps.empty else None
            current_eps = eps_ttm
            fcf_ttm = (
                float(fin.free_cash_flow.iloc[-1])
                if not fin.free_cash_flow.empty else None
            )

            # --- Use the shared model growth logic from valuation.py ---
            # This ensures My Investments perfectly matches the Stock Analyzer.
            
            # Prepare the big5_values dictionary for the centralized valuation logic. Old code was using series directly.
            big5_values = {
                "eps": eps_w,
                "sales": rev_w,
                "fcf": getattr(big5, "fcf", None).values if getattr(big5, "fcf", None) is not None else {},
                "bvps": getattr(big5, "bvps", None).values if getattr(big5, "bvps", None) is not None else {},
                "roic": getattr(big5, "roic", None).values if getattr(big5, "roic", None) is not None else {},
            }

            # 1. Get growth (centralized)
            raw_growth = get_model_growth(fin, big5_values)            
            growth = raw_growth[0] if isinstance(raw_growth, tuple) else raw_growth
            if isinstance(growth, tuple):
                growth = growth[0] if growth else None

            # Fallback to best positive Big 5 EPS or Revenue growth if model growth is None/non-positive
            if growth is None or growth <= 0:
                for w in (5, 3, 10, 1):
                    v = eps_w.get(w)
                    if v is not None and v > 0:
                        growth = min(v, 0.40)
                        break
            if growth is None or growth <= 0:
                for w in (5, 3, 10, 1):
                    v = rev_w.get(w)
                    if v is not None and v > 0:
                        growth = min(v, 0.40)
                        break

            val_res = calculate_intrinsic_value(
                current_eps=current_eps,
                fcf_ttm=fcf_ttm,
                shares_outstanding=fin.shares_outstanding,
                book_value_per_share=fin.book_value_per_share,
                dividend_yield=fin.dividend_yield,
                current_price=fin.current_price,
                growth_rate=growth,
                historical_pe=fin.pe_ratio_ttm,
                valuation_method="model",
                big5_values=big5_values,
            )

            intrinsic = val_res.get("intrinsic_value") if isinstance(val_res, dict) else None
            method = val_res.get("method") if isinstance(val_res, dict) else None

            # If no model applied (e.g., negative EPS routed to median with growth=None),
            # retry median valuation with a conservative baseline growth rate if we have EPS or FCF.
            if intrinsic is None and method == "No models applicable":
                fallback_g = growth if (growth is not None and growth > 0) else 0.05
                if current_eps or (fcf_ttm and fcf_ttm > 0 and fin.shares_outstanding):
                    val_res = calculate_intrinsic_value(
                        current_eps=current_eps,
                        fcf_ttm=fcf_ttm,
                        shares_outstanding=fin.shares_outstanding,
                        book_value_per_share=fin.book_value_per_share,
                        dividend_yield=fin.dividend_yield,
                        current_price=fin.current_price,
                        growth_rate=fallback_g,
                        historical_pe=fin.pe_ratio_ttm,
                        valuation_method="median",
                        big5_values=big5_values,
                    )
                    if isinstance(val_res, dict):
                        intrinsic = val_res.get("intrinsic_value")
                        method = val_res.get("method")

            if intrinsic is None:
                print(
                    f"[no-model] {sym}: eps={current_eps}, growth={growth}, fcf={fcf_ttm}, "
                    f"bvps={fin.book_value_per_share}, pe={fin.pe_ratio_ttm}, val_res={val_res}",
                    file=sys.stdout,
                    flush=True,
                )
            


            out[sym] = {
                "rev_10y": rev_w.get(10),
                "rev_5y":  rev_w.get(5) or rev_w.get(3) or rev_w.get(1),
                "rev_3y":  rev_w.get(3) or rev_w.get(1),
                "rev_1y":  rev_w.get(1),
                "eps_10y": eps_w.get(10),
                "eps_5y":  eps_w.get(5) or eps_w.get(3) or eps_w.get(1),
                "eps_3y":  eps_w.get(3) or eps_w.get(1),
                "eps_1y":  eps_w.get(1),
                "wonderfulness": big5.wonderfulness().overall,
                "intrinsic_value": intrinsic,
                "intrinsic_method": method,
            }
        except Exception as e:
            print(f"[signals] {sym} inner EXCEPTION: {type(e).__name__}: {e}")
            print(traceback.format_exc(), file=sys.stdout, flush=True)
            out[sym] = {}

    progress.empty()
    return out


def _load_or_build_signals(df: pd.DataFrame) -> dict:
    """Load signals from cache, or build and cache if missing/stale."""
    cache_path = Path("data/investments_signals.json")
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    sig = _build_signals(df)
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sig, indent=2, default=str), encoding="utf-8")
        tmp.replace(cache_path)
    except Exception as e:
        print(f"[signals] Failed to write cache: {type(e).__name__}: {e}")
    return sig

def _fmt_compact(v: float | None) -> str:
    """Format a dollar amount compactly: $2.52M, $12.1K, $45.00."""
    if v is None:
        return "n/a"
    sign = "-" if v < 0 else ""
    av = abs(v)
    if av >= 1e9:
        return f"{sign}${av / 1e9:.2f}B"
    if av >= 1e6:
        return f"{sign}${av / 1e6:.2f}M"
    if av >= 1e3:
        return f"{sign}${av / 1e3:.1f}K"
    return f"{sign}${av:,.0f}"

def _find_csv() -> Path | None:
    for p in CSV_CANDIDATES:
        if p.exists():
            return p
    # Fall back to the newest Fidelity*.csv in data/
    if DATA_DIR.exists():
        matches = sorted(DATA_DIR.glob("Fidelity*.csv"), key=lambda p: p.stat().st_mtime)
        if matches:
            return matches[-1]
    return None

def get_holding_tickers() -> list[tuple[str, str]]:
    """Tickers held in the Fidelity positions CSV as [(symbol, description)], largest position first.

    Cash sweeps (SPAXX**, FCASH**...) and CUSIP-style rows are dropped. Returns [] if the file is
    missing or unreadable, so callers can simply hide the list.
    """
    import re

    try:
        path = _find_csv()
        if path is None:
            return []
        df = _derive(_parse_fidelity_csv(path))
    except Exception:
        return []
    if df.empty or "Symbol" not in df.columns:
        return []

    pat = re.compile(r"^[A-Z]{1,5}([.-][A-Z]{1,2})?$")
    best: dict[str, tuple[float, str]] = {}
    for _, r in df.iterrows():
        sym = str(r.get("Symbol", "")).strip().upper()
        if not pat.match(sym) or (len(sym) == 5 and sym.endswith("XX")):
            continue
        val = r.get("_value")
        val = float(val) if val == val and val is not None else 0.0
        desc = str(r.get("Description", "") or "").strip()
        tot = best.get(sym, (0.0, desc))[0] + val          # same stock held in several accounts
        best[sym] = (tot, best.get(sym, (0.0, desc))[1] or desc)
    return [(sym, d) for sym, (_, d) in sorted(best.items(), key=lambda kv: -kv[1][0])]


def _position_cols(df: pd.DataFrame) -> dict:
    """Names of the columns this CSV uses (Fidelity has renamed them over time)."""
    def first(*names):
        return next((n for n in names if n in df.columns), None)
    return {
        "today": first("Today's gain/loss dollar", "Today's Gain/Loss Dollar", "Today's gain/loss $"),
        "today_pct": first("Today's gain/loss percent", "Today's Gain/Loss Percent", "Today's gain/loss %"),
        "total": first("Total gain/loss dollar", "Total Gain/Loss Dollar", "Total gain/loss $"),
        "total_pct": first("Total gain/loss percent", "Total Gain/Loss Percent", "Total gain/loss %"),
    }


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_live_closes(symbols: tuple) -> dict:
    """{symbol: (latest_close, previous_close, date)} — delegates to data_provider.get_live_prices."""
    return get_live_prices(symbols)


def apply_live_prices(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Re-price the CSV positions with the latest Yahoo close.

    For every row with a ticker-like symbol and a quantity, sets Last price, Current value, Today's
    gain/loss and Total gain/loss from the latest close (cost basis stays from the CSV). Cash
    sweeps, CUSIP rows and anything Yahoo cannot price keep the CSV values, so the totals never
    lose a row. Returns (dataframe, info) where info has: live (rows repriced), total (priced rows
    attempted), as_of (latest price date), csv_value and live_value (portfolio totals).
    """
    import re

    info = {"live": 0, "total": 0, "as_of": None, "csv_value": float(pd.to_numeric(raw.get("Current value"), errors="coerce").fillna(0).sum()),
            "live_value": None}
    df = raw.copy()
    cols = _position_cols(df)
    pat = re.compile(r"^[A-Z]{1,5}([.-][A-Z]{1,2})?$")

    # Only rows the export already values: a row with no current value (a written-off or delisted
    # holding like ESINQ) is not turned into a position by a $0.00004 quote.
    cand = df[df["Symbol"].astype(str).str.strip().str.upper().map(lambda x: bool(pat.match(x)))
              & (pd.to_numeric(df["Quantity"], errors="coerce") > 0)
              & (pd.to_numeric(df["Current value"], errors="coerce").fillna(0) > 0)]
    if cand.empty:
        info["live_value"] = info["csv_value"]
        return df, info
    syms = tuple(sorted({str(x).strip().upper() for x in cand["Symbol"]}))
    info["total"] = int(len(cand))
    px = _fetch_live_closes(syms)
    if not px:
        info["live_value"] = info["csv_value"]
        info["error"] = "No live prices returned (yf.download empty and info fallback failed)"
        return df, info

    for idx, r in cand.iterrows():
        sym = str(r["Symbol"]).strip().upper()
        if sym not in px:
            continue
        last, prev, when = px[sym]
        qty = float(r["Quantity"])
        basis = r.get("Cost basis total")
        value = qty * last
        df.at[idx, "Last price"] = last
        df.at[idx, "Current value"] = value
        if cols["today"]:
            df.at[idx, cols["today"]] = qty * (last - prev)
        if cols["today_pct"]:
            df.at[idx, cols["today_pct"]] = (last / prev - 1) * 100
        if basis == basis and basis is not None and float(basis) > 0:
            if cols["total"]:
                df.at[idx, cols["total"]] = value - float(basis)
            if cols["total_pct"]:
                df.at[idx, cols["total_pct"]] = (value / float(basis) - 1) * 100
        info["live"] += 1
        if info["as_of"] is None or when > info["as_of"]:
            info["as_of"] = when

    info["live_value"] = float(pd.to_numeric(df["Current value"], errors="coerce").fillna(0).sum())
    return df, info


def _metric_html(label: str, value: str, sub: str = "", help_text: str = "",
                 sub_color: str = "#9aa0a6") -> str:
    """Render a metric card as HTML so we can control the help tooltip glyph."""
    tip = help_text.replace('"', "&quot;")
    info = (
        f'<span title="{tip}" style="cursor: help; color: #4CAF50; '
        f'margin-left: 4px; font-size: 0.85rem;">&#9432;</span>'
        if help_text else ""
    )
    sub_html = (
        f'<div style="font-size: 0.8rem; color: {sub_color}; margin-top: 0.15rem;">{sub}</div>'
        if sub else ""
    )
    return f"""
    <div style="line-height: 1.25;">
        <div style="color: rgba(250,250,250,0.6); font-size: 0.875rem; margin-bottom: 0.2rem;">
            {label}{info}
        </div>
        <div style="font-size: 1.75rem; font-weight: 400;">{value}</div>
        {sub_html}
    </div>
    """

def _parse_fidelity_csv(path: Path) -> pd.DataFrame:
    """Parse the Fidelity positions export into a clean dataframe."""
    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        skipinitialspace=True,
        engine="python",
        on_bad_lines="skip",
        index_col=False,          # <-- THE FIX: don't use first column as index
    )

    # Strip BOM and whitespace from column names
    df.columns = [c.lstrip("\ufeff").strip() for c in df.columns]

    # Drop any Unnamed columns (Fidelity's trailing comma produces one)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    # Drop rows where Symbol is empty or looks like a disclaimer
    df = df[df["Symbol"].astype(str).str.strip() != ""]
    df = df[~df["Symbol"].astype(str).str.startswith('"', na=False)]

    # Numeric conversion — non-numeric becomes NaN
    # --- Fidelity changed their CSV format. Map new column names to internal names ---
    rename_map = {
        "Last price": "Last price",
        "Change $": "Last price change",
        "Current value": "Current value",
        "Today's gain/loss $": "Today's gain/loss dollar",
        "Today's gain/loss %": "Today's gain/loss percent",
        "Total gain/loss $": "Total gain/loss dollar",
        "Total gain/loss %": "Total gain/loss percent",
        "% of account": "Percent of account",
        "Cost basis total": "Cost basis total",
        "Average cost basis": "Average cost basis",
    }
    
    # Rename the columns (only if they exist in the new format)
    for old_col, new_col in rename_map.items():
        if old_col in df.columns and new_col not in df.columns:
            df[new_col] = df[old_col]

    numeric_cols = [
        "Quantity", "Last price", "Last price change", "Current value",
        "Today's gain/loss dollar", "Today's gain/loss percent",
        "Total gain/loss dollar", "Total gain/loss percent",
        "Percent of account", "Cost basis total", "Average cost basis",
    ]

    def _num(series: pd.Series) -> pd.Series:
        s = (
            series.astype(str)
            .str.strip()
            .str.replace(r"[$,%+]", "", regex=True)
            .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
            .replace({"": None, "--": None, "n/a": None, "N/A": None, "Cash": None})
        )
        return pd.to_numeric(s, errors="coerce")

    for col in numeric_cols:
        if col in df.columns:
            df[col] = _num(df[col])

    return df


def _derive(df: pd.DataFrame) -> pd.DataFrame:
    """Add computed columns the dashboard needs."""
    out = df.copy()

    # Only positions with a market value participate in the totals.
    out["_value"] = out["Current value"].fillna(0.0)
    out["_basis"] = out["Cost basis total"].fillna(0.0)

    total_value = out["_value"].sum()
    out["% of portfolio"] = out["_value"] / total_value if total_value else 0.0

    # Concentration flag — over 10% of portfolio in a single name
    out["Concentration"] = out["% of portfolio"].apply(
        lambda w: "⚠ over 10%" if w >= 0.10 else ""
    )

    # Position size bucket
    out["Size"] = pd.cut(
        out["% of portfolio"],
        bins=[-1, 0.001, 0.01, 0.05, 0.10, 1.0],
        labels=["", "<1%", "1–5%", "5–10%", ">10%"],
    ).astype(str)

    return out

def _load_portfolio_capital() -> dict | None:
    """Load data/portfolio_capital.json if it exists."""
    path = Path("data/portfolio_capital.json")
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _compute_net_deposits(cap: dict | None) -> float | None:
    """Total cash put into the portfolio, net of withdrawals."""
    if cap is None:
        return None
    starting = float(cap.get("starting_capital", 0) or 0)
    deposits = sum(float(d.get("amount", 0)) for d in cap.get("deposits", []))
    withdrawals = sum(float(w.get("amount", 0)) for w in cap.get("withdrawals", []))
    net = starting + deposits - withdrawals
    return net if net > 0 else None


def _years_since(date_str: str | None) -> float | None:
    if not date_str:
        return None
    try:
        inception = datetime.fromisoformat(date_str)
        delta = datetime.now() - inception
        years = delta.days / 365.25
        return years if years > 0 else None
    except Exception:
        return None

def _broker_summary_card(
    title: str,
    df: pd.DataFrame | None,
    live_info: dict | None,
    path: Path | None,
    total_portfolio_value: float = 0.0,
) -> None:
    if df is None or df.empty:
        with st.container(border=True):
            st.markdown(f"#### {title}")
            st.info(f"No `{title.lower()}_positions.csv` loaded.")
        return

    equities = df[df["_value"] > 0]
    total_val = float(equities["_value"].sum())
    total_basis = float(equities["_basis"].sum())
    gain = total_val - total_basis
    gain_pct = (gain / total_basis * 100.0) if total_basis > 0 else 0.0
    today_dlr = (
        float(equities["Today's gain/loss dollar"].fillna(0.0).sum())
        if "Today's gain/loss dollar" in equities.columns
        else 0.0
    )
    base_val = total_val - today_dlr
    today_pct = (today_dlr / base_val * 100.0) if base_val > 0 else 0.0
    share_pct = (total_val / total_portfolio_value * 100.0) if total_portfolio_value > 0 else 0.0

    gain_color = "#4ade80" if gain >= 0 else "#f87171"
    gain_bg = "rgba(34, 197, 94, 0.14)" if gain >= 0 else "rgba(239, 68, 68, 0.14)"
    today_color = "#4ade80" if today_dlr > 0 else ("#f87171" if today_dlr < 0 else "#9aa0a6")
    today_bg = (
        "rgba(34, 197, 94, 0.14)"
        if today_dlr > 0
        else ("rgba(239, 68, 68, 0.14)" if today_dlr < 0 else "rgba(148, 163, 184, 0.14)")
    )

    as_of = (live_info or {}).get("as_of")
    live_cnt = (live_info or {}).get("live", 0)
    tot_cnt = (live_info or {}).get("total", 0)
    src_note = f"Live {as_of} ({live_cnt}/{tot_cnt})" if live_cnt else "CSV snapshot"
    file_note = path.name if path is not None else ""

    st.markdown(
        f"""
        <div style="border:1px solid rgba(255,255,255,0.12); border-radius:12px; padding:1rem 1.15rem;
                    background:rgba(255,255,255,0.02); font-variant-numeric:tabular-nums;">
            <div style="display:flex; justify-content:space-between; align-items:baseline; margin-bottom:0.45rem;">
                <span style="font-size:1.15rem; font-weight:700;">{title}</span>
                <span style="font-size:0.8rem; color:#9aa0a6;">{share_pct:.1f}% of total · {len(equities)} positions</span>
            </div>
            <div style="height:4px; border-radius:999px; background:rgba(255,255,255,0.08); overflow:hidden; margin-bottom:0.9rem;">
                <div style="height:100%; width:{min(share_pct, 100.0):.1f}%; background:#4CAF50;"></div>
            </div>
            <div style="display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:0.75rem 1rem;">
                <div>
                    <div style="font-size:0.75rem; color:rgba(250,250,250,0.6);">Value</div>
                    <div style="font-size:1.65rem; font-weight:600; line-height:1.2;">{_fmt_compact(total_val)}</div>
                </div>
                <div>
                    <div style="font-size:0.75rem; color:rgba(250,250,250,0.6);">Cost Basis</div>
                    <div style="font-size:1.65rem; font-weight:600; line-height:1.2;">{_fmt_compact(total_basis)}</div>
                </div>
                <div>
                    <div style="font-size:0.75rem; color:rgba(250,250,250,0.6);">Lifetime Gain</div>
                    <div style="font-size:1.25rem; font-weight:600; color:{gain_color}; line-height:1.25;">{_fmt_compact(gain)}</div>
                    <span style="display:inline-block; margin-top:0.2rem; padding:1px 7px; border-radius:999px;
                                 font-size:0.72rem; font-weight:600; background:{gain_bg}; color:{gain_color};">
                        {gain_pct:+.1f}%
                    </span>
                </div>
                <div>
                    <div style="font-size:0.75rem; color:rgba(250,250,250,0.6);">Today's Change</div>
                    <div style="font-size:1.25rem; font-weight:600; color:{today_color}; line-height:1.25;">{_fmt_compact(today_dlr)}</div>
                    <span style="display:inline-block; margin-top:0.2rem; padding:1px 7px; border-radius:999px;
                                 font-size:0.72rem; font-weight:600; background:{today_bg}; color:{today_color};">
                        {today_pct:+.2f}%
                    </span>
                </div>
            </div>
            <div style="margin-top:0.85rem; padding-top:0.55rem; border-top:1px solid rgba(255,255,255,0.07);
                        font-size:0.74rem; color:#9aa0a6; display:flex; justify-content:space-between;">
                <code>{file_note}</code>
                <span>{src_note}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_broker_hero_columns(
    fid_df: pd.DataFrame | None, fid_info: dict | None, fid_path: Path | None,
    van_df: pd.DataFrame | None, van_info: dict | None, van_path: Path | None,
) -> None:
    col_f, col_v = st.columns(2)
    total_val = sum(float(d[d["_value"] > 0]["_value"].sum()) for d in (fid_df, van_df) if d is not None and not d.empty)
    with col_f:
        _broker_summary_card("Fidelity", fid_df, fid_info, fid_path,total_val)
    with col_v:
        _broker_summary_card("Vanguard", van_df, van_info, van_path,total_val)

def _hero_strip(df: pd.DataFrame) -> None:
    equities = df[df["_value"] > 0]
    total_value = equities["_value"].sum()
    total_basis = equities["_basis"].sum()
    lifetime_gain = total_value - total_basis
    lifetime_gain_pct = (lifetime_gain / total_basis * 100) if total_basis else 0.0

    cap = _load_portfolio_capital()
    net_deposits = _compute_net_deposits(cap)
    total_ror = (
        (total_value - net_deposits) / net_deposits
        if net_deposits and net_deposits > 0
        else None
    )

    annualized = None
    if total_ror is not None and cap is not None:
        years = _years_since(cap.get("inception_date"))
        if years and years > 0:
            try:
                annualized = (1 + total_ror) ** (1 / years) - 1
            except (ValueError, OverflowError):
                annualized = None

    today_col = next(
        (c for c in (
            "Today's gain/loss dollar",
            "Today's Gain/Loss Dollar",
            "Today's gain/loss $",
        ) if c in equities.columns),
        None,)
    
    today_dollars = float(equities[today_col].fillna(0.0).sum()) if today_col else 0.0

    base_value = total_value - today_dollars
    today_pct = (today_dollars / base_value * 100.0) if base_value > 0 else 0.0

    # ---- Row 1: composition ----
    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Portfolio Value", _fmt_compact(total_value))
    c2.metric("Cost Basis", _fmt_compact(total_basis))

    c3.markdown(_metric_html(
        "Total Lifetime Gain",
        _fmt_compact(lifetime_gain),
        sub=f"↑ {lifetime_gain_pct:+.1f}%",
        sub_color="#4CAF50" if lifetime_gain >= 0 else "#EF5350",
        help_text="Unrealized gain on current holdings: Portfolio Value − Cost Basis.",
    ), unsafe_allow_html=True)

    if today_dollars > 0:
        t_color = "normal"
    elif today_dollars < 0:
        t_color = "inverse"
    else:
        t_color = "off"

    c4.metric(
        "Today's Change",
        _fmt_compact(today_dollars),
        delta=f"{today_pct:+.2f}%",
        delta_color=t_color,
    )
    c5.metric("Positions", f"{len(equities)}")

    # ---- Row 2: performance ----
    st.markdown("#### Performance")
    p1, p2, p3, p4, p5 = st.columns(5)

    p1.markdown(_metric_html(
        "Total ROR",
        f"{total_ror * 100:+,.1f}%" if total_ror is not None else "n/a",
        help_text="Lifetime cumulative return: (Portfolio Value − Net Deposits) / Net Deposits.",
    ), unsafe_allow_html=True)

    p2.markdown(_metric_html(
        "Annualized",
        f"{annualized * 100:+.2f}%" if annualized is not None else "n/a",
        help_text="Compound annual growth rate from inception to today.",
    ), unsafe_allow_html=True)

    try:
        returns = _portfolio_returns(df, windows=(10, 5, 3))
    except Exception:
        returns = {}

    def _ret_col(col, label: str, w: int) -> None:
        r = returns.get(w, {})
        cagr = r.get("cagr")
        n_in = r.get("n_included", 0)
        n_tot = r.get("n_total", 0)
        cov_basis = r.get("coverage_basis", 0.0)
        tot_basis = r.get("total_basis", 0.0)

        if cagr is None or n_in == 0:
            col.markdown(_metric_html(
                label, "n/a",
                help_text=f"No holdings with at least {w} years of history.",
            ), unsafe_allow_html=True)
            return

        basis_pct = (cov_basis / tot_basis * 100) if tot_basis > 0 else 0
        sub = f"{n_in}/{n_tot} · {basis_pct:.0f}% basis"

        col.markdown(_metric_html(
            label,
            f"{cagr * 100:+.2f}%",
            sub=sub,
            sub_color="#9aa0a6",
            help_text=(
                f"Cost-basis-weighted CAGR of positions with at least {w} years "
                f"of price history. Weighted by what you paid, not current value. "
                f"Covers {n_in} of {n_tot} positions ({basis_pct:.0f}% of your cost basis)."
            ),
        ), unsafe_allow_html=True)

    _ret_col(p3, "10-Year", 10)
    _ret_col(p4, "5-Year", 5)
    _ret_col(p5, "3-Year", 3)

def _account_breakdown(df: pd.DataFrame) -> None:
    st.markdown("#### Account Breakdown")

    rows = []
    for acct, group in df.groupby("Account name", dropna=False):
        if pd.isna(acct) or str(acct).strip() == "":
            continue
        # Cash rows have no Symbol but a Current value — count them.
        val = group["_value"].sum()
        basis = group["_basis"].sum()
        gain = val - basis
        gain_pct = (gain / basis * 100) if basis else 0.0

        # Top non-cash holding by value
        holdings = group[group["Symbol"].str.match(r"^[A-Z]", na=False)]
        top_symbol = ""
        top_weight = 0.0
        if not holdings.empty and val > 0:
            top = holdings.sort_values("_value", ascending=False).iloc[0]
            top_symbol = str(top["Symbol"])
            top_weight = top["_value"] / val

        rows.append({
            "Account": str(acct),
            "Value": val,
            "Cost Basis": basis,
            "Gain/Loss": gain,
            "Gain %": gain_pct,
            "Positions": int((group["_value"] > 0).sum()),
            "Top Holding": f"{top_symbol} ({top_weight:.0%})" if top_symbol else "—",
        })

    acct_df = pd.DataFrame(rows).sort_values("Value", ascending=False).reset_index(drop=True)

    acct_df_display = acct_df.copy()
    for col in ("Value", "Cost Basis", "Gain/Loss"):
        if col in acct_df_display.columns:
            acct_df_display[col] = acct_df_display[col].map(_fmt_compact)
    if "Gain %" in acct_df_display.columns:
        acct_df_display["Gain %"] = acct_df_display["Gain %"].map(lambda v: f"{v:+.1f}%")

    st.dataframe(acct_df_display, width="stretch", hide_index=True)


def _action_summary_placeholder() -> None:
    """Placeholder — phase 2 will fill these based on valuation + wonderfullness."""
    st.markdown("#### Action Summary")
    st.caption(
        "Valuation-based BUY / HOLD / SELL signals are coming in phase 2. "
        "This section will rank each holding by Wonderfulness and compare the "
        "current price against DCF / Lynch / Graham / PEG fair values."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("🟢 BUY candidates", "—")
    c2.metric("🟡 HOLD", "—")
    c3.metric("🔴 SELL / TRIM", "—")


def _positions_table(df: pd.DataFrame, signals: dict) -> None:
    st.markdown("#### All Positions")

    f1, f2, f3 = st.columns([2, 2, 3])
    with f1:
        account_filter = st.multiselect(
            "Account",
            options=sorted(df["Account name"].dropna().unique().tolist()),
            default=[],
            key="pos_account_filter",
        )
    with f2:
        size_filter = st.multiselect(
            "Position size",
            options=["<1%", "1–5%", "5–10%", ">10%"],
            default=[],
            key="pos_size_filter",
        )
    with f3:
        search = st.text_input("Search symbol", "", key="pos_search").strip().upper()

    view = df.copy()
    if account_filter:
        view = view[view["Account name"].isin(account_filter)]
    if size_filter:
        view = view[view["Size"].isin(size_filter)]
    if search:
        view = view[view["Symbol"].str.contains(search, na=False)]

    view = view[view["Symbol"].str.match(r"^[A-Z]{1,5}$", na=False)]

    rows = []
    for _, r in view.iterrows():
        sym = str(r["Symbol"])
        sig = signals.get(sym, {}) or {}
        intrinsic = sig.get("intrinsic_value")
        price = r["Last price"]

        vs = None
        if intrinsic and price and price == price and intrinsic == intrinsic:
            vs = (price - intrinsic) / intrinsic

        rows.append({
            "Symbol": sym,
            "Account": r["Account name"],
            "Qty": r["Quantity"],
            "Value": r["_value"],
            "Gain %": r["Total gain/loss percent"],
            "Price": price,
            "Intrinsic": intrinsic,
            "vs Intrinsic": vs,
            "Method": sig.get("intrinsic_method") or "",
            "Rev 5y": sig.get("rev_5y"),
            "Rev 3y": sig.get("rev_3y"),
            "Rev 1y": sig.get("rev_1y"),
            "EPS 5y": sig.get("eps_5y"),
            "EPS 3y": sig.get("eps_3y"),
            "EPS 1y": sig.get("eps_1y"),
            "Wonder": sig.get("wonderfulness"),
        })

    out = pd.DataFrame(rows)
    if out.empty:
        st.info("No positions to display.")
        return

    out = out.sort_values("Value", ascending=False).reset_index(drop=True)

    # ---- Build the styled dataframe: numeric values in, formatted display out ----
    styled = (
        out.style
        .format({
            "Qty": lambda v: f"{v:,.0f}" if v == v else "—",
            "Value": _money,
            "Gain %": _pct_num,
            "Price": _money,
            "Intrinsic": _money,
            "vs Intrinsic": lambda v: f"{v * 100:+.0f}%" if v == v else "—",
            "Rev 5y": _pct_frac,
            "Rev 3y": _pct_frac,
            "Rev 1y": _pct_frac,
            "EPS 5y": _pct_frac,
            "EPS 3y": _pct_frac,
            "EPS 1y": _pct_frac,
            "Wonder": lambda v: f"{v:.1f}/10" if v == v else "—",
        }, na_rep="—")
        .map(_color_vs_intrinsic, subset=["vs Intrinsic"])
        .map(_color_wonder, subset=["Wonder"])
    )

    st.dataframe(styled, width="stretch", hide_index=True)
    st.caption(
        f"Showing {len(out)} rows. "
        "Growth columns are CAGRs over each window. "
        "Wonder is the 0–10 quality score. "
        "Intrinsic is the model valuation method that succeeded — see Method. "
        "vs Intrinsic: green = trading below fair value, red = above."
    )


def _concentration_warnings(df: pd.DataFrame) -> None:
    st.markdown("#### Concentration Warnings")

    warnings: list[str] = []

    # 1. Single-name concentration
    over_10 = df[df["% of portfolio"] >= 0.10].sort_values("% of portfolio", ascending=False)
    for _, row in over_10.iterrows():
        warnings.append(
            f"**{row['Symbol']}** is {row['% of portfolio']:.1%} of your portfolio "
            f"({row['Account name']}) — over the 10% single-name threshold."
        )

    # 2. Account concentration
    acct_totals = df.groupby("Account name")["_value"].sum()
    grand_total = acct_totals.sum()
    if grand_total:
        for acct, val in acct_totals.items():
            pct = val / grand_total
            if pct >= 0.50:
                warnings.append(
                    f"**{acct}** holds {pct:.0%} of your total invested assets."
                )

    # 3. Losers over 10% of portfolio cost
    losers = df[
        (df["Total gain/loss percent"] < -20) & (df["% of portfolio"] > 0.005)
    ].sort_values("Total gain/loss percent")
    for _, row in losers.iterrows():
        warnings.append(
            f"**{row['Symbol']}** is down {row['Total gain/loss percent']:.0f}% "
            f"({row['% of portfolio']:.1%} of portfolio)."
        )

    if not warnings:
        st.success("No concentration warnings triggered.")
        return

    for w in warnings:
        st.warning(w)


def render_my_investments() -> None:
    st.header("📁 My Investments")
    st.caption(
        "Combined view of Fidelity and Vanguard holdings. "
        "Drop exports into `data/fidelity_positions.csv` and `data/vanguard_positions.csv`."
    )

    fid_path = _find_fidelity_csv()
    van_path = _find_vanguard_csv()

    if fid_path is None and van_path is None:
        st.warning(
            "No Fidelity or Vanguard positions CSV found in `data/`."
        )
        return

    frames: list[pd.DataFrame] = []
    fid_df = fid_info = None
    van_df = van_info = None

    if fid_path is not None:
        try:
            fid_raw = _normalize_fidelity_df(_parse_fidelity_csv(fid_path))
            fid_live, fid_info = apply_live_prices(fid_raw)
            fid_df = _derive(fid_live)
            frames.append(fid_df)
        except Exception as e:
            st.error(f"Fidelity CSV error: {e}")

    if van_path is not None:
        try:
            van_raw = _parse_vanguard_csv(van_path)
            van_live, van_info = apply_live_prices(van_raw)
            van_df = _derive(van_live)
            frames.append(van_df)
        except Exception as e:
            st.error(f"Vanguard CSV error: {e}")

    if not frames:
        st.warning("Both CSVs parsed to zero rows.")
        return

    # 2-column broker hero strip
    _render_broker_hero_columns(fid_df, fid_info, fid_path, van_df, van_info, van_path)

    # Integrated portfolio across both brokers
    df = pd.concat(frames, ignore_index=True)
    # Recompute portfolio-wide weights and concentration buckets across combined holdings
    df = _derive(df)

    st.divider()
    _hero_strip(df)                 # Combined Hero Strip + Performance (ROR / CAGRs)
    _render_52w_alert(df)           # 52-week high stock alerts
    _render_top_movers(df)          # Top Movers (already aggregates across accounts)
    if "Symbol" in df.columns:
        _render_sma_cross_alerts(df["Symbol"].tolist(), lookback_days=10)

    with st.spinner("Loading valuations..."):
        signals = _load_or_build_signals(df)

    _render_bargain_buys(df, signals)
    st.divider()

    c1, c2 = st.columns([1, 4])
    with c1:
        if st.button("🔄 Refresh analysis", key="refresh_signals"):
            Path("data/investments_signals.json").unlink(missing_ok=True)
            st.rerun()
    with c2:
        st.caption(
            "Refresh recomputes growth + valuations for every position across Fidelity & Vanguard. "
            "First run takes 1–3 minutes; results are cached."
        )

    _positions_table(df, signals)
    st.divider()
    _concentration_warnings(df)
    st.divider()
    _account_breakdown(df)

    st.caption(
        "Read-only snapshot. Not investment advice. "
        "Intrinsic values are model estimates, not predictions."
    )

def _render_sma_cross_alerts(symbols: list[str], lookback_days: int = 10) -> None:
    clean_syms = tuple(
        sorted({str(s).strip().upper() for s in symbols if s and str(s).strip()})
    )
    if not clean_syms:
        return

    with st.spinner("Checking 50/200-day Golden & Death Crosses..."):
        scan = _cached_scan_crosses(clean_syms, lookback_days=lookback_days, history_period="2y")

    fresh_golden = [
        sig for sig in scan["golden"].values() if sig.is_fresh and sig.cross_type == "golden_cross"
    ]
    fresh_death = [
        sig for sig in scan["death"].values() if sig.is_fresh and sig.cross_type == "death_cross"
    ]

    st.subheader(f"Golden Cross Alert and Death Cross Alerts (Last {lookback_days} Sessions)")

    if not fresh_golden and not fresh_death:
        st.caption("No fresh Golden Cross or Death Cross signals detected across current holdings.")
        return

    cols = st.columns(2)

    with cols[0]:
        st.markdown("**Golden Crosses (50-SMA > 200-SMA)**")
        if not fresh_golden:
            st.caption("None in window.")
        for sig in sorted(fresh_golden,
                        key=lambda x: (x.days_since_cross if x.days_since_cross is not None else 999, x.symbol),):
            spread = f"{sig.spread_pct:+.1f}%" if sig.spread_pct is not None else "n/a"
            price = f"${sig.last_price:,.2f}" if sig.last_price is not None else "n/a"
            st.success(
                f"**{sig.symbol}** — {price} · Crossed {sig.days_since_cross}d ago "
                f"({sig.crossed_on}) · Spread: {spread}"
            )

    with cols[1]:
        st.markdown("**Death Crosses (50-SMA < 200-SMA)**")
        if not fresh_death:
            st.caption("None in window.")
        for sig in sorted(fresh_death, key=lambda x: (x.days_since_cross if x.days_since_cross is not None else 999, x.symbol),):
            spread = f"{sig.spread_pct:+.1f}%" if sig.spread_pct is not None else "n/a"
            price = f"${sig.last_price:,.2f}" if sig.last_price is not None else "n/a"
            st.warning(
                f"**{sig.symbol}** — {price} · Crossed {sig.days_since_cross}d ago "
                f"({sig.crossed_on}) · Spread: {spread}"
            )