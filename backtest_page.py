# backtest_page.py
"""Back Test page — Streamlit UI for running historical strategy simulations."""
from __future__ import annotations

import os
os.environ["PYTHONWARNINGS"] = "ignore"

# --- ALL IMPORTS FIRST ---
import warnings
import logging
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
import streamlit as st

# --- THEN SUPPRESS WARNINGS ---
warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)
logging.getLogger("yfinance_cache").setLevel(logging.CRITICAL)

# Leverage vs QQQ for the Sleeves vol overlay when trend signals are read from QQQ.
LEVERAGED_NASDAQ = {"TQQQ": 3.0, "QLD": 2.0}


def _check_data_quality(prices: pd.DataFrame, ticker: str) -> None:
    """Perform sanity checks on the backtest data before running strategies."""
    if prices.empty:
        return

    st.markdown("### 🕵️ Data Quality Check")

    start_date = prices.index[0].strftime("%Y-%m-%d")
    end_date = prices.index[-1].strftime("%Y-%m-%d")
    total_rows = len(prices)
    expected_years = (prices.index[-1] - prices.index[0]).days / 365.25

    bdays = pd.bdate_range(start=prices.index[0], end=prices.index[-1])
    missing_days = len(bdays) - total_rows
    expected_missing = expected_years * 9
    missing_pct = (missing_days / len(bdays)) * 100 if len(bdays) > 0 else 0

    bad_price_rows = prices[(prices["close"] <= 0) | (prices["open"] <= 0)]
    bad_price_count = len(bad_price_rows)

    daily_returns = prices["close"].pct_change()
    jumps = daily_returns[daily_returns.abs() > 0.50]
    jump_count = len(jumps)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Trading Days", f"{total_rows:,}", help=f"From {start_date} to {end_date}")
    c2.metric("Missing Business Days", f"{missing_days:,}", delta=f"{missing_pct:.1f}%",
              delta_color="inverse" if missing_days > expected_missing else "normal")

    if bad_price_count > 0:
        c3.metric("Zero/Negative Prices", f"{bad_price_count:,}", delta="FAIL", delta_color="inverse")
    else:
        c3.metric("Zero/Negative Prices", "0", delta="PASS", delta_color="normal")

    if jump_count > 0:
        c4.metric("Massive Jumps (>50%)", f"{jump_count:,}", delta="WARN", delta_color="inverse")
    else:
        c4.metric("Massive Jumps (>50%)", "0", delta="PASS", delta_color="normal")

    if bad_price_count > 0:
        st.error(f"⚠️ Found {bad_price_count} rows with zero or negative prices. This will break the backtest engine.")

    if jump_count > 0:
        st.warning(f"⚠️ Found {jump_count} single-day jumps >50%. If this is a long-term backtest, Yahoo Finance likely failed to adjust for a stock split. Returns may be inaccurate.")
        with st.expander("View Massive Jumps"):
            jump_df = prices.loc[jumps.index, ["close"]].copy()
            jump_df["Return"] = jumps * 100
            st.dataframe(jump_df.style.format({"close": "${:.2f}", "Return": "{:+.1f}%"}))

    if missing_days > expected_missing + 20:
        st.warning(f"⚠️ Found {missing_days} missing business days (expected ~{expected_missing:.0f} for holidays). Data may have gaps.")
        st.session_state["backtest_warning"] = f"⚠️ Data gap detected: {missing_days} missing trading days."
    else:
        st.session_state.pop("backtest_warning", None)

    dropped = prices.attrs.get("dropped_ticker_bars", 0)
    if dropped > 5:
        st.warning(f"⚠️ {dropped} {ticker} bars were dropped because QQQ or the signal symbol has no matching trading day.")

    if bad_price_count == 0 and jump_count == 0 and missing_days <= expected_missing + 5 and dropped <= 5:
        st.success("✅ Data quality looks excellent. No gaps, bad ticks, or massive split jumps detected.")

    st.markdown("---")


def render_backtest() -> None:
    """Back Test page — run historical simulations of trading strategies."""
    st.header("🧪 Back Test")

    st.markdown(
        "Compare multiple long-or-cash strategies on historical data. "
        "All strategies execute at next-day open."
    )
    st.markdown(
        "- **Buy and Hold** — fully invested in the target ticker the entire window. The passive baseline.\n"
        "- **Sleeves (traded live)** — trend-regime sleeve: 80% weight above both the 50- and 250-day MA, 40% between, 0% below both, scaled down when volatility is high and moved at most 10 points a day. Long-or-cash.\n"
        "- **7-Step Dial (live rules)** — the live 7-vote dial, calling the same vote functions as the app. Holds TQQQ at the dial weight when bullish, cash otherwise (the short leg is not traded).\n"
        "- **One Percent A Week** — weekly swing. Buys a 1% close below the week's first open; exits on +1%, a 0.5% stop, or at the week's last close. Never held over a weekend.\n"
        "- **Swing - since last exit** — buys when price drops *Swing %* below the running high, and sells when it recovers *Swing %* from entry.\n"
        "- **Swing - 20-day window** — buys when price drops *Swing %* below the 20-day high.\n"
        "- **Swing - 60-day window** — buys when price drops *Swing %* below the 60-day high.\n"
        "- **Regime-Aware Swing** — combines the Swing strategy with a macro filter. Only buys the *Swing %* dip if QQQ is above its 200-day moving average (bull market). Stays in cash if QQQ is below."
    )

    # ---------- Import lazily so the page only loads its deps when opened ----------
    try:
        from backtest import load_backtest_data, run_backtest
        import backtest_strategies as bs
    except Exception as e:
        st.error(f"Could not load backtest modules: {e}")
        return

    # ---------- Input row ----------
    c0, c0b, c1, c2, c3, c4 = st.columns([1.2, 1.5, 1.2, 1.4, 1.1, 1.0])

    with c0:
        ticker_input = st.text_input("Ticker", value="TQQQ", key="backtest_ticker")
        backtest_ticker = ticker_input.strip().upper()

    with c0b:
        signal_choice = st.selectbox(
            "Trend signals read",
            options=["Traded ticker's own price", "QQQ (Nasdaq-100)"],
            index=1 if backtest_ticker in LEVERAGED_NASDAQ else 0,
            help="The regime logic (50/250-day MAs, Bollinger, 200-day filter) reads this price series. "
                 "Use QQQ for leveraged Nasdaq ETFs like TQQQ, as the live app does. "
                 "The swing and One Percent A Week rules always use the traded ticker's own price.",
            key=f"backtest_signal_choice_{backtest_ticker in LEVERAGED_NASDAQ}",
        )
        signal_symbol = backtest_ticker if signal_choice.startswith("Traded") else "QQQ"

    with c1:
        period_label = st.selectbox(
            "Period",
            options=["1m", "3m", "6m", "1y", "2y", "3y", "5y", "8y", "10y", "20y", "Max"],
            index=5,
        )

    with c2:
        starting_cash = st.number_input(
            "Starting cash ($)",
            min_value=1000.0, max_value=10_000_000.0, value=10_000.0, step=1000.0,
        )

    with c3:
        swing_pct = st.number_input(
            "Swing %",
            min_value=1.0, max_value=50.0, value=15.0, step=1.0, format="%.1f",
            help="For the Swing strategy: buy when price drops this % below the running high; "
                 "sell when up this % from entry.",
            key="backtest_swing_pct",
        )

    with c4:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        _btn_slot = st.empty()
        if not st.session_state.get("backtest_running"):
            run_clicked = _btn_slot.button("▶ Run All", type="primary", width="stretch", key="backtest_btn")
            if run_clicked:
                st.session_state["backtest_running"] = True
                st.rerun()
        else:
            run_clicked = False
            _btn_slot.markdown(
                '<div style="display:flex; align-items:center; justify-content:center; '
                'height:38px; background:#2a2a2a; border-radius:8px; color:#9aa0a6; '
                'font-size:0.9rem;">'
                '<span style="display:inline-block; width:16px; height:16px; '
                'border:2px solid #4DABF7; border-top-color:transparent; '
                'border-radius:50%; animation:spin 0.8s linear infinite; '
                'margin-right:0.5rem;"></span>'
                'Running…</div>'
                '<style>@keyframes spin { to { transform: rotate(360deg); } }</style>',
                unsafe_allow_html=True,
            )

    # ---------- Convert period label to a start date ----------
    today = datetime.now().date()
    period_days = {
        "1m": 30, "3m": 90, "6m": 180, "1y": 365,
        "2y": 730, "3y": 1095, "5y": 1825,
        "8y": 2920, "10y": 3650, "20y": 7300, "Max": 9999,
    }
    start_date = (today - timedelta(days=period_days[period_label])).isoformat()
    end_date = today.isoformat()

    # ---------- Do the work when the spinner is showing ----------
    if st.session_state.get("backtest_running"):
        try:
            with st.spinner(f"Loading historical prices for {backtest_ticker}…"):
                try:
                    prices = load_backtest_data(backtest_ticker, start_date, end_date, signal_symbol=signal_symbol)
                except Exception as e:
                    st.error(f"Could not load price data: {e}")
                    st.session_state["backtest_running"] = False
                    return

            if prices.empty or len(prices) < 60:
                st.warning(f"Not enough data for a {period_label} backtest — got {len(prices)} bars.")
                st.session_state["backtest_running"] = False
                return

            _check_data_quality(prices, backtest_ticker)

            start_ts = pd.Timestamp(start_date)
            leverage = LEVERAGED_NASDAQ.get(backtest_ticker, 1.0) if signal_symbol == "QQQ" else 1.0

            window = prices[prices.index >= start_ts]
            if len(window) < 30:
                st.warning(f"Only {len(window)} bars in the window for {backtest_ticker}; pick a longer period.")
                st.session_state["backtest_running"] = False
                return

            results = {}
            for name, fn in bs.STRATEGIES.items():
                sig = fn(prices, trade_start=start_ts, swing_pct=swing_pct / 100.0, leverage=leverage)
                results[name] = run_backtest(
                    window, sig.weight, starting_cash=starting_cash, warmup_days=0,
                    exit_at_close=sig.exit_at_close, ticker=backtest_ticker,
                )

            st.session_state["backtest_meta"] = {"ticker": backtest_ticker, "signal_symbol": signal_symbol, "leverage": leverage}
            st.session_state["backtest_results"] = results
            st.session_state["backtest_prices"] = prices

        except Exception as e:
            st.error(f"Backtest error: {e}")
        finally:
            st.session_state["backtest_running"] = False

        st.rerun()

    # ---------- Display results ----------
    results = st.session_state.get("backtest_results")
    prices = st.session_state.get("backtest_prices")
    if results is None or prices is None:
        st.info("Choose a period and starting cash, then click **Run All**.")
        return

    first = next(iter(results.values()))
    meta = st.session_state.get("backtest_meta", {})
    bt_ticker = first.ticker or "Ticker"
    st.caption(
        f"Window: **{first.start_date.date()} → {first.end_date.date()}** "
        f"({(first.end_date - first.start_date).days} days) · "
        f"Starting cash: **${first.starting_cash:,.0f}** · "
        f"Ticker: **{bt_ticker}** · Trend signals from: **{meta.get('signal_symbol', bt_ticker)}**"
    )

    if "backtest_warning" in st.session_state:
        st.warning(st.session_state["backtest_warning"])

    # ---------- Strategy comparison table ----------
    st.markdown("#### Strategy Comparison")

    rows = []
    for name, r in results.items():
        calmar = r.cagr / r.max_drawdown if r.max_drawdown > 0 else 0.0
        end_cash = r.starting_cash * (1 + r.total_return)
        display_name = name
        if "Swing" in name and "Regime-Aware" not in name:
            parts = name.split(" - ", 1)
            suffix = parts[1] if len(parts) == 2 else ""
            display_name = f"Swing {swing_pct:.0f}% - {suffix}".rstrip(" -")

        rows.append({
            "Strategy": display_name,
            "Total Return": f"{r.total_return*100:+.2f}%",
            "CAGR": f"{r.cagr*100:+.2f}%",
            "Max Drawdown": f"{r.max_drawdown*100:.2f}%",
            "Total Capital": f"${end_cash:,.0f}",
            "Sharpe *": f"{r.sharpe:.2f}",
            "Calmar **": f"{calmar:.2f}",
            "Trades": f"{r.num_trades}",
            "Win Rate": f"{r.win_rate*100:.0f}%",
            "Avg Exposure": f"{r.avg_exposure*100:.0f}%",
        })

    comparison_df = pd.DataFrame(rows)

    def _style_comparison(df):
        styles = pd.DataFrame("", index=df.index, columns=df.columns)
        for i, (_, r) in enumerate(results.items()):
            ret = r.total_return
            dd = r.max_drawdown
            styles.loc[i, "Total Return"] = "color: #00E676;" if ret >= 0 else "color: #EF5350;"
            styles.loc[i, "Max Drawdown"] = "color: #EF5350;" if dd >= 0.30 else "color: #FFA726;" if dd >= 0.15 else "color: #00E676;"
            styles.loc[i, "Total Capital"] = ("color: #00E676; font-weight: 600;" if ret >= 0 else "color: #EF5350; font-weight: 600;")
            styles.loc[i, "Strategy"] = "font-weight: 600;"
        return styles

    st.dataframe(
        comparison_df.style.apply(_style_comparison, axis=None),
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "\\* **Sharpe** = √252 × mean daily return ÷ std dev of daily returns (risk-free rate 0). "
        "Measures return per unit of day-to-day risk. Higher is better. Realistic range is 0.5 - 2.0 where 2 is excellent. Anything greater than 2 is Very Rare and should be treated with caution.\n\n"
        "\\*\\* **Calmar** = CAGR ÷ Max Drawdown. Measures return per unit of "
        "worst-case loss. Higher is better. Realistic range is 0.5 - 1.0 (Good). Between 1-2 is Very good but very rare.\n\n"
        "\\^ **TASC** = Technical Analysis of Stock Charts. a monthly magazine that has been published since 1982. The 1% per week strategy is inspired by its teachings."
    )

    # ---------- Benchmarks ----------
    st.markdown("#### Buy & Hold Benchmarks")
    bc1, bc2 = st.columns(2)
    bc1.metric(
        f"{bt_ticker} Buy & Hold",
        f"{first.ticker_buy_hold_return*100:+.2f}%",
        delta=f"${first.starting_cash * (1 + first.ticker_buy_hold_return):,.0f}",
        delta_color="normal" if first.ticker_buy_hold_return >= 0 else "inverse",
    )
    bc2.metric(
        "QQQ Buy & Hold",
        f"{first.qqq_buy_hold_return*100:+.2f}%",
        delta=f"${first.starting_cash * (1 + first.qqq_buy_hold_return):,.0f}",
        delta_color="normal" if first.qqq_buy_hold_return >= 0 else "inverse",
    )

    # ---------- Equity curve ----------
    st.markdown("#### Equity Curves")
    import plotly.graph_objects as go
    fig = go.Figure()

    strategy_colors = ["#4DABF7", "#FF6B6B", "#FFD43B", "#B388FF", "#00E676", "#FFA726", "#26C6DA", "#F06292"]
    for i, (name, r) in enumerate(results.items()):
        color = strategy_colors[i % len(strategy_colors)]
        fig.add_trace(go.Scatter(x=r.equity_curve.index, y=r.equity_curve, name=name, line=dict(color=color, width=2.5)))

    fig.add_trace(go.Scatter(
        x=first.benchmark_ticker.index, y=first.benchmark_ticker,
        name=f"{bt_ticker} Buy & Hold", line=dict(color="#9AA0A6", width=1.5, dash="dot"),
    ))

    fig.update_layout(
        height=440, template="plotly_dark", hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis_title="Portfolio Value ($)", margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig, width="stretch")

    # ---------- 15% Swing Analysis ----------
    st.markdown("#### 15% Swing Analysis")
    st.caption(
        "Peak-to-trough and trough-to-peak moves of at least the threshold "
        "below. Shows how often large swings occur and how much time "
        "separates them."
    )

    from swing_analysis import find_swings
    tqqq_series = prices.loc[prices.index >= first.start_date, "close"]

    _thr_col1, _thr_col2 = st.columns([1, 4])
    with _thr_col1:
        threshold_pct = st.number_input(
            "Swing threshold (%)",
            min_value=1.0, max_value=100.0, value=15.0, step=1.0, format="%.1f",
            key="swing_threshold_pct",
        )
    swings = find_swings(tqqq_series, threshold=threshold_pct / 100.0)

    if swings.empty:
        st.info("No 15% moves found in this window.")
    else:
        ups = swings[swings["direction"] == "UP"]
        downs = swings[swings["direction"] == "DOWN"]

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Up moves ≥15%", f"{len(ups)}")
        s2.metric("Down moves ≥15%", f"{len(downs)}")

        if len(ups) > 1:
            _avg_up = ups["days_since_prior"].dropna().mean()
            s3.metric("Avg gap between up moves", f"{_avg_up:.0f} days")
        else:
            s3.metric("Avg gap between up moves", "—")

        if len(downs) > 1:
            _avg_dn = downs["days_since_prior"].dropna().mean()
            s4.metric("Avg gap between down moves", f"{_avg_dn:.0f} days")
        else:
            s4.metric("Avg gap between down moves", "—")

        display = swings.copy()
        display["date"] = display["date"].dt.strftime("%Y-%m-%d")
        display["from_date"] = display["from_date"].dt.strftime("%Y-%m-%d")
        display["direction"] = display["direction"].map(lambda d: "🟢 UP" if d == "UP" else "🔴 DOWN")
        display["from_price"] = display["from_price"].map(lambda v: f"${v:,.2f}")
        display["to_price"] = display["to_price"].map(lambda v: f"${v:,.2f}")
        display["move_pct"] = display["move_pct"].map(lambda v: f"{v*100:+.2f}%")
        display["days_since_prior"] = display["days_since_prior"].map(lambda v: "—" if pd.isna(v) else f"{int(v)}")
        display = display.rename(columns={
            "date": "Date", "direction": "Direction", "from_date": "From Date",
            "from_price": "From $", "to_price": "To $", "move_pct": "Move",
            "days_since_prior": "Days since prior",
        })
        st.dataframe(display, width="stretch", hide_index=True)

        import plotly.graph_objects as go
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=tqqq_series.index, y=tqqq_series, name=f"{bt_ticker} Price", line=dict(color="#4DABF7", width=2)))

        ups_dates = [pd.Timestamp(d) for d in swings.loc[swings["direction"] == "UP", "date"]]
        ups_y = [float(tqqq_series.loc[d]) for d in ups_dates if d in tqqq_series.index]
        downs_dates = [pd.Timestamp(d) for d in swings.loc[swings["direction"] == "DOWN", "date"]]
        downs_y = [float(tqqq_series.loc[d]) for d in downs_dates if d in tqqq_series.index]

        fig2.add_trace(go.Scatter(x=ups_dates, y=ups_y, mode="markers", name=f"Up ≥{threshold_pct}%",
                                  marker=dict(color="rgba(0, 230, 118, 0.4)", size=8, symbol="circle")))
        fig2.add_trace(go.Scatter(x=downs_dates, y=downs_y, mode="markers", name=f"Down ≥{threshold_pct}%",
                                  marker=dict(color="rgba(239, 83, 80, 0.4)", size=8, symbol="circle")))

        swing_res = None
        for name, r in results.items():
            if "Swing" in name and "since last exit" in name:
                swing_res = r
                break

        if swing_res and not swing_res.trades.empty:
            buy_dates = swing_res.trades["entry_date"]
            buy_prices = [float(tqqq_series.loc[d]) for d in buy_dates if d in tqqq_series.index]
            sell_dates = swing_res.trades["exit_date"]
            sell_prices = [float(tqqq_series.loc[d]) for d in sell_dates if d in tqqq_series.index]

            fig2.add_trace(go.Scatter(
                x=buy_dates, y=buy_prices, mode="markers", name="BUY Trade",
                marker=dict(color="#00E676", size=14, symbol="triangle-up", line=dict(width=2, color="white")),
            ))
            fig2.add_trace(go.Scatter(
                x=sell_dates, y=sell_prices, mode="markers", name="SELL Trade",
                marker=dict(color="#EF5350", size=14, symbol="triangle-down", line=dict(width=2, color="white")),
            ))

        fig2.update_layout(
            height=440, template="plotly_dark", hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            yaxis_title=f"{bt_ticker} Price ($)", margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig2, width="stretch")

    # ---------- Trade logs ----------
    for name, r in results.items():
        _display = name
        if "Swing" in name and "Regime-Aware" not in name:
            _parts = name.split(" - ", 1)
            _suffix = _parts[1] if len(_parts) == 2 else ""
            _display = f"Swing {swing_pct:.0f}% - {_suffix}".rstrip(" -")

        with st.expander(f"📋 {_display} — {r.num_trades} trades"):
            if r.trades.empty:
                st.caption("No trades in this window.")
                continue
            display = r.trades.copy()
            display["entry_date"] = pd.to_datetime(display["entry_date"]).dt.strftime("%Y-%m-%d")
            display["exit_date"] = pd.to_datetime(display["exit_date"]).dt.strftime("%Y-%m-%d")
            display["entry_price"] = display["entry_price"].map(lambda v: f"${v:,.2f}")
            display["exit_price"] = display["exit_price"].map(lambda v: f"${v:,.2f}")
            display["shares"] = display["shares"].map(lambda v: f"{v:,.2f}".rstrip("0").rstrip("."))
            display["pnl"] = display["pnl"].map(lambda v: f"${v:+,.2f}")
            display["return_pct"] = display["return_pct"].map(lambda v: f"{v*100:+.2f}%")
            display = display.rename(columns={
                "entry_date": "Entry", "exit_date": "Exit",
                "entry_price": "Entry $", "exit_price": "Exit $",
                "shares": "Shares", "pnl": "P&L",
                "return_pct": "Return", "days_held": "Days",
            })
            st.dataframe(display, width="stretch", hide_index=True)

    st.caption(
        "Backtest is hypothetical. Past performance does not guarantee future "
        "results. No transaction costs, slippage, or taxes are modeled."
    )


def page_backtest() -> None:
    render_backtest()