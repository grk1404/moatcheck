# institutions.py
from __future__ import annotations
import streamlit as st
import pandas as pd
from edgar import Company, set_identity
import warnings
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# SEC requires a User-Agent identifying you
set_identity("MoatCheck Research your-email@example.com")

FAMOUS_FUNDS = {
    "Berkshire Hathaway (Buffett)": "0001067983",
    "Bridgewater Associates (Dalio)": "0001350694",
    "Renaissance Technologies": "0001037389",
    "Soros Fund Management": "0001029160",
    "Pershing Square (Ackman)": "0001336528",
    "Baupost Group (Klarman)": "0001061768",
    "Third Point (Loeb)": "0001040273",
    "BlackRock": "0001364742",
    "Vanguard Group": "0000102909",
    "Fidelity (FMR)": "0000315066",
    "State Street": "0000093751",
    "Citadel Advisors": "0001423053",
    "Point72 (Cohen)": "0001603904",
    "Lone Pine Capital": "0001061165",
    "Coatue Management": "0001135730",
    "Tiger Global": "0001167483",
    "Appaloosa (Tepper)": "0001656456",
}

PASSIVE_FUND_PATTERNS = (
    "VANGUARD",
    "BLACKROCK",
    "STATE STREET",
    "ISHARES",
    "DIREXION",
)

def filter_active_13f(df: pd.DataFrame, latest_period: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out = out[out["period_of_report"] == latest_period]
    fund_u = out["fund"].astype(str).str.upper()
    out = out[~fund_u.str.contains("|".join(PASSIVE_FUND_PATTERNS), regex=True, na=False)]
    out = out.sort_values("filing_date").drop_duplicates(
        subset=["fund", "period_of_report", "ticker"], keep="last"
    )
    return out

def build_13f_signals(
    filings: pd.DataFrame,
    latest_period: str,
    portfolio_tickers: set[str],
    min_active_funds: int = 3,
) -> pd.DataFrame:
    """
    Expected columns:
      ticker, fund, period_of_report, filing_date, value_usd, qoq_chg_pct
    """
    active = filter_active_13f(filings, latest_period)
    if active.empty:
        return pd.DataFrame()

    # Keep buyers / increasers only for consensus-buy scoring
    buyers = active[active["qoq_chg_pct"] > 0.05].copy()
    if buyers.empty:
        return pd.DataFrame()

    grouped = (
        buyers.groupby("ticker", as_index=False)
        .agg(
            active_funds=("fund", "nunique"),
            signal_date=("filing_date", "max"),  # PIT availability date
            total_value_usd=("value_usd", "sum"),
            median_qoq_pct=("qoq_chg_pct", "median"),
            funds_list=("fund", lambda s: ", ".join(sorted(set(s)))),
        )
    )

    grouped["in_portfolio"] = grouped["ticker"].isin(portfolio_tickers)
    grouped["signal"] = np.where(
        (grouped["active_funds"] >= min_active_funds) & (grouped["median_qoq_pct"] >= 0.15),
        np.where(grouped["in_portfolio"], "ACT_ADD", "ACT_CANDIDATE"),
        np.where(grouped["active_funds"] >= 2, "WATCH", "IGNORE"),
    )
    return grouped.sort_values(["active_funds", "median_qoq_pct"], ascending=False)

def backtest_13f_signals(
    signals: pd.DataFrame,
    prices: pd.DataFrame,
    benchmark: pd.Series,
    horizons_days: tuple[int, ...] = (21, 63, 126),
) -> pd.DataFrame:
    """
    prices: DataFrame indexed by trading date, columns = ticker (close/adj close)
    benchmark: Series indexed by trading date (e.g., SPY or equal-weight universe)
    """
    rows = []
    idx = prices.index
    for _, r in signals.iterrows():
        t = r["ticker"]
        if t not in prices.columns:
            continue
        # Entry at first trading session strictly AFTER filing_date (no lookahead)
        entry_candidates = idx[idx > pd.Timestamp(r["signal_date"])]
        if len(entry_candidates) == 0:
            continue
        entry_dt = entry_candidates[0]
        entry_pos = idx.get_loc(entry_dt)
        entry_px = prices.iloc[entry_pos][t]
        bench_entry = benchmark.iloc[entry_pos]
        if pd.isna(entry_px) or entry_px <= 0 or pd.isna(bench_entry) or bench_entry <= 0:
            continue

        rec = {
            "ticker": t,
            "signal": r["signal"],
            "active_funds": r["active_funds"],
            "signal_date": r["signal_date"],
            "entry_date": entry_dt,
        }
        for h in horizons_days:
            if entry_pos + h < len(idx):
                exit_px = prices.iloc[entry_pos + h][t]
                bench_exit = benchmark.iloc[entry_pos + h]
                ret = (exit_px / entry_px) - 1.0
                b_ret = (bench_exit / bench_entry) - 1.0
                rec[f"ret_{h}d"] = ret
                rec[f"alpha_{h}d"] = ret - b_ret
        rows.append(rec)
    return pd.DataFrame(rows)

def score_consensus_buys(
    consensus_df: pd.DataFrame,
    portfolio_tickers: set[str] | list[str] | tuple[str, ...] | None = None,
    min_funds_action: int = 3,
    min_value_action: float = 100_000_000.0,
) -> pd.DataFrame:
    """Add Action_Signal, Alert_Flag, and Action_Reason for UI + investment_alerts.py."""
    if consensus_df is None or consensus_df.empty:
        return pd.DataFrame()

    df = consensus_df.copy()
    held = {str(t).strip().upper().replace(".", "-") for t in (portfolio_tickers or []) if str(t).strip()}

    signals: list[str] = []
    flags: list[str] = []
    reasons: list[str] = []

    for _, row in df.iterrows():
        sym = _clean_str(row.get("Ticker")).upper().replace(".", "-")
        funds = int(_clean_float(row.get("Funds_Buying"), 0))
        val = _clean_float(row.get("Total_Value_Bought", row.get("Value")), 0.0)
        in_port = sym in held

        if funds >= min_funds_action and (val >= min_value_action or in_port):
            sig, badge = "ACT", "🟢 ACT"
        elif funds >= 2 or in_port or val >= min_value_action:
            sig, badge = "WATCH", "🟡 WATCH"
        else:
            sig, badge = "LOW", "⚪ INFO"

        parts: list[str] = []
        if funds > 0:
            parts.append(f"{funds} funds")
        if val > 0:
            parts.append(f"${val/1e9:.2f}B" if val >= 1e9 else f"${val/1e6:.1f}M")
        if in_port:
            parts.append("held")

        signals.append(sig)
        flags.append(badge)
        reasons.append(" · ".join(parts) if parts else "13F consensus")

    df["Action_Signal"] = signals
    df["Signal"] = flags
    df["Action_Reason"] = reasons
    return df


def score_insider_activity(
    df_form4: pd.DataFrame,
    portfolio_tickers: set[str] | list[str] | tuple[str, ...] | None = None,
    min_value_action: float = 1_000_000.0,
) -> pd.DataFrame:
    """Score Form 4 rows for UI highlighting and investment_alerts.py dispatch."""
    if df_form4 is None or df_form4.empty:
        return pd.DataFrame()

    df = df_form4.copy()
    held = {str(t).strip().upper().replace(".", "-") for t in (portfolio_tickers or []) if str(t).strip()}

    signals: list[str] = []
    flags: list[str] = []
    reasons: list[str] = []

    for _, row in df.iterrows():
        sym = _clean_str(row.get("Ticker")).upper().replace(".", "-")
        action = _clean_str(row.get("Action")).lower()
        val = _clean_float(row.get("Value_USD", row.get("Total_Value_USD")), 0.0)
        
        if "Plans_10b5_1" in row and "Trades" in row:
          n_trades = int(_clean_float(row.get("Trades"), 0))
          n_plans = int(_clean_float(row.get("Plans_10b5_1"), 0))
          is_10b5_1 = n_trades > 0 and n_plans >= n_trades
        else:
          is_10b5_1 = _clean_str(row.get("Plan_10b5_1")).lower() == "yes"
        
        in_port = sym in held

        if action == "buy" and not is_10b5_1 and (val >= min_value_action or in_port):
            sig, badge = "ACT", "🟢 BUY - Alert Action need"
        elif action == "buy" and is_10b5_1 and in_port:
            sig, badge = "WATCH", "🟡 10b5-1 BUY"
        elif action == "sell" and not is_10b5_1 and val >= min_value_action * 5 and in_port:
            sig, badge = "WATCH", "🟠 SELL - Alert Review"
        elif action == "buy":
            sig, badge = "WATCH", "🟡 BUY"
        else:
            sig, badge = "LOW", "⚪ SELL"

        tag = "10b5-1" if is_10b5_1 else "ad-hoc"
        held_tag = " · held" if in_port else ""
        amt = f"${val/1e6:.2f}M" if val >= 1e6 else f"${val:,.0f}"
        signals.append(sig)
        flags.append(badge)
        reasons.append(f"{row.get('Action', '')} {amt} ({tag}){held_tag}".strip())

    df["Action_Signal"] = signals
    df["Signal"] = flags
    df["Action_Reason"] = reasons
    return df

def compute_13f_net_flow(
    df: pd.DataFrame,
    latest_period: str,
    portfolio_tickers: set[str] | None = None,
    passive_patterns: tuple[str, ...] = PASSIVE_FUND_PATTERNS,
) -> pd.DataFrame:
    """Compute period-locked active-fund 13F net flow (share-adjusted USD + breadth)."""
    if df is None or df.empty:
        return pd.DataFrame()

    portfolio_tickers = portfolio_tickers or set()
    cur = df[df["period_of_report"] == latest_period].copy()
    if cur.empty:
        return pd.DataFrame()

    fund_u = cur["fund"].astype(str).str.upper()
    cur = cur[~fund_u.str.contains("|".join(passive_patterns), regex=True, na=False)]
    cur = cur.sort_values("filing_date").drop_duplicates(
        subset=["fund", "period_of_report", "ticker"], keep="last"
    )
    if cur.empty:
        return pd.DataFrame()

    shares = pd.to_numeric(cur["shares"], errors="coerce").fillna(0.0)
    prev_shares = pd.to_numeric(cur["prev_shares"], errors="coerce").fillna(0.0)
    val = pd.to_numeric(cur["value_usd"], errors="coerce").fillna(0.0)
    prev_val = pd.to_numeric(cur["prev_value_usd"], errors="coerce").fillna(0.0)

    ref_px = np.where(
        prev_shares > 0,
        prev_val / prev_shares,
        np.where(shares > 0, val / shares, 0.0),
    )
    delta_shares = shares - prev_shares
    cur["flow_usd"] = delta_shares * ref_px
    cur["abs_flow_usd"] = cur["flow_usd"].abs()
    cur["dir"] = np.where(
        delta_shares > 0, "ADD", np.where(delta_shares < 0, "TRIM", "FLAT")
    )

    grouped = (
        cur.groupby("ticker", as_index=False)
        .agg(
            signal_date=("filing_date", "max"),
            funds_active=("fund", "nunique"),
            funds_add=("dir", lambda s: int((s == "ADD").sum())),
            funds_trim=("dir", lambda s: int((s == "TRIM").sum())),
            net_flow_usd=("flow_usd", "sum"),
            gross_flow_usd=("abs_flow_usd", "sum"),
            buyers=("fund", lambda s: ", ".join(sorted(set(s[cur.loc[s.index, "dir"] == "ADD"])))),
            trimmers=("fund", lambda s: ", ".join(sorted(set(s[cur.loc[s.index, "dir"] == "TRIM"])))),
        )
    )

    grouped["net_breadth"] = grouped["funds_add"] - grouped["funds_trim"]
    grouped["flow_ratio"] = np.where(
        grouped["gross_flow_usd"] > 0,
        grouped["net_flow_usd"] / grouped["gross_flow_usd"],
        0.0,
    )
    grouped["in_portfolio"] = grouped["ticker"].isin(portfolio_tickers)

    conditions = [
        (grouped["funds_add"] >= 3) & (grouped["net_breadth"] >= 2) & (grouped["flow_ratio"] >= 0.35),
        (grouped["funds_trim"] >= 3) & (grouped["net_breadth"] <= -2) & (grouped["flow_ratio"] <= -0.35),
    ]
    choices = [
        np.where(grouped["in_portfolio"], "13F_FLOW_ADD", "13F_FLOW_IN"),
        "13F_FLOW_OUT",
    ]
    grouped["Flow_Signal"] = np.select(conditions, choices, default="NEUTRAL")

    return grouped.sort_values(["net_breadth", "net_flow_usd"], ascending=False)


def compute_insider_net_flow(
    df_form4: pd.DataFrame,
    portfolio_tickers: set[str] | list[str] | tuple[str, ...] | None = None,
    min_buyers_cluster: int = 2,
    min_outflow_usd: float = 5_000_000.0,
) -> pd.DataFrame:
    """Compute per-ticker Form 4 net flow, ad-hoc buyer breadth, and flow signals."""
    if df_form4 is None or df_form4.empty or not {"Ticker", "Action", "Value_USD"}.issubset(df_form4.columns):
        return pd.DataFrame()

    df = df_form4.copy()
    df["_sym"] = df["Ticker"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
    df["_action"] = df["Action"].astype(str).str.strip().str.capitalize()
    df["_val"] = pd.to_numeric(df["Value_USD"], errors="coerce").fillna(0.0)
    is_10b5_1 = (
        df["Plan_10b5_1"].astype(str).str.strip().str.lower() == "yes"
        if "Plan_10b5_1" in df.columns
        else pd.Series(False, index=df.index)
    )
    df["_adhoc"] = ~is_10b5_1

    piv = df.pivot_table(index="_sym", columns="_action", values="_val", aggfunc="sum", fill_value=0.0)
    buy_usd = piv["Buy"] if "Buy" in piv.columns else pd.Series(0.0, index=piv.index)
    sell_usd = piv["Sell"] if "Sell" in piv.columns else pd.Series(0.0, index=piv.index)

    adhoc_buy_usd = (
        df[(df["_action"] == "Buy") & df["_adhoc"]]
        .groupby("_sym")["_val"]
        .sum()
    )
    adhoc_sell_usd = (
        df[(df["_action"] == "Sell") & df["_adhoc"]]
        .groupby("_sym")["_val"]
        .sum()
    )
    insider_col = "Insider" if "Insider" in df.columns else "_sym"
    adhoc_buyers = (
        df[(df["_action"] == "Buy") & df["_adhoc"]]
        .groupby("_sym")[insider_col]
        .nunique()
    )

    held = {str(t).strip().upper().replace(".", "-") for t in (portfolio_tickers or []) if str(t).strip()}

    out = pd.DataFrame({"Ticker": piv.index})
    out["Buy_USD"] = out["Ticker"].map(buy_usd).fillna(0.0)
    out["Sell_USD"] = out["Ticker"].map(sell_usd).fillna(0.0)
    out["Net_USD"] = out["Buy_USD"] - out["Sell_USD"]
    out["AdHoc_Buy_USD"] = out["Ticker"].map(adhoc_buy_usd).fillna(0.0)
    out["AdHoc_Sell_USD"] = out["Ticker"].map(adhoc_sell_usd).fillna(0.0)
    out["AdHoc_Buyers"] = out["Ticker"].map(adhoc_buyers).fillna(0).astype(int)
    out["In_Portfolio"] = out["Ticker"].isin(held)

    signals: list[str] = []
    reasons: list[str] = []
    for _, r in out.iterrows():
        net_m = r["Net_USD"] / 1e6
        buyers = int(r["AdHoc_Buyers"])
        in_port = bool(r["In_Portfolio"])
        if r["Net_USD"] > 0 and buyers >= min_buyers_cluster:
            sig = "INFLOW_CLUSTER"
            reason = f"+${net_m:.1f}M net · {buyers} ad-hoc buyers" + (" · held" if in_port else "")
        elif r["AdHoc_Buy_USD"] >= 1_000_000 and (r["Net_USD"] > 0 or buyers >= min_buyers_cluster):
            sig = "INFLOW_WATCH"
            reason = f"net ${net_m:+.1f}M · ad-hoc buy ${r['AdHoc_Buy_USD']/1e6:.1f}M" + (" · held" if in_port else "")
        elif r["Net_USD"] <= -min_outflow_usd and (in_port or r["AdHoc_Sell_USD"] >= min_outflow_usd):
            sig = "OUTFLOW_WARN"
            reason = f"-${abs(net_m):.1f}M net · {buyers} ad-hoc buyers" + (" · held" if in_port else "")
        else:
            sig = "NEUTRAL"
            reason = f"net ${net_m:+.1f}M · {buyers} ad-hoc buyers"
        signals.append(sig)
        reasons.append(reason)

    out["Flow_Signal"] = signals
    out["Flow_Reason"] = reasons
    return out.sort_values("Net_USD", ascending=False).reset_index(drop=True)

def collect_actionable_alerts(
    portfolio_tickers: tuple[str, ...] | list[str] | None = None,
    lookback_days: int = 30,
    min_insider_usd: float = 250_000.0,
    min_funds_action: int = 3,
    sec_timeout_seconds: float = 25.0,
) -> dict[str, pd.DataFrame]:
    """Entrypoint for investment_alerts.py: returns actionable 13F & Form 4 rows."""
    tickers = tuple(portfolio_tickers or _load_portfolio_tickers())
    empty = {
        "consensus_act": pd.DataFrame(),
        "insider_act": pd.DataFrame(),
        "flow_in": pd.DataFrame(),
        "flow_out": pd.DataFrame(),
    }

    def _fetch_13f() -> pd.DataFrame:
        consensus, _, _ = compute_consensus_buys(min_funds=2, top_n=25)
        scored_13f = score_consensus_buys(
            consensus, portfolio_tickers=tickers, min_funds_action=min_funds_action
        )
        if scored_13f is None or scored_13f.empty:
            return pd.DataFrame()
        return scored_13f[scored_13f["Action_Signal"] == "ACT"]

    def _fetch_form4() -> pd.DataFrame:
        return fetch_form4_cluster_buys(
            tickers, lookback_days=lookback_days, min_value_usd=min_insider_usd
        )

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="sec_alerts") as pool:
        fut_13f = pool.submit(_fetch_13f)
        fut_f4 = pool.submit(_fetch_form4)

        try:
            act_13f = fut_13f.result(timeout=sec_timeout_seconds)
        except FuturesTimeoutError:
            print(f"[alerts] 13F consensus timed out after {sec_timeout_seconds:.0f}s; skipping.")
            act_13f = pd.DataFrame()
        except Exception as exc:
            print(f"[alerts] 13F consensus error: {type(exc).__name__}: {exc}")
            act_13f = pd.DataFrame()

        try:
            form4 = fut_f4.result(timeout=sec_timeout_seconds)
        except FuturesTimeoutError:
            print(f"[alerts] Form 4 fetch timed out after {sec_timeout_seconds:.0f}s; skipping.")
            form4 = pd.DataFrame()
        except Exception as exc:
            print(f"[alerts] Form 4 fetch error: {type(exc).__name__}: {exc}")
            form4 = pd.DataFrame()

    if form4 is None or form4.empty:
        return {**empty, "consensus_act": act_13f}

    scored_f4 = score_insider_activity(form4, portfolio_tickers=tickers)
    act_f4 = (
        scored_f4[scored_f4["Action_Signal"] == "ACT"]
        if scored_f4 is not None and not scored_f4.empty
        else pd.DataFrame()
    )

    flow_df = compute_insider_net_flow(form4, portfolio_tickers=tickers)
    flow_in = (
        flow_df[flow_df["Flow_Signal"].isin(["INFLOW_CLUSTER", "INFLOW_WATCH"])]
        if flow_df is not None and not flow_df.empty
        else pd.DataFrame()
    )
    flow_out = (
        flow_df[flow_df["Flow_Signal"] == "OUTFLOW_WARN"]
        if flow_df is not None and not flow_df.empty
        else pd.DataFrame()
    )

    return {"consensus_act": act_13f, "insider_act": act_f4,"flow_in": flow_in,"flow_out": flow_out,}

def _clean_str(val) -> str:
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val).strip()


def _clean_float(val, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        num = float(val)
        return default if pd.isna(num) else num
    except (TypeError, ValueError):
        return default

def _value_scale_factor(df: pd.DataFrame, total_value: float) -> float:
    """Return 1000.0 if `Value` looks like $000s, or 1.0 if already in USD/ambiguous."""
    if df is None or df.empty or "Value" not in df.columns:
        return 1.0

    vals = pd.to_numeric(df["Value"], errors="coerce").dropna()
    if vals.empty:
        return 1.0

    col_sum = float(vals.sum())
    if col_sum <= 0:
        return 1.0

    # If total_value is present and orders of magnitude larger than raw Value sum,
    # treat Value as reported in thousands.
    if total_value > 0:
        ratio = total_value / col_sum
        if 500.0 <= ratio <= 2000.0:
            return 1000.0
        # If raw sum is already near or above total_value, Value is likely already USD.
        if ratio < 5.0:
            return 1.0

    # Fallback: SEC 13F infotable Value is normally in $000s, so default to 1.0
    # here only after you confirm your edgartools version's actual units.
    return 1.0

def compute_consensus_buys(
    funds: dict[str, str] | None = None,
    min_funds: int = 2,
    top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Aggregate NEW 13F buys across FAMOUS_FUNDS without Streamlit UI calls."""
    funds = funds or FAMOUS_FUNDS
    all_new_buys: list[dict] = []
    errors: list[str] = []

    for fund_name, cik in funds.items():
        data = fetch_institutional_activity(fund_name, cik)
        if "error" in data:
            errors.append(f"{fund_name}: {data['error']}")
            continue

        new_buys = data.get("new_buys")
        if new_buys is None or getattr(new_buys, "empty", True):
            continue

        total_val = _clean_float(data.get("total_value"), default=0.0)
        period = _clean_str(data.get("period"))
        scale = _value_scale_factor(new_buys, total_val)

        for _, row in new_buys.iterrows():
            ticker = _clean_str(row.get("Ticker")) or _clean_str(row.get("Issuer"))
            company = _clean_str(row.get("Issuer"))
            if not ticker:
                continue

            raw_val = _clean_float(row.get("Value"), default=0.0)
            val_usd = raw_val * scale
            weight = (val_usd / total_val) if total_val > 0 else 0.0

            all_new_buys.append({
                "Fund": fund_name,
                "Ticker": ticker,
                "Company": company,
                "Value": val_usd,
                "Period": period,
                "Weight": weight,
                "FilingDate": _clean_str(data.get("filing_date")),
                "FiledAt": _clean_str(data.get("filed_at")),
            })

    if not all_new_buys:
        return pd.DataFrame(), pd.DataFrame(), errors

    df_buys = pd.DataFrame(all_new_buys)

    # 1. Collapse multiple lots/CUSIPs for the same fund & ticker
    per_fund = (
        df_buys.groupby(["Fund", "Ticker"], as_index=False)
        .agg(
            Company=("Company", "first"),
            Value=("Value", "sum"),
            Period=("Period", lambda s: ",".join(sorted({p for p in s if p}))),
            Weight=("Weight", "sum"),
            FilingDate=("FilingDate", lambda s: ",".join(sorted({d for d in s if d}))),
            FiledAt=("FiledAt", lambda s: max((t for t in s if t), default="")),
        )
    )

    # 2. Aggregate across unique funds for consensus breadth
    consensus = (
        per_fund.groupby(["Ticker", "Company"], as_index=False)
        .agg(
            Funds_Buying=("Fund", "nunique"),
            Total_Value_Bought=("Value", "sum"),
            Periods=("Period", lambda s: ",".join(sorted({p for p in s if p}))),
            Funds_List=("Fund", lambda s: ", ".join(sorted({x for x in s if x}))),
            Filing_Dates=("FilingDate", lambda s: ",".join(sorted({d for d in s if d}))),
            Latest_Filed_At=("FiledAt", lambda s: max((t for t in s if t), default="")),
        )
        .sort_values(by=["Funds_Buying", "Total_Value_Bought"], ascending=[False, False])
    )
    consensus = consensus[consensus["Funds_Buying"] >= min_funds].head(top_n).reset_index(drop=True)
    return consensus, per_fund, errors

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_institutional_activity(fund_name: str, cik: str) -> dict:
    """Fetches the latest 13F and compares it to the previous quarter."""
    try:
        company = Company(cik)
        filings = company.get_filings(form="13F-HR")
        
        if not filings or len(filings) == 0:
            return {"error": f"No 13F-HR filings found for {fund_name}."}

        latest_filing = filings.latest()
        filing_date = str(getattr(latest_filing, "filing_date", "") or "")
        filed_at = ""
        for attr in ("acceptance_datetime", "filed_at", "filing_datetime"):
            val = getattr(latest_filing, attr, None)
            if val:
                filed_at = str(val)
                break
        report = latest_filing.obj()
        comparison = report.compare_holdings()
        
        if comparison is None:
            return {"error": "No previous quarter available for comparison."}

        df = comparison.data
        
        # Fix inconsistent column names across edgartools versions
        shares_col = next((c for c in ["Shares", "SharesPrnAmount", "SharesPrnAmt"] if c in df.columns), None)
        prev_shares_col = next((c for c in ["PrevShares", "PrevSharesPrnAmount"] if c in df.columns), None)
        
        # Separate into categories
        new_buys = df[df['Status'] == 'NEW'].sort_values(by='Value', ascending=False)
        additions = df[(df['Status'] == 'INCREASED') & (df['ValueChange'] > 0)].sort_values(by='ValueChange', ascending=False)
        reductions = df[(df['Status'] == 'DECREASED') & (df['ValueChange'] < 0)].sort_values(by='ValueChange', ascending=True)
        exits = df[df['Status'] == 'CLOSED'].sort_values(by='PrevValue', ascending=False)
        
        return {
          "fund": report.management_company_name, 
          "period": str(getattr(report, "report_period", "") or getattr(latest_filing, "report_date", "") or filing_date),
          "filing_date": filing_date or str(getattr(latest_filing, "report_date", "") or ""),
          "total_value": report.total_value, "new_buys": new_buys,
          "additions": additions, "reductions": reductions,
          "exits": exits, "shares_col": shares_col,}
        
    except Exception as e:
        return {"error": str(e)}

def _load_portfolio_tickers() -> list[str]:
    """Resolve user's investment tickers from investments.get_holding_tickers()."""
    from investments import get_holding_tickers
    tickers: list[str] = []

    try:
        from investments import get_holding_tickers

        raw = get_holding_tickers()
        if isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, (list, tuple)) and item:
                    tickers.append(str(item[0]).strip().upper())
                elif isinstance(item, str):
                    tickers.append(item.strip().upper())
    except Exception:
        pass

    if not tickers:
        for key in ("portfolio_tickers", "holdings_tickers", "watchlist_tickers", "alert_tickers"):
            val = st.session_state.get(key)
            if isinstance(val, (list, tuple, set)):
                tickers.extend(str(t).strip().upper() for t in val if str(t).strip())

    seen: set[str] = set()
    cleaned: list[str] = []
    for t in tickers:
        sym = t.replace(".", "-").strip()
        if sym and sym not in seen:
            seen.add(sym)
            cleaned.append(sym)

    return cleaned or ["AAPL", "MSFT", "NVDA", "TSM", "ULTA"]

def _reset_form4_tickers_to_portfolio(default_csv: str) -> None:
    st.session_state["form4_tickers"] = default_csv

def _render_insider_trading_panel() -> None:
    st.markdown("### 🕵️ Insider Trading (Form 4 Open-Market Activity)")
    st.caption(
        "Defaults to all of your investment tickers; edit the box to scan custom tickers "
        "or click Load My Investment Portfolio Tickers to reset, then click Execute."
    )

    portfolio_tickers = _load_portfolio_tickers()
    default_csv = ", ".join(portfolio_tickers)
    st.session_state.setdefault("form4_tickers", default_csv)

    col_t, col_btn, col_d, col_v = st.columns([3, 1.3, 1, 1])
    with col_t:
        raw_tickers = st.text_input(
            f"Tickers ({len(portfolio_tickers)} in portfolio default)",
            key="form4_tickers",
        )
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        st.button(
            "↩️ Load My Investment Portfolio Tickers",
            use_container_width=True,
            key="form4_reset_portfolio",
            on_click=_reset_form4_tickers_to_portfolio,
            args=(default_csv,),
        )
    with col_d:
        lookback_days = st.selectbox("Lookback (days)", [7, 14, 30, 60, 90, 180], index=2, key="form4_days")
    with col_v:
        min_val = st.number_input("Min Value ($)", min_value=0, value=100_000, step=50_000, key="form4_min_usd")

    col_chk, col_help, col_exec = st.columns([2.2, 3.8, 1], vertical_alignment="center")
    with col_chk:
        exclude_10b5_1 = st.checkbox("Exclude 10b5-1 plans (when detectable)", value=True, key="form4_no_10b5_1",
            help="Rule 10b5-1 trades are pre-scheduled in advance; excluding them highlights discretionary filings.",)
    with col_help:
        st.caption("Pre-scheduled trading plans set up ahead of time (lower conviction than ad-hoc trades).")
    with col_exec:
        run_scan = st.button(
            "▶️ Execute",
            type="primary",
            use_container_width=True,
            key="form4_execute_scan",
        )

    tickers = tuple(t.strip().upper() for t in raw_tickers.split(",") if t.strip())
    if not tickers:
        st.info("Enter at least one ticker.")
        return

    st.session_state.setdefault("form4_scan_result", None)
    st.session_state.setdefault("form4_scan_meta", None)

    if run_scan:
        with st.spinner(f"Scanning Form 4 filings for {len(tickers)} tickers..."):
            df_scan = fetch_form4_cluster_buys(
                tickers,
                lookback_days=lookback_days,
                min_value_usd=float(min_val),
            )
        st.session_state["form4_scan_result"] = df_scan
        st.session_state["form4_scan_meta"] = {
            "count": len(tickers),
            "lookback_days": lookback_days,
            "min_val": float(min_val),
        }

    df_buys = st.session_state.get("form4_scan_result")
    if df_buys is None:
        st.info("Select or load tickers, adjust filters if needed, then click **Execute**.")
        return

    if df_buys.empty:
        st.info("No qualifying Form 4 open-market transactions found for that window.")
        return

    filtered = df_buys.copy()

    # Optional Action filter (All / Buy / Sell)
    if "Action" in filtered.columns:
        action_choice = st.radio(
            "Transaction Type",
            options=["All", "Buy", "Sell"],
            horizontal=True,
            key="form4_action_filter",
        )
        if action_choice != "All":
            filtered = filtered[filtered["Action"] == action_choice]

    if exclude_10b5_1 and "Plan_10b5_1" in filtered.columns:
        filtered = filtered[
            filtered["Plan_10b5_1"].astype(str).str.strip().str.lower() != "yes"
        ]

    if filtered.empty:
        st.info("No qualifying Form 4 transactions remain with the current filters.")
        return

    def _color_action(val: str) -> str:
        v = str(val).strip().lower()
        if v == "buy":
            return "color: #22c55e; font-weight: 600;"
        if v == "sell":
            return "color: #ef4444; font-weight: 600;"
        return ""

    # 1. Grouped Totals (Ticker + Action)
    if {"Ticker", "Action", "Value_USD"}.issubset(filtered.columns):
        if "Plan_10b5_1" in filtered.columns:
            summary_df = (
                filtered.assign(_is_10b5_1=filtered["Plan_10b5_1"].astype(str).str.strip().str.lower() == "yes")
                .groupby(["Ticker", "Action"], as_index=False)
                .agg(
                    Trades=("Value_USD", "count"),
                    Total_Shares=("Shares", "sum") if "Shares" in filtered.columns else ("Value_USD", "count"),
                    Total_Value_USD=("Value_USD", "sum"),
                    Plans_10b5_1=("_is_10b5_1", "sum"),
                )
            )
        else:
            summary_df = (
                filtered.groupby(["Ticker", "Action"], as_index=False)
                .agg(
                    Trades=("Value_USD", "count"),
                    Total_Shares=("Shares", "sum") if "Shares" in filtered.columns else ("Value_USD", "count"),
                    Total_Value_USD=("Value_USD", "sum"),
                )
            )

        if "Plans_10b5_1" in summary_df.columns:
            summary_df["Plans_10b5_1"] = summary_df["Plans_10b5_1"].astype(str)

        summary_df["Total Value"] = summary_df["Total_Value_USD"].apply(
          lambda v: f"${v/1e6:,.2f}M" if v >= 1e6 else f"${v:,.0f}")
        summary_df = summary_df.sort_values("Total_Value_USD", ascending=False)

        if "Filed" in filtered.columns:
            filed_dt = pd.to_datetime(filtered["Filed"], errors="coerce")
            date_ranges = (
                filtered.assign(_filed=filed_dt)
                .groupby(["Ticker", "Action"], as_index=False)
                .agg(_min_filed=("_filed", "min"), _max_filed=("_filed", "max"))
            )

            def _fmt_range(row) -> str:
                lo, hi = row["_min_filed"], row["_max_filed"]
                if pd.isna(lo) and pd.isna(hi):
                    return "—"
                if pd.isna(lo):
                    return hi.strftime("%Y-%m-%d")
                if pd.isna(hi) or lo == hi:
                    return lo.strftime("%Y-%m-%d")
                return f"{lo.strftime('%Y-%m-%d')} → {hi.strftime('%Y-%m-%d')}"

            date_ranges["Date Range"] = date_ranges.apply(_fmt_range, axis=1)
            summary_df = summary_df.merge(
                date_ranges[["Ticker", "Action", "Date Range"]],
                on=["Ticker", "Action"],
                how="left",
            )

        st.markdown("**Grouped Totals (Ticker + Action)**")
        if {"Ticker", "Action", "Value_USD"}.issubset(filtered.columns):
          f_adhoc = filtered[
              filtered.get("Plan_10b5_1", pd.Series("No", index=filtered.index))
              .astype(str).str.strip().str.lower() != "yes"
          ]
          piv = (
              filtered.pivot_table(
                  index="Ticker", columns="Action", values="Value_USD",
                  aggfunc="sum", fill_value=0.0,
              )
          )
          buy_usd = piv["Buy"] if "Buy" in piv.columns else 0.0
          sell_usd = piv["Sell"] if "Sell" in piv.columns else 0.0
          net_df = (buy_usd - sell_usd).reset_index(name="Net_USD")
          adhoc_buyers = (
              f_adhoc[f_adhoc["Action"] == "Buy"]
              .groupby("Ticker")["Insider"].nunique()
              .rename("AdHoc_Buyers")
          )
          net_df = net_df.merge(adhoc_buyers, on="Ticker", how="left").fillna({"AdHoc_Buyers": 0})
          net_df["Flow"] = net_df.apply(
              lambda r: f"🟢 +${r['Net_USD']/1e6:.1f}M ({int(r['AdHoc_Buyers'])} buyers)"
              if r["Net_USD"] > 0 and r["AdHoc_Buyers"] >= 2
              else (f"🟡 +${r['Net_USD']/1e6:.1f}M" if r["Net_USD"] > 0 else f"🔴 -${abs(r['Net_USD'])/1e6:.1f}M"),
              axis=1,
          )
          with st.expander("Net Flow & Ad-Hoc Buyer Breadth (Early Inflow/Outflow)", expanded=True):
              flow_view = net_df.sort_values("Net_USD", ascending=False)[["Ticker", "Flow", "AdHoc_Buyers"]].copy()
              flow_view["AdHoc_Buyers"] = flow_view["AdHoc_Buyers"].astype(int).astype(str)
              hdr_style = (
                  "background-color:#2b2f36;color:#e6e9ef;"
                  "padding:8px 12px;border-bottom:1px solid rgba(250,250,250,0.22);"
                  "white-space:nowrap;"
              )
              ths = (
                  f"<th style='text-align:left;{hdr_style}'>Ticker</th>"
                  f"<th style='text-align:left;{hdr_style}'>Flow (Net Flow USD (Buy - Sell))</th>"
                  f"<th style='text-align:center;{hdr_style}'>AdHoc_Buyers</th>"
              )
              rows_html = "".join(
                  "<tr>"
                  f"<td style='text-align:left;padding:6px 12px;border-bottom:1px solid rgba(250,250,250,0.08);'>{r['Ticker']}</td>"
                  f"<td style='text-align:left;padding:6px 12px;border-bottom:1px solid rgba(250,250,250,0.08);'>{r['Flow']}</td>"
                  f"<td style='text-align:center;padding:6px 12px;border-bottom:1px solid rgba(250,250,250,0.08);'>{r['AdHoc_Buyers']}</td>"
                  "</tr>"
                  for _, r in flow_view.iterrows()
              )
              st.markdown(
                  "<div style='width:100%;overflow-x:auto;'>"
                  "<table style='width:100%;border-collapse:collapse;table-layout:fixed;'>"
                  f"<thead><tr>{ths}</tr></thead><tbody>{rows_html}</tbody>"
                  "</table></div>",
                  unsafe_allow_html=True,
              )

        scored_summary = score_insider_activity(
          summary_df.rename(columns={"Total_Value_USD": "Value_USD"}),
          portfolio_tickers=portfolio_tickers,)
        summary_df["Signal"] = scored_summary["Signal"]
        summary_df["Action_Signal"] = scored_summary["Action_Signal"]
        act_groups = int((summary_df["Action_Signal"] == "ACT").sum())
        if act_groups:
            st.success(f"⚡ {act_groups} insider group(s) flagged **ACT** (ad-hoc buy in portfolio or ≥$1M).")
        sum_cols = [c for c in ["Signal", "Ticker", "Action", "Date Range", "Trades", "Total_Shares", "Total Value", "Plans_10b5_1"] if c in summary_df.columns]

        header_labels = {"Ticker": "Ticker", "Action": "Action",
                         "Date Range": "Date Range", "Trades": "Trades",
                         "Total_Shares": "Shares", "Total Value": "Total Value",
                          "Plans_10b5_1": "10b5-1 Plans",}
        center_cols = {"Date Range", "Trades", "Plans_10b5_1"}

        ths = "".join(
            f"<th style='text-align:{'center' if c in center_cols else 'left'};"
            f"background-color:#2b2f36;color:#e6e9ef;"
            f"padding:8px 12px;border-bottom:1px solid rgba(250,250,250,0.18);'>"
            f"{header_labels.get(c, c)}</th>"
            for c in sum_cols
        )

        rows_html = []
        for _, row in summary_df[sum_cols].iterrows():
            tds = []
            for c in sum_cols:
                val = row[c]
                align = "center" if c in center_cols else "left"
                extra = ""
                if c == "Action":
                    low = str(val).strip().lower()
                    if low == "buy":
                        extra = "color:#22c55e;font-weight:600;"
                    elif low == "sell":
                        extra = "color:#ef4444;font-weight:600;"
                if c == "Total_Shares" and pd.notna(val):
                    text = f"{int(val):,}"
                else:
                    text = str(val)
                tds.append(
                    f"<td style='text-align:{align};padding:6px 12px;{extra}"
                    f"border-bottom:1px solid rgba(250,250,250,0.08);'>{text}</td>"
                )
            rows_html.append(f"<tr>{''.join(tds)}</tr>")

        table_html = (
            "<div style='width:100%;overflow-x:auto;margin-bottom:0.75rem;'>"
            "<table style='width:100%;border-collapse:collapse;table-layout:fixed;'>"
            f"<thead><tr>{ths}</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody>"
            "</table></div>"
        )
        st.markdown(table_html, unsafe_allow_html=True)

    # 2. Detail Table (clustered + Group Total applied before styling)
    disp = filtered.copy()
    disp["Value"] = disp["Value_USD"].apply(
        lambda v: f"${v/1e6:,.2f}M" if v >= 1e6 else f"${v:,.0f}"
    )
    cols = [
        c
        for c in [
            "Filed",
            "Ticker",
            "Action",
            "Insider",
            "Role",
            "Shares",
            "Value",
            "Remaining",
            "Pct_Owned",
            "Plan_10b5_1",
        ]
        if c in disp.columns
    ]

    group_view = st.checkbox("Cluster rows by Ticker & Action", value=True, key="form4_cluster_rows")
    if group_view and {"Ticker", "Action", "Value_USD"}.issubset(disp.columns):
        group_totals = disp.groupby(["Ticker", "Action"])["Value_USD"].transform("sum")
        disp = (
            disp.assign(_Group_Total_USD=group_totals)
            .sort_values(
                by=["_Group_Total_USD", "Ticker", "Action", "Filed"],
                ascending=[False, True, True, False],
            )
        )
        disp["Group Total"] = disp["_Group_Total_USD"].apply(
            lambda v: f"${v/1e6:,.2f}M" if v >= 1e6 else f"${v:,.0f}"
        )
        if "Group Total" not in cols:
            insert_at = cols.index("Value") + 1 if "Value" in cols else len(cols)
            cols = cols[:insert_at] + ["Group Total"] + cols[insert_at:]

    styled = disp[cols].style
    disp = score_insider_activity(disp, portfolio_tickers=portfolio_tickers)
    if "Signal" not in cols:
        cols = ["Signal"] + cols
    if "Action" in cols:
        styled = styled.map(_color_action, subset=["Action"])
    styled = styled.set_properties(**{"text-align": "center"})
    st.dataframe(styled, use_container_width=True, hide_index=True)


def render_institutional_activity():
    st.header("🏛️ Institutional Activity (13F)")
    st.caption(
        "Aggregated view of what major hedge funds and institutions are buying and selling. "
        "Updated quarterly based on the latest SEC 13F filings."
    )
    st.info(
        "💡 Tip: Loading the full list of funds can take 10-15 seconds the first time. "
        "Results are cached for 24 hours."
    )

    st.session_state.setdefault("inst_mode", None)
    st.session_state.setdefault("inst_13f_bundle", None)

    btn_13f, btn_insider = st.columns(2)
    with btn_13f:
        if st.button("🔄 Load 13F Activity", type="primary", use_container_width=True):
            st.session_state["inst_mode"] = "13f"
            fetch_institutional_activity.clear()

            all_exits = []
            all_errors = []

            progress_bar = st.progress(0, text="Fetching latest 13F filings...")
            total_funds = len(FAMOUS_FUNDS)

            for i, (fund_name, cik) in enumerate(FAMOUS_FUNDS.items()):
                progress_bar.progress((i + 1) / total_funds, text=f"Fetching {fund_name}...")

                data = fetch_institutional_activity(fund_name, cik)
                if "error" in data:
                    all_errors.append(f"{fund_name}: {data['error']}")
                    continue

                for _, row in data["exits"].iterrows():
                    ticker = row.get("Ticker") or row.get("Issuer")
                    if ticker:
                        all_exits.append({
                            "Fund": fund_name,
                            "Ticker": ticker,
                            "Company": row.get("Issuer", ""),
                            "Value": float(row.get("PrevValue", 0)) * 1000,
                            "Status": "EXIT",
                            "Period": _clean_str(data.get("period")),
                            "FilingDate": _clean_str(data.get("filing_date")),
                            "FiledAt": _clean_str(data.get("filed_at")),
                        })

            progress_bar.empty()

            consensus_buys, raw_buys, buy_errors = compute_consensus_buys(min_funds=1, top_n=20)
            all_errors.extend(buy_errors)

            st.session_state["inst_13f_bundle"] = {
                "consensus_buys": consensus_buys,
                "raw_buys": raw_buys,
                "df_exits": pd.DataFrame(all_exits),
                "all_errors": all_errors,
            }

    with btn_insider:
        if st.button("🕵️ Load Insider Trading", use_container_width=True):
            st.session_state["inst_mode"] = "insider"

    if st.session_state["inst_mode"] == "insider":
        _render_insider_trading_panel()
        return

    bundle = st.session_state.get("inst_13f_bundle")
    if not bundle:
        return

    consensus_buys = bundle["consensus_buys"]
    raw_buys = bundle["raw_buys"]
    df_exits = bundle["df_exits"]
    all_errors = bundle["all_errors"]
    
    def _format_date_span(series: pd.Series) -> str:
      vals = sorted({str(v).strip()[:10] for v in series.dropna() if str(v).strip()})
      if not vals:
          return "—"
      return vals[0] if len(vals) == 1 else f"{vals[0]} → {vals[-1]}"

    if all_errors:
        with st.expander(f"⚠️ {len(all_errors)} funds could not be loaded"):
            for e in all_errors:
                st.write(e)

    if consensus_buys.empty and df_exits.empty:
        st.warning("No 13F data available for the selected funds.")
        return

    # --- OUTLIER 1: Most Bought Stocks (Consensus) ---
    st.markdown("### 🟢 Top Consensus Buys")
    st.caption(
        "Stocks bought by the most hedge funds this quarter. "
        "Multiple funds buying the same ticker is a strong signal."
    )

    if not consensus_buys.empty:
        disp_consensus = consensus_buys.copy()
        disp_consensus["Total Value"] = disp_consensus["Total_Value_Bought"].apply(
            lambda v: f"${v/1e9:,.2f}B" if v >= 1e9 else f"${v/1e6:,.2f}M"
        )
        def _row_date_range(r) -> str:
          raw = str(r.get("Filing_Dates") or r.get("Periods") or "").strip()
          if not raw:
              return "—"
          return _format_date_span(pd.Series([x.strip() for x in raw.split(",") if x.strip()]))

        disp_consensus["Date Range"] = disp_consensus.apply(_row_date_range, axis=1)
        disp_consensus = score_consensus_buys(disp_consensus, portfolio_tickers=_load_portfolio_tickers())
        act_count = int((disp_consensus["Action_Signal"] == "ACT").sum())
        if act_count:
            st.success(f"⚡ {act_count} consensus buy(s) flagged **ACT** — review for allocation/entry.")

        def _style_consensus_row(row):
            sig = row.get("Action_Signal", "")
            if sig == "ACT":
                bg = "background-color: rgba(34, 197, 94, 0.16); color: #dcfce7; font-weight: 600;"
            elif sig == "WATCH":
                bg = "background-color: rgba(234, 179, 8, 0.12);"
            else:
                bg = ""
            return [bg] * len(row)

        styled_consensus = (
            disp_consensus[["Signal", "Ticker", "Company", "Date Range", "Funds_Buying", "Total Value", "Action_Reason", "Funds_List", "Action_Signal"]]
            .style.apply(_style_consensus_row, axis=1)
        )
        st.dataframe(
            styled_consensus,
            use_container_width=True,
            hide_index=True,
            column_config={"Action_Signal": None},
        )
    else:
        st.info("No new buys recorded in the latest filings.")

    # --- OUTLIER 2: Biggest Single Buys (Whale Moves) ---
    st.markdown("### 🐋 Largest Single Fund Buys")
    st.caption(
        "The single biggest new positions opened this quarter, "
        "regardless of how many funds bought them."
    )

    if not raw_buys.empty:
        top_single_buys = raw_buys.sort_values(by="Value", ascending=False).head(15).copy()
        top_single_buys["Value"] = top_single_buys["Value"].apply(
            lambda v: f"${v/1e9:,.2f}B" if v >= 1e9 else f"${v/1e6:,.2f}M"
        )
        filing_s = top_single_buys["FilingDate"] if "FilingDate" in top_single_buys.columns else pd.Series("", index=top_single_buys.index)
        period_s = top_single_buys["Period"] if "Period" in top_single_buys.columns else pd.Series("", index=top_single_buys.index)
        top_single_buys["Filed"] = (filing_s.fillna("").astype(str).str.strip()
            .where(lambda s: s != "", period_s.fillna("").astype(str).str.strip()).str[:10].replace("", "—"))
        st.dataframe(
            top_single_buys[["Filed", "Fund", "Ticker", "Company", "Value"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No new buys recorded in the latest filings.")

    # --- OUTLIER 3: Major Exits ---
    st.markdown("### 🔴 Major Exits")
    st.caption(
        "Stocks that were completely sold off by multiple funds, "
        "or where a single fund dumped a massive position."
    )

    if not df_exits.empty:
        consensus_exits = (
            df_exits.groupby(["Ticker", "Company"], as_index=False)
            .agg(
                Funds_Exiting=("Fund", "count"),
                Total_Value_Sold=("Value", "sum"),
                Funds_List=("Fund", lambda x: ", ".join(sorted(set(x)))),
            )
            .sort_values(by=["Funds_Exiting", "Total_Value_Sold"], ascending=[False, False])
        )
        consensus_exits["Total Value"] = consensus_exits["Total_Value_Sold"].apply(
            lambda v: f"${v/1e9:,.2f}B" if v >= 1e9 else f"${v/1e6:,.2f}M"
        )
        exit_ranges = (
          df_exits.groupby(["Ticker", "Company"], as_index=False)["FilingDate"]
          .agg(lambda s: _format_date_span(s))
          .rename(columns={"FilingDate": "Date Range"})
        )
        consensus_exits = consensus_exits.merge(exit_ranges, on=["Ticker", "Company"], how="left")
        st.dataframe(
            consensus_exits[["Ticker", "Company", "Date Range", "Funds_Exiting", "Total Value", "Funds_List"]].head(20),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No full exits recorded in the latest filings.")

#====================== FORM 4 + 13D/13G INSIDER TRADING ======================
import yfinance as yf

@st.cache_data(ttl=3600 * 24, show_spinner=False)
def _get_shares_outstanding(ticker: str) -> float | None:
    try:
        info = yf.Ticker(ticker).fast_info
        shares = getattr(info, "shares", None)
        return float(shares) if shares and shares > 0 else None
    except Exception:
        return None

@st.cache_data(ttl=3600 * 6, show_spinner=False)
def fetch_form4_cluster_buys(
    tickers: tuple[str, ...],
    lookback_days: int = 30,
    min_value_usd: float = 100_000.0,
) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()

    cutoff = (pd.Timestamp.today().normalize() - pd.Timedelta(days=lookback_days)).date()
    rows = []

    for raw_sym in tickers:
        sym = raw_sym.strip().upper().replace(".", "-")
        if not sym:
            continue

        filings = []
        try:
            raw_filings = Company(sym).get_filings(form="4")
            if raw_filings is not None:
                recent = raw_filings.latest(25) if hasattr(raw_filings, "latest") else raw_filings
                if recent is not None:
                    filings = recent if isinstance(recent, (list, tuple)) else list(recent)
        except Exception:
            continue

        for f in filings:
            if f is None:
                continue
            filed_raw = getattr(f, "filing_date", None)
            filed_dt = pd.to_datetime(filed_raw, errors="coerce")
            if pd.notna(filed_dt) and filed_dt.date() < cutoff:
                continue
            filed_str = filed_dt.strftime("%Y-%m-%d") if pd.notna(filed_dt) else str(filed_raw or "")

            try:
                obj = f.obj()
                if obj is None or not hasattr(obj, "to_dataframe"):
                    continue
                df = obj.to_dataframe()
                if df is None or df.empty:
                    continue
            except Exception:
                continue

            # Optional 10b5-1 detection from Form 4 object if present
            # Replace the old getattr(obj, "rule_10b5_1", False) line with this:
            plan_10b5_1 = False
            try:
                if hasattr(obj, "get_ownership_summary"):
                    summary = obj.get_ownership_summary()
                    if summary is not None and hasattr(summary, "has_10b5_1_plan"):
                        plan_10b5_1 = bool(summary.has_10b5_1_plan)
            except Exception:
                plan_10b5_1 = False
            
            # Filter strictly to open-market purchases ('P')
            if "Code" not in df.columns:
                continue
            codes = df["Code"].astype(str).str.strip().str.upper()
            txns = df[codes.isin(["P", "S"])].copy()
            if txns.empty:
                continue

            for _, r in txns.iterrows():
                shares = pd.to_numeric(r.get("Shares", 0), errors="coerce")
                price = pd.to_numeric(r.get("Price", 0), errors="coerce")
                val = pd.to_numeric(r.get("Value", None), errors="coerce")
                if pd.isna(val) or val <= 0:
                    val = (shares * price) if (pd.notna(shares) and pd.notna(price)) else 0.0
                if pd.isna(val) or val < min_value_usd:
                    continue
                rem_shares = pd.to_numeric(r.get("Remaining Shares", None), errors="coerce")
                shares_out = _get_shares_outstanding(sym)
                pct_owned = (float(rem_shares) / shares_out * 100.0) if (pd.notna(rem_shares) and shares_out) else None
                code = str(r.get("Code", "")).strip().upper()
                rows.append(
                    {
                        "Filed": filed_str,
                        "Trade Date": str(r.get("Date", "")),
                        "Ticker": sym,
                        "Action": "Buy" if code == "P" else "Sell",
                        "Insider": str(r.get("Insider", "")).strip(),
                        "Role": str(r.get("Position", "")).strip(),
                        "Shares": int(shares) if pd.notna(shares) else 0,
                        "Price": float(price) if pd.notna(price) else 0.0,
                        "Value_USD": float(val),
                        "Remaining": int(rem_shares) if pd.notna(rem_shares) else None,
                        "Pct_Owned": f"{pct_owned:.2f}%" if pct_owned is not None else "—",
                        "Plan_10b5_1": "Yes" if plan_10b5_1 else "No",
                        
                    }
                )

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    out = out.sort_values(by=["Filed", "Value_USD"], ascending=[False, False]).reset_index(drop=True)
    return out


@st.cache_data(ttl=43200, show_spinner=False)
def fetch_13dg_filings(
    tickers: tuple[str, ...],
    lookback_days: int = 180,
) -> pd.DataFrame:
    """Fetch recent Schedule 13D / 13G (and /A) filings for a tuple of tickers."""
    from datetime import date, timedelta

    cutoff = date.today() - timedelta(days=lookback_days)
    rows: list[dict] = []
    forms = ["SC 13D", "SC 13D/A", "SC 13G", "SC 13G/A"]

    for sym in sorted({t.strip().upper() for t in tickers if t}):
        filings = []
        try:
            raw_filings = Company(sym).get_filings(form=forms)
            if raw_filings is not None:
                recent = raw_filings.latest(15) if hasattr(raw_filings, "latest") else raw_filings
                if recent is not None:
                    filings = recent if isinstance(recent, (list, tuple)) else list(recent)
        except Exception:
            continue

        for f in filings:
            if f is None:
                continue
            filed = getattr(f, "filing_date", None)
            if filed and filed < cutoff:
                continue
            form_type = _clean_str(getattr(f, "form", ""))
            filer = _clean_str(getattr(f, "company", ""))            

            rows.append({
                "Ticker": sym,
                "Form": form_type,
                "Type": "Activist (13D)" if "13D" in form_type else "Passive 5%+ (13G)",
                "Filer": filer,
                "Percent": _clean_float(pct, default=None) if pct is not None else None,
                "Filed": str(filed or ""),
            })

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values(by="Filed", ascending=False).reset_index(drop=True)