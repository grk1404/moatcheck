# institutions.py
from __future__ import annotations
import streamlit as st
import pandas as pd
from edgar import Company, set_identity
import warnings

warnings.filterwarnings("ignore")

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
            "period": report.report_period,
            "total_value": report.total_value,
            "new_buys": new_buys,
            "additions": additions,
            "reductions": reductions,
            "exits": exits,
            "shares_col": shares_col,
        }
        
    except Exception as e:
        return {"error": str(e)}


def render_institutional_activity():
    st.header("🏛️ Institutional Activity (13F)")
    st.caption("Aggregated view of what major hedge funds and institutions are buying and selling. "
               "Updated quarterly based on the latest SEC 13F filings.")

    st.info("💡 Tip: Loading the full list of funds can take 10-15 seconds the first time. "
            "Results are cached for 24 hours.")

    if st.button("🔄 Load Aggregated Activity", type="primary", use_container_width=True):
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
                    })

        progress_bar.empty()

        consensus_buys, raw_buys, buy_errors = compute_consensus_buys(min_funds=1, top_n=20)
        all_errors.extend(buy_errors)

        if all_errors:
            with st.expander(f"⚠️ {len(all_errors)} funds could not be loaded"):
                for e in all_errors:
                    st.write(e)

        df_exits = pd.DataFrame(all_exits)

        if consensus_buys.empty and df_exits.empty:
            st.warning("No 13F data available for the selected funds.")
            return

        # --- OUTLIER 1: Most Bought Stocks (Consensus) ---
        st.markdown("### 🟢 Top Consensus Buys")
        st.caption("Stocks bought by the most hedge funds this quarter. Multiple funds buying the same ticker is a strong signal.")

        if not consensus_buys.empty:
            disp_consensus = consensus_buys.copy()
            disp_consensus["Total Value"] = disp_consensus["Total_Value_Bought"].apply(
                lambda v: f"${v/1e9:,.2f}B" if v >= 1e9 else f"${v/1e6:,.2f}M"
            )
            st.dataframe(
                disp_consensus[["Ticker", "Company", "Funds_Buying", "Total Value", "Funds_List"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No new buys recorded in the latest filings.")

        # --- OUTLIER 2: Biggest Single Buys (Whale Moves) ---
        st.markdown("### 🐋 Largest Single Fund Buys")
        st.caption("The single biggest new positions opened this quarter, regardless of how many funds bought them.")

        if not raw_buys.empty:
            top_single_buys = raw_buys.sort_values(by="Value", ascending=False).head(15).copy()
            top_single_buys["Value"] = top_single_buys["Value"].apply(
                lambda v: f"${v/1e9:,.2f}B" if v >= 1e9 else f"${v/1e6:,.2f}M"
            )
            st.dataframe(
                top_single_buys[["Fund", "Ticker", "Company", "Value"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No new buys recorded in the latest filings.")

        # --- OUTLIER 3: Major Exits ---
        st.markdown("### 🔴 Major Exits")
        st.caption("Stocks that were completely sold off by multiple funds, or where a single fund dumped a massive position.")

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
            st.dataframe(
                consensus_exits[["Ticker", "Company", "Funds_Exiting", "Total Value", "Funds_List"]].head(20),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No full exits recorded in the latest filings.")