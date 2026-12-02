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


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_institutional_activity(fund_name: str, cik: str) -> dict:
    """Fetches the latest 13F and compares it to the previous quarter."""
    try:
        company = Company(cik)
        filings = company.get_filings(form="13F-HR")
        
        if not filings or len(filings) == 0:
            return {"error": f"No 13F-HR filings found for {fund_name}."}

        latest_filing = filings.latest()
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
        all_new_buys = []
        all_exits = []
        errors = []

        progress_bar = st.progress(0, text="Fetching latest 13F filings...")
        total_funds = len(FAMOUS_FUNDS)

        for i, (fund_name, cik) in enumerate(FAMOUS_FUNDS.items()):
            progress_bar.progress((i + 1) / total_funds, text=f"Fetching {fund_name}...")
            
            # We reuse the cached fetch function
            data = fetch_institutional_activity(fund_name, cik)
            
            if "error" in data:
                errors.append(f"{fund_name}: {data['error']}")
                continue
                
            # Process New Buys
            for _, row in data["new_buys"].iterrows():
                ticker = row.get("Ticker") or row.get("Issuer")
                if ticker:
                    all_new_buys.append({
                        "Fund": fund_name,
                        "Ticker": ticker,
                        "Company": row.get("Issuer", ""),
                        "Value": float(row.get("Value", 0)) * 1000,
                        "Status": "NEW BUY",
                        "Weight": float(row.get("Value", 0)) / float(data["total_value"]) if data["total_value"] else 0
                    })

            # Process Exits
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

        if errors:
            with st.expander(f"⚠️ {len(errors)} funds could not be loaded"):
                for e in errors:
                    st.write(e)

        # Build DataFrames
        df_buys = pd.DataFrame(all_new_buys)
        df_exits = pd.DataFrame(all_exits)

        if df_buys.empty and df_exits.empty:
            st.warning("No 13F data available for the selected funds.")
            return

        # --- OUTLIER 1: Most Bought Stocks (Consensus) ---
        st.markdown("### 🟢 Top Consensus Buys")
        st.caption("Stocks bought by the most hedge funds this quarter. Multiple funds buying the same ticker is a strong signal.")
        
        if not df_buys.empty:
            consensus_buys = df_buys.groupby(["Ticker", "Company"]).agg(
                Funds_Buying=("Fund", "count"),
                Total_Value_Bought=("Value", "sum"),
                Funds_List=("Fund", lambda x: ", ".join(x))
            ).sort_values(by=["Funds_Buying", "Total_Value_Bought"], ascending=[False, False]).reset_index()

            # Format values for display
            consensus_buys["Total Value"] = consensus_buys["Total_Value_Bought"].apply(
                lambda v: f"${v/1e9:,.2f}B" if v >= 1e9 else f"${v/1e6:,.2f}M"
            )
            
            st.dataframe(
                consensus_buys[["Ticker", "Company", "Funds_Buying", "Total Value", "Funds_List"]].head(20),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No new buys recorded in the latest filings.")

        # --- OUTLIER 2: Biggest Single Buys (Whale Moves) ---
        st.markdown("### 🐋 Largest Single Fund Buys")
        st.caption("The single biggest new positions opened this quarter, regardless of how many funds bought them.")
        
        if not df_buys.empty:
            top_single_buys = df_buys.sort_values(by="Value", ascending=False).head(15)
            top_single_buys["Value"] = top_single_buys["Value"].apply(
                lambda v: f"${v/1e9:,.2f}B" if v >= 1e9 else f"${v/1e6:,.2f}M"
            )
            st.dataframe(
                top_single_buys[["Fund", "Ticker", "Company", "Value"]],
                use_container_width=True,
                hide_index=True
            )

        # --- OUTLIER 3: Major Exits ---
        st.markdown("### 🔴 Major Exits")
        st.caption("Stocks that were completely sold off by multiple funds, or where a single fund dumped a massive position.")
        
        if not df_exits.empty:
            consensus_exits = df_exits.groupby(["Ticker", "Company"]).agg(
                Funds_Exiting=("Fund", "count"),
                Total_Value_Sold=("Value", "sum"),
                Funds_List=("Fund", lambda x: ", ".join(x))
            ).sort_values(by=["Funds_Exiting", "Total_Value_Sold"], ascending=[False, False]).reset_index()

            consensus_exits["Total Value"] = consensus_exits["Total_Value_Sold"].apply(
                lambda v: f"${v/1e9:,.2f}B" if v >= 1e9 else f"${v/1e6:,.2f}M"
            )
            
            st.dataframe(
                consensus_exits[["Ticker", "Company", "Funds_Exiting", "Total Value", "Funds_List"]].head(20),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No full exits recorded in the latest filings.")