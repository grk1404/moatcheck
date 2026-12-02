import pandas as pd
import re

_WARRANT_UNIT_ALLOWLIST = {
    "NWSA", "NWS", "FOX", "FOXA", "LBRDA", "LBRDK", "FWONA", "FWONK",
    "LSXMA", "LSXMK", "SIRI", "TMUS", "VOD", "WBD", "DIS", "CMCSA",
}
_ADR_WORD_RE = re.compile(r"\b(adr|ads)\b", re.IGNORECASE)

_NON_OPERATING_KEYWORDS = (
    "warrant", "warrants", "right", "rights", "unit", "units",
    "depositary share", "depositary shares",
    "depositary receipt", "depositary receipts",
    "american depositary", "adr", "ads",
    "preferred stock", "preferred share",
    "fund", "trust", "etf", "etn",
    "acquisition corp", "acquisition corporation", "acquisition company",
    "blank check", "spac", "shell",
    "holding corp", "holding company", "holdings corp", "holdings company",
    "capital corp", "capital corporation", "capital company",
    "partners", "reit", "royalty", "closed end",
)

def _skip_non_operating(ticker, company="", quote_type="", exclude_adr=True):
    t = (ticker or "").strip().upper()
    name = (company or "").strip().lower()
    qt = (quote_type or "").strip().upper()

    if t.endswith((".NS", ".BO")) or t in _WARRANT_UNIT_ALLOWLIST:
        return False
    if qt and qt not in ("EQUITY", ""):
        return True
    bare = t.split(".")[0]
    if len(bare) >= 5 and bare[-1] in ("W", "R", "U"):
        return True
    if any(k in name for k in _NON_OPERATING_KEYWORDS):
        return True
    if exclude_adr and _ADR_WORD_RE.search(name):
        return True
    return False

def main():
    csv_path = "errors_20261125_1535.csv"
    print(f"Loading {csv_path}...")
    
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: Could not find {csv_path}.")
        return

    filtered_tickers = []
    kept_tickers = []

    for _, row in df.iterrows():
        ticker = str(row.get("ticker", ""))
        company = str(row.get("company", ""))
        error = str(row.get("error", ""))
        
        # Skip Yahoo rate limits entirely from the "filter" logic, since they aren't junk
        if "YFRateLimitError" in error or "temporarily unavailable" in error:
            kept_tickers.append((ticker, company, error))
            continue

        if _skip_non_operating(ticker, company, quote_type="", exclude_adr=True):
            filtered_tickers.append((ticker, company, error))
        else:
            kept_tickers.append((ticker, company, error))

    print(f"\n--- Results ---")
    print(f"Total errors: {len(df):,}")
    print(f"Filtered out by new rules: {len(filtered_tickers):,}")
    print(f"Kept (Foreign filers, true 404s, or rate limits): {len(kept_tickers):,}")
    
    print("\n--- Sample of Filtered Out Tickers ---")
    for t, c, e in filtered_tickers[:25]:
        print(f"  [SKIPPED] {t}: {c}")

    print("\n--- Sample of Kept Tickers ---")
    for t, c, e in kept_tickers[:25]:
        print(f"  [KEPT] {t}: {c} -> {e[:60]}")

    pd.DataFrame(filtered_tickers, columns=["ticker", "company", "error"]).to_csv("filtered_out_full.csv", index=False)
    pd.DataFrame(kept_tickers, columns=["ticker", "company", "error"]).to_csv("remaining_errors_full.csv", index=False)

if __name__ == "__main__":
    main()