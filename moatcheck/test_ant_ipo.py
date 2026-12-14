
from edgar import fetch_ipo_financials

ant = fetch_ipo_financials("SPCX")

print("\nCOMPANY")
print(ant.entity_name)
print("CIK:", ant.cik)
print("Currency:", ant.currency)
print("Years available:", ant.years_available)

fields = [
    ("Revenue", ant.revenue),
    ("Net Income", ant.net_income),
    ("EPS", ant.eps),
    ("Shares", ant.shares),
    ("Equity", ant.equity),
    ("BVPS", ant.bvps),
    ("Long-term Debt", ant.long_term_debt),
    ("Operating Cash Flow", ant.ocf),
    ("Capex", ant.capex),
    ("Free Cash Flow", ant.fcf),
    ("EBIT", ant.ebit),
    ("Tax Rate", ant.tax_rate),
]

print("\nANNUAL FINANCIALS")

for name, series in fields:
    print(f"\n{name}")
    print(series.to_string())

print("\nSOURCE METADATA")
print(ant.raw)
