from edgar import _sec_get_text
from bs4 import BeautifulSoup

url = (
    "https://www.sec.gov/Archives/edgar/data/2130357/"
    "000162828026074944/anthropicpbc-424b4.htm"
)

soup = BeautifulSoup(_sec_get_text(url), "html.parser")
tables = soup.find_all("table")

for table_no in [102, 103, 104]:
    table = tables[table_no]

    print("\n" + "=" * 100)
    print(f"TABLE {table_no} — rows: {len(table.find_all('tr'))}")

    for row in table.find_all("tr"):
        cells = [
            " ".join(cell.stripped_strings).replace("\xa0", " ")
            for cell in row.find_all(["th", "td"])
        ]
        if any(c.strip() for c in cells):
            print(" | ".join(cells))