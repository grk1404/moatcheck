import csv
import sys
from pathlib import Path
from datetime import date

import pandas as pd

# CHANGE THIS IMPORT to match your project structure.
# If edgar.py is directly importable:
import edgar


INPUT_CSV = Path("failed_55_tickers.csv")
OUTPUT_CSV = Path("edgar_55_diagnostics.csv")

# Set False to avoid triggering split-adjustment logic.
ADJUST_SPLITS = False


def get_tickers(path):
    """Read ticker symbols from the input CSV."""

    df = pd.read_csv(path)

    ticker_col = next(
        (c for c in df.columns if c.lower() == "ticker"),
        None,
    )

    if ticker_col is None:
        raise ValueError("CSV must contain a 'ticker' column.")

    return (
        df[ticker_col]
        .dropna()
        .astype(str)
        .str.strip()
        .str.upper()
        .drop_duplicates()
        .tolist()
    )


def inspect_taxonomy(taxonomy, concepts, form_prefixes):
    """Inspect available standard concepts, forms and units."""

    forms = {}
    concept_report = {}

    for namespace, node in taxonomy.items():
        for unit, entries in (node or {}).get("units", {}).items():
            for entry in entries:
                form = entry.get("form", "Unknown")
                forms[form] = forms.get(form, 0) + 1

    for metric, tags in concepts.items():
        found = []

        for tag in tags:
            node = taxonomy.get(tag)

            if not node:
                continue

            units = node.get("units", {})

            accepted = []
            rejected = []

            for unit, entries in units.items():
                for entry in entries:
                    form = entry.get("form", "")

                    if any(
                        form.startswith(prefix)
                        for prefix in form_prefixes
                    ):
                        accepted.append({
                            "unit": unit,
                            "form": form,
                            "end": entry.get("end"),
                            "start": entry.get("start"),
                            "filed": entry.get("filed"),
                            "fp": entry.get("fp"),
                        })
                    else:
                        rejected.append({
                            "unit": unit,
                            "form": form,
                            "end": entry.get("end"),
                            "filed": entry.get("filed"),
                        })

            found.append({
                "tag": tag,
                "units": list(units.keys()),
                "accepted_form_facts": len(accepted),
                "other_form_facts": len(rejected),
                "accepted_samples": accepted[-3:],
            })

        concept_report[metric] = found

    return forms, concept_report


def diagnose(ticker):
    result = {
        "ticker": ticker,
        "company": "",
        "cik": "",
        "taxonomy": "",
        "available_forms": "",
        "concepts_found": "",
        "concepts_with_accepted_forms": "",
        "revenue_years": "",
        "net_income_years": "",
        "equity_years": "",
        "currency": "",
        "status": "",
        "error": "",
    }

    try:
        # Resolve issuer and load SEC Company Facts.
        cik, company = edgar._resolve_ticker(ticker)
        result["cik"] = cik
        result["company"] = company

        facts = edgar._load_facts(cik, persist=True)
        all_facts = facts.get("facts", {})

        gaap = all_facts.get("us-gaap")
        ifrs = all_facts.get("ifrs-full")

        # Match the taxonomy selection in fetch_edgar().
        if gaap and ifrs and len(ifrs) > len(gaap) * 2:
            gaap = None

        if gaap:
            taxonomy = gaap
            concepts = edgar.CONCEPTS
            prefixes = ("10-K", "20-F", "40-F")
            taxonomy_name = "us-gaap"

        elif ifrs:
            taxonomy = ifrs
            concepts = edgar.IFRS_CONCEPTS
            prefixes = ("20-F", "40-F")
            taxonomy_name = "ifrs-full"

        else:
            result["status"] = "NO_STANDARD_TAXONOMY"
            result["error"] = (
                "Company Facts has neither us-gaap nor ifrs-full."
            )
            result["available_forms"] = ""
            return result

        result["taxonomy"] = taxonomy_name

        forms, concept_report = inspect_taxonomy(
            taxonomy,
            concepts,
            prefixes,
        )

        result["available_forms"] = "; ".join(
            f"{k}:{v}" for k, v in sorted(forms.items())
        )

        found_metrics = []
        accepted_metrics = []

        for metric, tags in concept_report.items():
            if tags:
                found_metrics.append(metric)

            if any(
                item["accepted_form_facts"] > 0
                for item in tags
            ):
                accepted_metrics.append(metric)

        result["concepts_found"] = "; ".join(found_metrics)
        result["concepts_with_accepted_forms"] = "; ".join(
            accepted_metrics
        )

        # Run the actual production extractor.
        # No Yahoo calls are made by this script.
        data = edgar.fetch_edgar(
            ticker,
            persist=True,
            adjust_splits=ADJUST_SPLITS,
        )

        result["revenue_years"] = len(data.revenue)
        result["net_income_years"] = len(data.net_income)
        result["equity_years"] = len(data.equity)
        result["currency"] = data.currency
        result["status"] = "SUCCESS"

    except Exception as exc:
        result["status"] = "ERROR"
        result["error"] = str(exc)[:500]

    return result


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_CSV.resolve()}"
        )

    tickers = get_tickers(INPUT_CSV)

    print(f"\nTesting {len(tickers)} tickers")
    print("EDGAR only — no Yahoo requests\n")

    results = []

    for i, ticker in enumerate(tickers, 1):
        print(f"[{i}/{len(tickers)}] {ticker} ...", end=" ")

        result = diagnose(ticker)
        results.append(result)

        print(result["status"])

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)

    print("\n========== SUMMARY ==========")
    print(df["status"].value_counts().to_string())
    print(f"\nDiagnostic report: {OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()