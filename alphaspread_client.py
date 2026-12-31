# alphaspread_client.py
# Client for fetching Alpha Spread quotes using Playwright
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from playwright.sync_api import sync_playwright


@dataclass
class AlphaSpreadQuote:
    ticker: str
    url: str
    value_price: Optional[float] = None
    method_note: Optional[str] = None
    status_label: Optional[str] = None
    updated_label: Optional[str] = None
    source: str = "live_playwright"
    error: Optional[str] = None


SUPPORTED_EXCHANGES = ("nyse", "nasdaq", "amex", "otc", "pnk", "bats", "ice", "bse", "nse")

KNOWN_ALPHASPREAD_URLS: dict[str, str] = {
    "MSFT": "https://www.alphaspread.com/security/nasdaq/msft/summary",
    "AAPL": "https://www.alphaspread.com/security/nasdaq/aapl/summary",
    "TSM": "https://www.alphaspread.com/security/nyse/tsm/summary",
}


def _normalize_exchange(exchange: str | None, ticker: str = "") -> str | None:
    sym = (ticker or "").strip().upper()
    if sym.endswith(".BO"):
        return "bse"
    if sym.endswith(".NS"):
        return "nse"

    if not exchange:
        return None
    ex = exchange.strip().lower()
    mapping = {
        "nys": "nyse",
        "nyse": "nyse",
        "nms": "nasdaq",
        "ngs": "nasdaq",
        "ngm": "nasdaq",
        "nasdaq": "nasdaq",
        "ase": "amex",
        "amex": "amex",
        "nyse mkt": "amex",
        "nyse american": "amex",
        "otc": "otc",
        "otcmkts": "otc",
        "otcqx": "otc",
        "otcqb": "otc",
        "pink": "pnk",
        "pnk": "pnk",
        "bats": "bats",
        "cboe": "bats",
        "ice": "ice",
        "bse": "bse",
        "bom": "bse",
        "nse": "nse",
    }
    if ex in mapping:
        return mapping[ex]
    for prefix in SUPPORTED_EXCHANGES:
        if prefix in ex:
            return prefix
    return None


def alphaspread_candidate_urls(
    ticker: str,
    exchange: str | None = None,
    resolved_urls: dict[str, str] | None = None,
) -> list[str]:
    sym = ticker.strip().upper()
    slug = sym.removesuffix(".BO").removesuffix(".NS").lower().replace(".", "-")
    urls: list[str] = []

    if resolved_urls and sym in resolved_urls:
        urls.append(resolved_urls[sym])

    known = KNOWN_ALPHASPREAD_URLS.get(sym)
    if known and known not in urls:
        urls.append(known)

    primary = _normalize_exchange(exchange, sym)
    fallbacks_by_primary: dict[str, tuple[str, ...]] = {
        "otc": ("pnk", "nyse", "nasdaq"),
        "pnk": ("otc", "nyse", "nasdaq"),
        "bats": ("nasdaq", "nyse", "amex"),
        "ice": ("nyse", "nasdaq"),
        "bse": ("nse",),
        "nse": ("bse",),
        "nyse": ("nasdaq", "amex", "otc"),
        "nasdaq": ("nyse", "amex", "otc"),
        "amex": ("nyse", "nasdaq"),
    }

    ordered: list[str] = []
    if primary:
        ordered.append(primary)
        for fb in fallbacks_by_primary.get(primary, ()):
            if fb not in ordered:
                ordered.append(fb)
    else:
        ordered.extend(("nyse", "nasdaq", "amex", "otc", "bse", "nse"))

    for ex in ordered:
        candidate = f"https://www.alphaspread.com/security/{ex}/{slug}/summary"
        if candidate not in urls:
            urls.append(candidate)

    return urls


def _parse_money(text: str) -> Optional[float]:
    m = re.search(r"\$\s*([0-9,]+(?:\.[0-9]{1,2})?)", text)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _parse_alphaspread_text(text: str, ticker: str, url: str) -> AlphaSpreadQuote:
    q = AlphaSpreadQuote(ticker=ticker.upper(), url=url, source="live_playwright")

    # Intrinsic Value dollar figure (e.g., "MSFT Intrinsic Value\n$479.61")
    m_val = re.search(
        rf"{re.escape(ticker.upper())}\s+Intrinsic\s+Value[\s\S]{{0,120}}?\$\s*([0-9,]+(?:\.[0-9]{{1,2}})?)",
        text,
        re.IGNORECASE,
    )
    if m_val:
        q.value_price = float(m_val.group(1).replace(",", ""))
    else:
        m_prose = re.search(
            r"Base\s+Case\s+is\s+([0-9,]+(?:\.[0-9]{1,2})?)\s*usd",
            text,
            re.IGNORECASE,
        )
        if m_prose:
            q.value_price = float(m_prose.group(1).replace(",", ""))
        else:
            m_generic = re.search(
                r"Intrinsic\s+Value[\s\S]{0,160}?\$\s*([0-9,]+(?:\.[0-9]{1,2})?)",
                text,
                re.IGNORECASE,
            )
            if m_generic:
                q.value_price = float(m_generic.group(1).replace(",", ""))

    m_upd = re.search(r"Updated\s+([A-Za-z]{3}\s+\d{1,2},\s+\d{4})", text)
    if m_upd:
        q.updated_label = f"Updated {m_upd.group(1)}"

    m_stat = re.search(
        r"\b(Undervaluation\s+[0-9]+(?:\.[0-9]+)?%|Overvaluation\s+[0-9]+(?:\.[0-9]+)?%)\b",
        text,
        re.IGNORECASE,
    )
    if m_stat:
        q.status_label = m_stat.group(1)

    if re.search(r"DCF\s+method\s+and\s+multiples", text, re.IGNORECASE):
        q.method_note = "Base Case (DCF + Multiples)"
    elif re.search(r"DCF\s+method", text, re.IGNORECASE):
        q.method_note = "Base Case (DCF)"

    if q.value_price is None:
        q.source = "partial"
        q.error = "Could not parse Intrinsic Value (check login/wall or URL)"
    return q


def fetch_alphaspread_quote(
    ticker: str,
    timeout_ms: int = 20000,
    exchange: str = "",
    resolved_urls: dict[str, str] | None = None,
) -> AlphaSpreadQuote:
    sym = ticker.strip().upper()
    candidates = alphaspread_candidate_urls(sym, exchange=exchange, resolved_urls=resolved_urls)
    print(f"[AS] ticker={sym} exchange={exchange!r} urls={candidates}")

    last_url = candidates[0] if candidates else f"https://www.alphaspread.com/search?q={sym}"
    last_quote: Optional[AlphaSpreadQuote] = None

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
                )
            )
            page = context.new_page()

            for url in candidates:
                last_url = url
                resp = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                page.wait_for_timeout(2500)
                status = resp.status if resp is not None else None
                body_text = page.inner_text("body")
                final_url = page.url
                last_url = final_url
                print(
                    f"[AS] GET {url} -> status={status} final_url={final_url} "
                    f"len={len(body_text)} has_iv={'Intrinsic Value' in body_text}"
                )

                if status in (403, 405, 429):
                    browser.close()
                    q = AlphaSpreadQuote(
                        ticker=sym,
                        url=final_url,
                        source="blocked",
                        error=f"Alpha Spread HTTP {status}",
                    )
                    print(f"[AS] parsed {sym}: value={q.value_price} source={q.source} error={q.error}")
                    return q

                if status == 404:
                    print(f"[AS] retry=True status={status} url={final_url}")
                    last_quote = AlphaSpreadQuote(
                        ticker=sym,
                        url=final_url,
                        source="error",
                        error="Alpha Spread HTTP 404",
                    )
                    continue

                quote = _parse_alphaspread_text(body_text, sym, final_url)
                print(
                    f"[AS] parsed {sym}: value={quote.value_price} "
                    f"source={quote.source} error={quote.error}"
                )
                if quote.value_price is not None:
                    browser.close()
                    return quote
                last_quote = quote

            browser.close()
    except Exception as exc:
        print(f"[AS] exception {sym} url={last_url}: {exc}")
        return AlphaSpreadQuote(
            ticker=sym,
            url=last_url,
            source="error",
            error=str(exc)[:160],
        )

    if last_quote is not None:
        return last_quote

    return AlphaSpreadQuote(
        ticker=sym,
        url=last_url,
        source="error",
        error="No Alpha Spread candidate URL succeeded",
    )