# trendlyne_client.py
# Client for fetching stock quotes from Trendlyne US website using Playwright
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


def _load_dotenv_if_present() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# Seed known ticker -> Trendlyne US URLs to skip lookup roundtrips
KNOWN_TRENDLYNE_URLS: dict[str, str] = {
    "MSFT": "https://us.trendlyne.com/us/equity/1554053/MSFT/microsoft-corporation/",
}


@dataclass
class TrendlyneQuote:
    ticker: str
    url: str
    value_price: Optional[float] = None      # Consensus Target / Value Price
    current_price: Optional[float] = None
    momentum_score: Optional[float] = None   # e.g., 54.2 / 100
    recommendation: Optional[str] = None     # e.g., "STRONG BUY"
    pe_check: Optional[str] = None           # e.g., "Undervalued"
    source: str = "unavailable"
    error: Optional[str] = None


def _parse_float(val: str) -> Optional[float]:
    try:
        return float(val.replace(",", "").replace("$", "").strip())
    except (ValueError, AttributeError):
        return None

def compute_pe_check_fair_value(
    current_price: float | None,
    pe_check_status: str | None,
    pe_check_pct: float | None,
) -> float | None:
    if current_price is None or current_price <= 0 or pe_check_pct is None:
        return None
    status = (pe_check_status or "").strip().lower()
    frac = pe_check_pct / 100.0
    if "undervalued" in status:
        denom = 1.0 - frac
        return (current_price / denom) if denom > 0.05 else None
    if "overvalued" in status:
        return current_price / (1.0 + frac)
    return None

def _parse_trendlyne_text(text: str, ticker: str, url: str) -> TrendlyneQuote:
    q = TrendlyneQuote(ticker=ticker.upper(), url=url, source="live_playwright")

    # 1. Consensus Recommendation (e.g., "STRONG BUY")
    m_rec = re.search(
        r"CONSENSUS\s+RECOMMENDATION[\s\S]{0,180}?\b(STRONG\s+BUY|STRONG\s+SELL|BUY|HOLD|SELL)\b",
        text,
        re.IGNORECASE,
    )
    if m_rec:
        q.recommendation = re.sub(r"\s+", " ", m_rec.group(1)).upper()

    # 2. Momentum Score (handles newlines/whitespace between score, "/", and "100")
    m_mom = re.search(
        r"Momentum\s+Score[\s\S]{0,120}?([0-9]+(?:\.[0-9]+)?)\s*(?:/\s*)?100",
        text,
        re.IGNORECASE,
    )
    if m_mom:
        q.momentum_score = _parse_float(m_mom.group(1))

    # 3. PE Valuation Check: capture both Spot ("Right Now") and 1-Year Forward
    spot_status = spot_pct = fwd_status = fwd_pct = None
    m_spot = re.search(
        r"Right\s+Now[\s\S]{0,120}?\b(Undervalued|Overvalued|Fairly\s+Valued)\b\s*([0-9]+(?:\.[0-9]+)?)%?",
        text,
        re.IGNORECASE,
    )
    if m_spot:
        spot_status = m_spot.group(1).title()
        spot_pct = _parse_float(m_spot.group(2))

    m_fwd = re.search(
        r"1\s+Year\s+Forward[\s\S]{0,120}?\b(Undervalued|Overvalued|Fairly\s+Valued)\b\s*([0-9]+(?:\.[0-9]+)?)%?",
        text,
        re.IGNORECASE,
    )
    if m_fwd:
        fwd_status = m_fwd.group(1).title()
        fwd_pct = _parse_float(m_fwd.group(2))

    if fwd_status:
        q.pe_check = f"1Y Fwd {fwd_status} {fwd_pct:.1f}%" if fwd_pct is not None else f"1Y Fwd {fwd_status}"
    elif spot_status:
        q.pe_check = f"{spot_status} {spot_pct:.1f}%" if spot_pct is not None else spot_status

    # Prefer 1Y Forward PE check for implied value price; fall back to spot PE check
    px_ref = q.current_price
    if q.value_price is None and px_ref:
        if fwd_status and fwd_pct is not None:
            q.value_price = compute_pe_check_fair_value(px_ref, fwd_status, fwd_pct)
        elif spot_status and spot_pct is not None:
            q.value_price = compute_pe_check_fair_value(px_ref, spot_status, spot_pct)

    # 4. Analyst Target / Value Price (only if unlocked; free tier shows "Please SUBSCRIBE")
    target_patterns = [
        r"(?:stock\s+price\s+prediction|target\s+price|consensus\s+target)\s*(?:of|:)?\s*(?:US\$|\$)\s*([0-9,]+(?:\.[0-9]{1,2})?)",
        r"\"target_price\"\s*:\s*\"?([0-9]+(?:\.[0-9]+)?)\"?",
    ]
    for pat in target_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            q.value_price = _parse_float(m.group(1))
            if q.value_price is not None:
                break

    return q


def _resolve_trendlyne_url(page, ticker: str, timeout_ms: int) -> Optional[str]:
    if ticker in KNOWN_TRENDLYNE_URLS:
        return KNOWN_TRENDLYNE_URLS[ticker]
    # Fallback: hit Trendlyne search page and grab first matching US equity link
    search_url = f"https://us.trendlyne.com/us/equity/search/?q={ticker}"
    page.goto(search_url, wait_until="domcontentloaded", timeout=timeout_ms)
    page.wait_for_timeout(1500)
    link = page.locator(f"a[href*='/us/equity/'][href*='/{ticker}/']").first
    if link.count() > 0:
        href = link.get_attribute("href")
        if href:
            return href if href.startswith("http") else f"https://us.trendlyne.com{href}"
    return None


def fetch_trendlyne_quote(
    ticker: str,
    direct_url: Optional[str] = None,
    timeout_ms: int = 25000,
) -> TrendlyneQuote:
    _load_dotenv_if_present()
    sym = ticker.strip().upper()
    url = direct_url or KNOWN_TRENDLYNE_URLS.get(sym, f"https://us.trendlyne.com/us/equity/search/?q={sym}")

    if sync_playwright is None:
        return TrendlyneQuote(ticker=sym, url=url, source="error", error="Playwright not installed")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                )
            )
            page = context.new_page()

            target_url = direct_url or _resolve_trendlyne_url(page, sym, timeout_ms)
            if not target_url:
                browser.close()
                return TrendlyneQuote(ticker=sym, url=url, source="error", error=f"Could not resolve Trendlyne URL for {sym}")

            page.goto(target_url, wait_until="domcontentloaded", timeout=timeout_ms)
            resp = page.goto(target_url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(3500)
            body_text = page.inner_text("body")
            print(f"[TL-DBG] sym={sym} status={resp.status if resp else None} "
                f"url={page.url} title={page.title()!r} text_len={len(body_text)} "
                f"has_mom={'Momentum Score' in body_text} has_sub={'Please SUBSCRIBE' in body_text}")
            page.wait_for_timeout(2000)
            body_text = page.inner_text("body")
            parsed = _parse_trendlyne_text(body_text, sym, target_url)
            browser.close()
            return parsed
    except Exception as exc:
        return TrendlyneQuote(ticker=sym, url=url, source="error", error=str(exc))