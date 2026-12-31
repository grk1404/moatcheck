# gurufocus_client.py
# Client for fetching GuruFocus stock quotes using Playwright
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


@dataclass
class GuruFocusQuote:
    ticker: str
    url: str
    value_price: Optional[float] = None      # GF Value
    current_price: Optional[float] = None
    gf_score: Optional[int] = None           # e.g., 99 / 100
    status: Optional[str] = None             # e.g., "Modestly Undervalued"
    source: str = "unavailable"              # "live_playwright" | "manual_session" | "error"
    error: Optional[str] = None


def _parse_float(val: str) -> Optional[float]:
    try:
        return float(val.replace(",", "").replace("$", "").strip())
    except (ValueError, AttributeError):
        return None


def _parse_gurufocus_text(text: str, ticker: str, url: str) -> GuruFocusQuote:
    q = GuruFocusQuote(ticker=ticker.upper(), url=url, source="live_playwright")

    # 1. GF Value: e.g. "GF Value is $616.25" or "GF Value: $616.55" or "GF Value $616.55"
    gf_val_patterns = [
        r"GF\s+Value(?:™)?\s*(?:is|:)?\s*\$([0-9,]+(?:\.[0-9]{1,2})?)",
        r"\"gf_value\"\s*:\s*\"?([0-9]+(?:\.[0-9]+)?)\"?",
    ]
    for pat in gf_val_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            q.value_price = _parse_float(m.group(1))
            if q.value_price is not None:
                break

    # 2. Current Share Price
    m_price = re.search(
        r"(?:share price is|Price)\s*\$([0-9,]+(?:\.[0-9]{1,2})?)",
        text,
        re.IGNORECASE,
    )
    if m_price:
        q.current_price = _parse_float(m_price.group(1))

    # 3. GF Score: e.g. "GF Score™ of 99/100" or "99 GF Score"
    m_score = re.search(r"GF\s+Score(?:™)?\s*(?:of|:)?\s*(\d{1,3})\s*/\s*100", text, re.IGNORECASE)
    if not m_score:
        m_score = re.search(r"\b(\d{1,3})\s+GF\s+Score\b", text, re.IGNORECASE)
    if m_score:
        q.gf_score = int(m_score.group(1))

    # 4. Status label
    m_status = re.search(
        r"(Significantly Undervalued|Modestly Undervalued|Fairly Valued|Modestly Overvalued|Significantly Overvalued|Possible Value Trap)",
        text,
        re.IGNORECASE,
    )
    if m_status:
        q.status = m_status.group(1).title()

    return q


def fetch_gurufocus_quote(ticker: str, timeout_ms: int = 25000) -> GuruFocusQuote:
    _load_dotenv_if_present()
    sym = ticker.strip().upper()
    url = f"https://www.gurufocus.com/stock/{sym}/valuation"
    fallback_url = f"https://www.gurufocus.com/term/gf-value/{sym}"

    if sync_playwright is None:
        return GuruFocusQuote(ticker=sym, url=url, source="error", error="Playwright not installed")

    cookie_str = os.getenv("GURUFOCUS_COOKIE", "").strip()

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                )
            )
            if cookie_str:
                cookies = []
                for part in cookie_str.split(";"):
                    if "=" in part:
                        k, v = part.split("=", 1)
                        cookies.append(
                            {
                                "name": k.strip(),
                                "value": v.strip(),
                                "domain": ".gurufocus.com",
                                "path": "/",
                            }
                        )
                if cookies:
                    context.add_cookies(cookies)

            page = context.new_page()
            for target_url in (url, fallback_url):
                page.goto(target_url, wait_until="domcontentloaded", timeout=timeout_ms)
                page.wait_for_timeout(2000)
                body_text = page.inner_text("body")
                html_text = page.content()
                parsed = _parse_gurufocus_text(body_text + "\n" + html_text, sym, target_url)
                if parsed.value_price is not None:
                    browser.close()
                    return parsed

            browser.close()
            return GuruFocusQuote(
                ticker=sym,
                url=url,
                source="error",
                error="GF Value not found (may require GURUFOCUS_COOKIE or updated selector)",
            )
    except Exception as exc:
        return GuruFocusQuote(ticker=sym, url=url, source="error", error=str(exc))