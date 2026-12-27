from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from html import unescape
from typing import Any
from urllib.request import Request, urlopen

_EXCHANGE_SLUG = {
    "NMS": "nasdaq",
    "NGM": "nasdaq",
    "NCM": "nasdaq",
    "NASDAQ": "nasdaq",
    "NYQ": "nyse",
    "NYSE": "nyse",
    "ASE": "amex",
    "PCX": "nyse",
    "NSE": "idx",
    "BSE": "idx",
}

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


@dataclass(frozen=True)
class JittaLiveQuote:
    score: float | None
    jitta_price: float | None
    offset_pct: float | None
    is_over: bool
    url: str
    source: str  # "live_html" | "live_playwright" | "manual_session" | "unavailable"
    error: str | None = None


def build_jitta_url(ticker: str, exchange: str = "") -> str:
    sym = ticker.strip().lower()
    if sym.endswith(".ns") or sym.endswith(".bo"):
        base = sym.rsplit(".", 1)[0]
        return f"https://www.jitta.com/stock/nse:{base}"
    slug = _EXCHANGE_SLUG.get((exchange or "").strip().upper(), "nasdaq")
    return f"https://www.jitta.com/stock/{slug}:{sym}"


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None

def compute_jitta_mos_and_verdict(
    current_price: float | None,
    jitta_line_price: float | None,
    jitta_score: float | None = None,
    mos_pct: float = 0.50,
) -> tuple[float | None, str, str, str]:
    """Return (mos_price, verdict, detail, hex_color) for Jitta."""
    if jitta_line_price is None or jitta_line_price <= 0:
        return None, "N/A", "No Jitta Line price", "#94a3b8"

    mos_price = round(jitta_line_price * (1.0 - mos_pct), 2)
    if not current_price or current_price <= 0:
        return mos_price, "N/A", "No current price", "#94a3b8"

    pct_vs_line = ((current_price - jitta_line_price) / jitta_line_price) * 100.0
    score_note = f" · Score {jitta_score:.2f}" if jitta_score is not None else ""

    if current_price <= mos_price:
        return (
            mos_price,
            "BARGAIN BUY",
            f"Below MOS (${mos_price:.2f}) & {abs(pct_vs_line):.1f}% below Line{score_note}",
            "#4ade80",
        )
    if current_price < jitta_line_price:
        return (
            mos_price,
            "WATCH",
            f"Between MOS and Line ({abs(pct_vs_line):.1f}% below Line){score_note}",
            "#fbbf24",
        )
    return (
        mos_price,
        "OVERVALUED",
        f"{abs(pct_vs_line):.1f}% above Jitta Line{score_note}",
        "#f87171",
    )

def compute_jitta_valuation(
    jitta_price: float | None,
    offset_pct: float | None,
    is_over: bool,
    live_price: float | None = None,
) -> dict[str, float | bool | None]:
    p = _to_float(jitta_price)
    pct = _to_float(offset_pct)
    if p is None or p <= 0 or pct is None:
        return {
            "line_price": None,
            "signed_pct": None,
            "live_vs_line_pct": None,
            "live_vs_line_usd": None,
        }

    signed_pct = abs(pct) if is_over else -abs(pct)
    denom = 1.0 + (signed_pct / 100.0)
    if denom <= 0.05:
        return {
            "line_price": None,
            "signed_pct": signed_pct,
            "live_vs_line_pct": None,
            "live_vs_line_usd": None,
        }

    line_price = p / denom
    live = _to_float(live_price)
    live_vs_line_pct = None
    live_vs_line_usd = None
    if live is not None and live > 0:
        live_vs_line_usd = live - line_price
        live_vs_line_pct = (live_vs_line_usd / line_price) * 100.0

    return {
        "line_price": line_price,
        "signed_pct": signed_pct,
        "live_vs_line_pct": live_vs_line_pct,
        "live_vs_line_usd": live_vs_line_usd,
    }


def _parse_jitta_text_or_html(content: str, url: str, source: str) -> JittaLiveQuote | None:
    text = unescape(content)

    # 1. Try JSON-like fields if present in embedded payloads
    score_m = re.search(r'"jittaScore"\s*:\s*([0-9]+(?:\.[0-9]+)?)', text)
    price_m = re.search(r'"(?:latestPrice|price|lastPrice)"\s*:\s*([0-9]+(?:\.[0-9]+)?)', text)
    diff_m = re.search(r'"(?:jittaDiffPct|diffPct|lineDiffPct)"\s*:\s*(-?[0-9]+(?:\.[0-9]+)?)', text)

    # 2. Fallback to visible text patterns (e.g., Playwright inner_text)
    plain = re.sub(r"<[^>]+>", " ", text)
    plain = re.sub(r"\s+", " ", plain)

    score = _to_float(score_m.group(1)) if score_m else None
    if score is None:
        m = re.search(r"\b([0-9](?:\.[0-9]{1,2})?)\s*JITTA SCORE\b", plain, re.I)
        score = _to_float(m.group(1)) if m else None

    jitta_price = _to_float(price_m.group(1)) if price_m else None
    if jitta_price is None:
        m = re.search(r"\bPrice\s*\$([0-9]+(?:\.[0-9]+)?)", plain, re.I)
        jitta_price = _to_float(m.group(1)) if m else None

    offset_pct = None
    is_over = True
    if diff_m:
        diff = _to_float(diff_m.group(1))
        if diff is not None:
            offset_pct = abs(diff)
            is_over = diff >= 0
    else:
        over_m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*%\s*Over\s+Jitta\s+Line", plain, re.I)
        under_m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*%\s*Under\s+Jitta\s+Line", plain, re.I)
        if over_m:
            offset_pct = _to_float(over_m.group(1))
            is_over = True
        elif under_m:
            offset_pct = _to_float(under_m.group(1))
            is_over = False

    if score is None and jitta_price is None and offset_pct is None:
        return None

    return JittaLiveQuote(
        score=score,
        jitta_price=jitta_price,
        offset_pct=offset_pct,
        is_over=is_over,
        url=url,
        source=source,
    )


def _fetch_html_live(url: str, timeout: float = 8.0) -> tuple[str | None, str | None]:
    try:
        req = Request(url, headers=_HEADERS)
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
        return raw, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _fetch_playwright_live(url: str, timeout_ms: int = 12000) -> tuple[str | None, str | None]:
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return None, "playwright not installed"

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(user_agent=_HEADERS["User-Agent"])
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(2500)
            body_text = page.inner_text("body")
            browser.close()
        return body_text, None
    except Exception as exc:
        return None, f"playwright {type(exc).__name__}: {exc}"


def fetch_jitta_live(ticker: str, exchange: str = "", use_playwright_fallback: bool = True) -> JittaLiveQuote:
    """Always hits Jitta live — no disk cache reads or writes."""
    url = build_jitta_url(ticker, exchange)

    html, html_err = _fetch_html_live(url)
    if html:
        parsed = _parse_jitta_text_or_html(html, url, source="live_html")
        if parsed and (parsed.jitta_price is not None or parsed.score is not None):
            return parsed

    if use_playwright_fallback:
        rendered, pw_err = _fetch_playwright_live(url)
        if rendered:
            parsed = _parse_jitta_text_or_html(rendered, url, source="live_playwright")
            if parsed and (parsed.jitta_price is not None or parsed.score is not None):
                return parsed
        err = pw_err or html_err or "Jitta returned no parseable metrics"
    else:
        err = html_err or "Jitta returned no parseable metrics"

    return JittaLiveQuote(
        score=None,
        jitta_price=None,
        offset_pct=None,
        is_over=True,
        url=url,
        source="unavailable",
        error=err,
    )