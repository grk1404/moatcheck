from __future__ import annotations

import math
import re
from dataclasses import dataclass
from html import unescape
from pathlib import Path

STATE_PATH = Path(__file__).resolve().parent / "data" / "siq_state.json"

def compute_siq_dcf_value_price(
    starting_cf_per_share: float,
    growth_rate_pct: float,
    discount_rate_pct: float,
    exit_multiple: float,
    years: int = 10,
) -> float | None:
    if starting_cf_per_share <= 0 or exit_multiple <= 0 or years <= 0:
        return None

    g = growth_rate_pct / 100.0
    r = discount_rate_pct / 100.0
    if r <= -0.99 or (1.0 + g) <= 0:
        return None

    pv_cash_flows = 0.0
    cf_t = starting_cf_per_share
    for t in range(1, years + 1):
        cf_t *= 1.0 + g
        pv_cash_flows += cf_t / ((1.0 + r) ** t)

    terminal_value = exit_multiple * cf_t
    pv_terminal = terminal_value / ((1.0 + r) ** years)

    total = pv_cash_flows + pv_terminal
    return round(total, 2) if math.isfinite(total) else None

@dataclass(frozen=True)
class StockInvestorIQQuote:
    value_price: float | None
    mos_price: float | None
    quality_score: float | None = None
    value_score: float | None = None
    url: str = ""
    source: str = "unavailable"  # "live_playwright" | "manual_session" | "unavailable"
    error: str | None = None


def build_stockinvestoriq_url(ticker: str, tab: str = "valuation") -> str:
    sym = ticker.strip().upper()
    return f"https://app.stockinvestoriq.com/?symbol={sym}&tab={tab}"

def _to_score(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(str(val).strip())
        return num if math.isfinite(num) and 0.0 <= num <= 100.0 else None
    except (TypeError, ValueError):
        return None
    
def _to_float(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(str(val).replace(",", "").replace("$", "").strip())
        return num if math.isfinite(num) and num > 0 else None
    except (TypeError, ValueError):
        return None


def _looks_like_auth_wall(text: str) -> bool:
    lower = text.lower()
    return "create your free account" in lower and "already have an account? sign in" in lower


def _parse_siq_text(text: str, url: str, source: str) -> StockInvestorIQQuote | None:
    plain = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", text)))

    q_m = re.search(r"\bQuality:\s*([0-9]+(?:\.[0-9]+)?)", plain, re.I)
    v_m = re.search(r"\bValue:\s*([0-9]+(?:\.[0-9]+)?)", plain, re.I)

    val_m = re.search(
        r"(?:Value Price|Intrinsic Value|Fair Value)[^$0-9]{0,25}\$?\s*([0-9,]+(?:\.[0-9]{1,2})?)",
        plain,
        re.I,
    )
    mos_m = re.search(
        r"(?:MOS|Margin of Safety)[^$0-9]{0,25}\$?\s*([0-9,]+(?:\.[0-9]{1,2})?)",
        plain,
        re.I,
    )

    quality_score = _to_score(q_m.group(1)) if q_m else None
    value_score = _to_score(v_m.group(1)) if v_m else None
    value_price = _to_float(val_m.group(1)) if val_m else None
    mos_price = _to_float(mos_m.group(1)) if mos_m else None

    if all(x is None for x in (quality_score, value_score, value_price, mos_price)):
        return None

    return StockInvestorIQQuote(
        value_price=value_price,
        mos_price=mos_price,
        quality_score=quality_score,
        value_score=value_score,
        url=url,
        source=source,
    )


def _fetch_playwright_live(
    url: str,
    timeout_ms: int = 20000,
    state_path: Path = STATE_PATH,
) -> tuple[str | None, str | None]:
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except Exception:
        return None, "playwright_not_installed"

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = (
                browser.new_context(storage_state=str(state_path))
                if state_path.exists()
                else browser.new_context()
            )
            page = context.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            try:
                page.wait_for_load_state("networkidle", timeout=8000)
            except Exception:
                pass

            body_text = ""
            for _ in range(6):
                page.wait_for_timeout(1000)
                body_text = page.inner_text("body")
                if "Quality:" in body_text or "Value:" in body_text:
                    break

            if _looks_like_auth_wall(body_text):
                context.close()
                browser.close()
                return None, "auth_required"

            if state_path.exists():
                context.storage_state(path=str(state_path))

            context.close()
            browser.close()
        return body_text, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def fetch_stockinvestoriq_live(
    ticker: str,
    use_playwright_fallback: bool = True,
    state_path: Path = STATE_PATH,
) -> StockInvestorIQQuote:
    url = build_stockinvestoriq_url(ticker, tab="valuation")

    if use_playwright_fallback:
        rendered, err = _fetch_playwright_live(url, state_path=state_path)
        if rendered:
            parsed = _parse_siq_text(rendered, url, source="live_playwright")
            if parsed:
                return parsed
        return StockInvestorIQQuote(
            value_price=None,
            mos_price=None,
            url=url,
            source="unavailable",
            error=err or "no_valuation_rendered",
        )

    return StockInvestorIQQuote(
        value_price=None,
        mos_price=None,
        url=url,
        source="unavailable",
        error="spa_shell_only",
    )