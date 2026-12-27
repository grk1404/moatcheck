from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from html import unescape
from pathlib import Path
from typing import Any

STATE_PATH = Path(__file__).resolve().parent / "data" / "siq_state.json"


def parse_siq_dcf_assumptions(page_text: str, inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract DCF assumptions from SIQ's rendered text/inputs for ADRs and US tickers."""
    inputs = inputs or {}
    text = " ".join((page_text or "").split())
    assumptions: dict[str, Any] = {}

    # Starting FCF / share: e.g. "Last 12 months ($0.40/share)"
    m_cf0 = re.search(
        r"Last\s+12\s+months\s*\(\s*\$?\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*share\s*\)",
        text,
        re.IGNORECASE,
    )
    if m_cf0:
        assumptions["cf0"] = float(m_cf0.group(1))

    # Implied / assumed growth rate: e.g. "GROWTH THE PRICE ASSUMES 8.8%" or "grows 8.8% a year"
    m_g = re.search(
        r"(?:GROWTH\s+THE\s+PRICE\s+ASSUMES|assumes\s+free\s+cash\s+flow\s+per\s+share\s+grows)\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*%",
        text,
        re.IGNORECASE,
    )
    if m_g:
        assumptions["g"] = float(m_g.group(1))

    # Discount rate: prefer numeric input if captured, else text
    if inputs.get("r") is not None:
        assumptions["r"] = float(inputs["r"])
    else:
        m_r = re.search(r"Discount\s+Rate[^0-9\-]*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE)
        if m_r:
            assumptions["r"] = float(m_r.group(1))

    # Exit multiple: prefer numeric input, else "Default 5.0x" / "5.0 times"
    if inputs.get("exit_mult") is not None:
        assumptions["exit_mult"] = float(inputs["exit_mult"])
    else:
        m_exit = re.search(
            r"(?:Default\s*([0-9]+(?:\.[0-9]+)?)\s*x|price\s+of\s+([0-9]+(?:\.[0-9]+)?)\s*times\s+it\s+after)",
            text,
            re.IGNORECASE,
        )
        if m_exit:
            val = m_exit.group(1) or m_exit.group(2)
            assumptions["exit_mult"] = float(val)

    # Projection period: 5 or 10 years
    m_yrs = re.search(r"\b(5|10)\s*years?\b", text, re.IGNORECASE)
    if m_yrs:
        assumptions["years"] = int(m_yrs.group(1))

    return assumptions

def _solve_implied_fcf_growth(
    current_price: float | None,
    cf0: float | None,
    r_pct: float,
    years: int,
    exit_mult: float,
    low: float = -0.50,
    high: float = 1.00,
    iters: int = 80,
) -> float | None:
    """Solve g such that terminal-multiple DCF(g) == current_price (returns %)."""
    if (
        current_price is None
        or cf0 is None
        or current_price <= 0
        or cf0 <= 0
        or years <= 0
    ):
        return None

    r = r_pct / 100.0
    if r <= -0.99:
        return None

    def dcf_at(g: float) -> float:
        disc = 1.0 + r
        growth = 1.0 + g
        pv_cf = 0.0
        cf_t = cf0
        for t in range(1, years + 1):
            cf_t *= growth
            pv_cf += cf_t / (disc**t)
        pv_term = (exit_mult * cf_t) / (disc**years)
        return pv_cf + pv_term

    f_low = dcf_at(low) - current_price
    f_high = dcf_at(high) - current_price

    # Expand upper bound slightly for ultra-high-multiple / depressed-FCF edge cases
    expand = 0
    while f_high < 0 and expand < 6:
        high *= 1.5
        f_high = dcf_at(high) - current_price
        expand += 1

    if f_low > 0 or f_high < 0:
        return None

    lo, hi = low, high
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if (dcf_at(mid) - current_price) >= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi) * 100.0


def _format_reverse_dcf_note(
    ticker: str,
    current_price: float | None,
    cf0: float | None,
    r_pct: float,
    years: int,
    exit_mult: float,
) -> str:
    implied_g = _solve_implied_fcf_growth(
        current_price=current_price,
        cf0=cf0,
        r_pct=r_pct,
        years=years,
        exit_mult=exit_mult,
    )
    if implied_g is None:
        return (
            f"Reverse DCF: N/A for {ticker} (needs positive current price and starting FCF/share "
            f"at {r_pct:.1f}%/yr over {years}y and {exit_mult:.1f}x exit)."
        )
    return (
        f"To earn {r_pct:.1f}%/yr over (SIQ min required ror) {years}y at a {exit_mult:.1f}x exit multiple, "
        f"{ticker}'s current price implies {implied_g:.1f}%/yr FCF growth."
    )

def compute_siq_mos_and_verdict(
    current_price: float | None,
    siq_value_price: float | None,
    value_score: float | None = None,
    quality_score: float | None = None,
    mos_pct: float = 0.50,
) -> tuple[float | None, str, str, str]:
    """Return (mos_price, verdict, detail, hex_color) for StockInvestorIQ."""
    if siq_value_price is None or siq_value_price <= 0:
        return None, "N/A", "No SIQ Value Price", "#94a3b8"

    mos_price = round(siq_value_price * (1.0 - mos_pct), 2)
    if not current_price or current_price <= 0:
        return mos_price, "N/A", "No current price", "#94a3b8"

    pct_vs_val = ((current_price - siq_value_price) / siq_value_price) * 100.0
    iq_note = ""
    if value_score is not None or quality_score is not None:
        v_str = f"{value_score:.0f}" if value_score is not None else "—"
        q_str = f"{quality_score:.0f}" if quality_score is not None else "—"
        iq_note = f" · IQ {v_str}/{q_str}"

    if current_price <= mos_price:
        return (
            mos_price,
            "BARGAIN BUY",
            f"Below MOS (${mos_price:.2f}) & {abs(pct_vs_val):.1f}% below Value{iq_note}",
            "#4ade80",
        )
    if current_price < siq_value_price:
        return (
            mos_price,
            "WATCH",
            f"Between MOS and Value ({abs(pct_vs_val):.1f}% below Value){iq_note}",
            "#fbbf24",
        )
    return (
        mos_price,
        "OVERVALUED",
        f"{abs(pct_vs_val):.1f}% above SIQ Value{iq_note}",
        "#f87171",
    )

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
    dcf_assumptions: dict[str, Any] | None = None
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


def _extract_playwright_siq_payload(page) -> tuple[str, dict[str, Any]]:
    body_text = page.inner_text("body")
    raw_inputs: dict[str, Any] = {}

    number_inputs = page.locator("input[type='number']")
    count = number_inputs.count()
    values: list[float] = []
    for i in range(count):
        raw = (number_inputs.nth(i).input_value() or "").strip()
        try:
            values.append(float(raw))
        except ValueError:
            continue

    # On the assumptions card, SIQ renders Discount Rate then Exit Multiple as numeric inputs
    if len(values) >= 2:
        raw_inputs["r"] = values[0]
        raw_inputs["exit_mult"] = values[1]

    return body_text, parse_siq_dcf_assumptions(body_text, raw_inputs)


def _fetch_playwright_live(
    url: str,
    timeout_ms: int = 20000,
    state_path: Path = STATE_PATH,
) -> tuple[str | None, dict[str, Any], str | None]:
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except Exception:
        return None, {}, "playwright_not_installed"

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
                return None, {}, "auth_required"

            # Now that the page is hydrated, extract both text and DCF inputs
            body_text, dcf_assumptions = _extract_playwright_siq_payload(page)

            if state_path.exists():
                context.storage_state(path=str(state_path))

            context.close()
            browser.close()
        return body_text, dcf_assumptions, None
    except Exception as exc:
        return None, {}, f"{type(exc).__name__}: {exc}"


def fetch_stockinvestoriq_live(
    ticker: str,
    use_playwright_fallback: bool = True,
    state_path: Path = STATE_PATH,
) -> StockInvestorIQQuote:
    url = build_stockinvestoriq_url(ticker, tab="valuation")

    if use_playwright_fallback:
        body_text, dcf_assumptions, err = _fetch_playwright_live(
            url, state_path=state_path
        )
        if body_text:
            parsed = _parse_siq_text(body_text, url, source="live_playwright")
            if parsed:
                return replace(parsed, dcf_assumptions=dcf_assumptions)
        return StockInvestorIQQuote(
            value_price=None,
            mos_price=None,
            url=url,
            source="unavailable",
            dcf_assumptions=dcf_assumptions,
            error=err or "no_valuation_rendered",
        )

    return StockInvestorIQQuote(
        value_price=None,
        mos_price=None,
        url=url,
        source="unavailable",
        dcf_assumptions=None,
        error="spa_shell_only",
    )