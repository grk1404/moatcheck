from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from html import unescape
from pathlib import Path
import os
from urllib.parse import urlparse

try:
    import streamlit as st  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    st = None  # type: ignore[assignment]

from typing import Any

STATE_PATH = Path(__file__).resolve().parent / "data" / "siq_state.json"

def parse_siq_dcf_scenarios(page_text: str) -> dict[str, float | None]:
        text = " ".join((page_text or "").split())

        def _grab(pattern: str) -> float | None:
            m = re.search(pattern, text, re.IGNORECASE)
            if not m:
                return None
            try:
                return float(m.group(1).replace(",", ""))
            except ValueError:
                return None

        return {
            "bear": _grab(r"PRESET\s+BEAR[^$0-9]{0,80}\$\s*([0-9,]+(?:\.[0-9]{1,2})?)"),
            "base": _grab(
                r"(?:PRESET\s+BASE[^$0-9]{0,80}|MODEL\s+VALUE\s+WITH\s+THE\s+APP'?S\s+STARTING\s+NUMBERS[^$0-9]{0,80})\$\s*([0-9,]+(?:\.[0-9]{1,2})?)"
            ),
            "bull": _grab(r"PRESET\s+BULL[^$0-9]{0,80}\$\s*([0-9,]+(?:\.[0-9]{1,2})?)"),
        }

def parse_siq_dcf_assumptions(
    page_text: str,
    inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract DCF assumptions from SIQ's rendered text and inputs."""
    inputs = inputs or {}
    text = " ".join((page_text or "").split())
    assumptions: dict[str, Any] = {}

    # 1. Starting FCF / share (prefer active radio/basis if present)
    # Starting per-share metric (FCF or Owner's Earnings)
    cf_patterns = [
        r"Last\s+12\s+months\s*\(\s*\$?\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*share\s*\)",
        r"3-year\s+average\s*\(\s*\$?\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*share\s*\)",
        r"Starting\s+(?:free\s+cash\s+flow|owner'?s\s+earnings)\s+per\s+share[^$0-9]{0,50}\$?\s*([0-9]+(?:\.[0-9]+)?)",
    ]
    for pat in cf_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            assumptions["cf0"] = float(m.group(1))
            break

    # Growth rate: match "GROWTH THE PRICE ASSUMES 31.7%" or "grows 31.7% a year"
    g_patterns = [
        r"GROWTH\s+THE\s+PRICE\s+ASSUMES\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*%",
        r"(?:free\s+cash\s+flow|owner'?s\s+earnings)\s+per\s+share\s+grows\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*%",
        r"Market\s+implied:\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*%",
    ]
    for pat in g_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            assumptions["g"] = float(m.group(1))
            break

    # Exit multiple: match DOM input, "Default 18.6x", or "18.6 times it after"
    if inputs.get("exit_mult") is not None:
        assumptions["exit_mult"] = float(inputs["exit_mult"])
    else:
        m_exit = re.search(
            r"(?:Default\s*([0-9]+(?:\.[0-9]+)?)\s*x|([0-9]+(?:\.[0-9]+)?)\s*times\s+(?:it\s+after|year-10))",
            text,
            re.IGNORECASE,
        )
        if m_exit:
            val = next((g for g in m_exit.groups() if g is not None), None)
            if val is not None:
                assumptions["exit_mult"] = float(val)

    # 5. Projection period (5 or 10 years)
    m_yrs = re.search(
        r"(?:Projection\s+Period|over)\s*(?:a\s+)?(5|10)\s*years?",
        text,
        re.IGNORECASE,
    )
    if m_yrs:
        assumptions["years"] = int(m_yrs.group(1))    

    # Parse DCF scenarios (bear, base, bull) from the page text
    scenarios = parse_siq_dcf_scenarios(page_text)
    assumptions["scenarios"] = scenarios
    assumptions["bear_price"] = scenarios.get("bear")
    assumptions["base_price"] = scenarios.get("base")
    assumptions["bull_price"] = scenarios.get("bull")
    if scenarios.get("base") is not None:
        assumptions["value_price"] = scenarios.get("base")

    return assumptions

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
    bear_price: float | None = None
    base_price: float | None = None
    bull_price: float | None = None
    dcf_mode: str | None = None


def build_stockinvestoriq_url(ticker: str, tab: str = "dcf") -> str:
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
    # Give SIQ's reverse-DCF calculator time to hydrate before reading text/inputs
    try:
        # Wait until Streamlit finishes "Signing in and loading your dashboard..."
        page.wait_for_function(
            """() => {
                const t = document.body ? document.body.innerText : '';
                return t.includes('Standard DCF') || t.includes('Valuation Calculator') || t.includes('Reverse DCF');
            }""",
            timeout=25000,
        )
    except Exception:
        pass
    page.wait_for_timeout(1000)

    for selector in (
        "label:has-text('Standard DCF')",
        "button:has-text('Standard DCF')",
        "[role='radio']:has-text('Standard DCF')",
    ):
        try:
            loc = page.locator(selector).first
            if loc.is_visible(timeout=1500):
                loc.click()
                try:
                    page.wait_for_function(
                        "() => document.body && document.body.innerText.toUpperCase().includes('PRESET BASE')",
                        timeout=10000,
                    )
                except Exception:
                    pass
                page.wait_for_timeout(800)
                break
        except Exception:
            pass    
    body_text = page.inner_text("body")
    
    if st.session_state.get("debug_siq"):
        import re
        matches = re.findall(
            r".{0,60}(?:assumes|discount|exit|earnings|cash flow|years|sign in|log in).{0,60}",
            " ".join(body_text.split()),
            flags=re.IGNORECASE,
        )
        print("[SIQ-TEXT]", matches[:12])

    dom_data = page.evaluate(
        """() => {
            const inputs = [];
            for (const el of document.querySelectorAll("input, [role='spinbutton']")) {
                const rawVal = ("value" in el ? el.value : el.textContent) || "";
                const cleaned = String(rawVal).replace(/[$,%x\\s]/gi, "").trim();
                const num = Number(cleaned);
                const sec = el.closest("section, article, form, fieldset, [class*='card'], [class*='dcf']") || el.parentElement;
                const ctx = (
                    (el.getAttribute("aria-label") || "") + " " +
                    (el.name || "") + " " +
                    (el.id || "") + " " +
                    (sec ? sec.innerText : "")
                ).slice(0, 240);
                inputs.push({ raw: rawVal, num: Number.isFinite(num) ? num : null, ctx });
            }
            const checkedRadios = Array.from(document.querySelectorAll("input[type='radio']:checked, [aria-checked='true']"))
                .map(el => ((el.closest("label") || el.parentElement)?.innerText || "").trim())
                .filter(Boolean);
            return { inputs, checkedRadios };
        }"""
    ) or {}

    raw_inputs: dict[str, Any] = {}
    for item in dom_data.get("inputs", []):
        val = item.get("num")
        if val is None:
            continue
        ctx = (item.get("ctx") or "").lower()
        if ("discount rate" in ctx or "required rate" in ctx) and "r" not in raw_inputs:
            if 0 < val < 50:
                raw_inputs["r"] = float(val)
        elif ("exit price" in ctx or "year-10" in ctx or "exit multiple" in ctx) and "exit_mult" not in raw_inputs:
            if 0 < val < 200:
                raw_inputs["exit_mult"] = float(val)

    parsed = parse_siq_dcf_assumptions(body_text, raw_inputs)
    parsed["_debug_radios"] = dom_data.get("checkedRadios", [])[:5]
    parsed["_debug_input_count"] = len(dom_data.get("inputs", []))
    return body_text, parsed

def _load_dotenv_if_present() -> None:
    if os.getenv("SIQ_COOKIE"):
        return
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                os.environ.setdefault(k, v)
    except Exception:
        pass

def _env_siq_cookies(url: str) -> list[dict[str, Any]]:
    _load_dotenv_if_present()
    raw = (os.getenv("SIQ_COOKIE") or "").strip()
    print("[SIQ-ENV]", "cwd=", os.getcwd(), "len=", len(raw), "has_auth=", "siq_auth_cookie" in raw, "has_cf=", "cf_clearance" in raw)
    if not raw:
        return []
    host = urlparse(url).hostname or "app.stockinvestoriq.com"
    cookies: list[dict[str, Any]] = []
    for part in raw.split(";"):
        if "=" not in part:
            continue
        name, val = part.split("=", 1)
        name, val = name.strip(), val.strip()
        if name:
            cookies.append({"name": name, "value": val, "domain": host, "path": "/"})
    return cookies

def _fetch_playwright_live(
    url: str,
    timeout_ms: int = 20000,
    state_path: Path = STATE_PATH,
) -> tuple[str | None, dict[str, Any], str | None]:
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except Exception:
        return None, {}, "playwright_not_installed"

    wait_ms = max(int(timeout_ms or 20000), 25000)
    browser = None
    context = None
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context()

            env_cookies = _env_siq_cookies(url)
            if env_cookies:
                context.add_cookies(env_cookies)

            extra_headers: dict[str, str] = {}
            token = (os.getenv("SIQ_BEARER_TOKEN") or "").strip()
            if token:
                extra_headers["Authorization"] = f"Bearer {token}"
            if extra_headers:
                context.set_extra_http_headers(extra_headers)

            page = context.new_page()
            page.set_default_timeout(wait_ms)

            response = page.goto(url, wait_until="domcontentloaded", timeout=max(wait_ms, 30000))
            status = response.status if response is not None else None

            body_text, dcf_assumptions = _extract_playwright_siq_payload(page)

            lower_text = (body_text or "").lower()
            print(
                "[SIQ-AUTH-CHK]",
                "status=", status,
                "len=", len(body_text or ""),
                "has_signin=", "sign in" in lower_text,
                "has_preset_base=", "preset base" in lower_text,
                "looks_auth_wall=", _looks_like_auth_wall(body_text or ""),)
            
            if status in (401, 403) or _looks_like_auth_wall(body_text or ""):
                print("[SIQ-AUTH-CHK] auth required")
                return body_text, {}, "auth_required"

            dcf_assumptions.setdefault("dcf_mode", "standard")
            scenarios = dcf_assumptions.get("scenarios")
            if isinstance(scenarios, dict):
                for key in ("bear", "base", "bull"):
                    if key in scenarios and dcf_assumptions.get(f"{key}_price") is None:
                        dcf_assumptions[f"{key}_price"] = scenarios.get(key)

            if dcf_assumptions.get("value_price") is None and dcf_assumptions.get("base_price") is not None:
                dcf_assumptions["value_price"] = dcf_assumptions["base_price"]

            return body_text, dcf_assumptions, None
    except Exception as exc:
        return None, {}, f"{type(exc).__name__}: {exc}"
    finally:
        for obj in (context, browser):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass


def fetch_stockinvestoriq_live(
    ticker: str,
    use_playwright_fallback: bool = True,
    state_path: Path = STATE_PATH,
) -> StockInvestorIQQuote:
    url = build_stockinvestoriq_url(ticker, tab="dcf")

    if not use_playwright_fallback:
        return StockInvestorIQQuote(
            value_price=None,
            mos_price=None,
            url=url,
            source="unavailable",
            dcf_assumptions=None,
            error="spa_shell_only",
        )

    body_text, dcf_assumptions, err = _fetch_playwright_live(url, state_path=state_path)
    scenarios = (dcf_assumptions or {}).get("scenarios") or {}
    base_price = _to_float((dcf_assumptions or {}).get("base_price") or scenarios.get("base"))
    bear_price = _to_float((dcf_assumptions or {}).get("bear_price") or scenarios.get("bear"))
    bull_price = _to_float((dcf_assumptions or {}).get("bull_price") or scenarios.get("bull"))

    parsed = _parse_siq_text(body_text, url, source="live_playwright") if body_text else None
    value_price = (parsed.value_price if parsed else None) or base_price

    if parsed or value_price is not None:
        return StockInvestorIQQuote(
            value_price=value_price,
            mos_price=parsed.mos_price if parsed else None,
            quality_score=parsed.quality_score if parsed else None,
            value_score=parsed.value_score if parsed else None,
            url=url,
            source="live_playwright",
            dcf_assumptions=dcf_assumptions,
            error=err,
            bear_price=bear_price,
            base_price=base_price,
            bull_price=bull_price,
            dcf_mode=(dcf_assumptions or {}).get("dcf_mode"),
        )

    return StockInvestorIQQuote(
        value_price=None,
        mos_price=None,
        bear_price=bear_price,
        base_price=base_price,
        bull_price=bull_price,
        dcf_mode=(dcf_assumptions or {}).get("dcf_mode"),
        url=url,
        source="unavailable",
        dcf_assumptions=dcf_assumptions,
        error=err or "no_valuation_rendered",
    )