"""Non-Value intrinsic-value methods.

Every function returns a `MethodResult` (or None if it cannot be honestly
computed) so the UI can render each side-by-side with the same layout.

Methods implemented:
  - dcf_two_stage        Two-stage DCF on Free Cash Flow (5yr high growth + terminal)
  - peter_lynch_fair     Lynch's "Fair PE = growth + dividend yield" heuristic
  - graham_number        Graham's sqrt(22.5 * EPS * BVPS) — deep-value floor
  - graham_formula       Graham's EPS * (8.5 + 2g) * 4.4 / bond_yield revised formula
  - peg_fair_value       PEG=1 anchor: fair PE = growth rate as integer
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# ==================== GLOBAL CONFIGURATION ====================
# These caps prevent unrealistic valuations from extreme growth rates
# or abnormal PE ratios. They can be adjusted globally.

MAX_GROWTH_RATE = 0.30          # Maximum sustainable growth rate (30%)
MIN_GROWTH_RATE = 0.02          # Minimum growth rate for valuation (2%)
MAX_FUTURE_PE = 25.0            # Maximum future P/E ratio (25x)
MIN_FUTURE_PE = 8.0             # Minimum future P/E ratio (8x)
MAX_PE_MULTIPLE = 30.0          # Maximum PE for sanity checks (30x)
MAX_FCF_MULTIPLE = 30.0
DEFAULT_TERMINAL_GROWTH = 0.025 # Terminal growth rate (2.5%)


@dataclass
class MethodResult:
    name: str
    fair_value: float               # per-share fair value
    mos_price: float                # 50% margin-of-safety buy price
    upside_pct: float | None        # (fair - current) / current
    verdict: str                    # BUY / WATCH / AVOID / UNKNOWN
    assumptions: dict               # what the number depended on

def _verdict(current: float | None, fair: float, mos: float) -> tuple[str, float | None]:
    if current is None or current <= 0:
        return "UNKNOWN", None
    upside = (fair - current) / current
    if current <= mos:
        return "BUY", upside
    if current <= fair:
        return "WATCH", upside
    return "AVOID", upside

def dcf_two_stage(
    fcf_ttm: float | None,
    shares_out: float | None,
    current_price: float | None,
    growth_rate: float | None,
    discount_rate: float = 0.10,
    terminal_growth: float = DEFAULT_TERMINAL_GROWTH,
    high_growth_years: int = 5,
    fade_years: int = 5,
    mos: float = 0.5,
    allow_high_growth: bool = False,
) -> MethodResult | None:
    if fcf_ttm is None or fcf_ttm <= 0:
        return None
    if shares_out is None or shares_out <= 0:
        return None
    if growth_rate is None:
        return None

    if allow_high_growth:
        g_high = max(growth_rate, MIN_GROWTH_RATE)
    else:
        low_cap = min(MIN_GROWTH_RATE, MAX_GROWTH_RATE)
        high_cap = max(MIN_GROWTH_RATE, MAX_GROWTH_RATE)
        g_high = min(max(growth_rate, low_cap), high_cap)

    r = max(discount_rate, 0.01)
    tg = min(max(terminal_growth, 0.01), r - 0.005)

    cashflows = []
    fcf = fcf_ttm

    for _ in range(1, high_growth_years + 1):
        fcf = fcf * (1 + g_high)
        cashflows.append(fcf)

    if fade_years > 0:
        step = (g_high - tg) / (fade_years + 1)
        for i in range(1, fade_years + 1):
            g = g_high - step * i
            fcf = fcf * (1 + g)
            cashflows.append(fcf)

    pv_operating = sum(
        cf / ((1 + r) ** year) for year, cf in enumerate(cashflows, start=1)
    )

    terminal_fcf = cashflows[-1] * (1 + tg)
    terminal_value = terminal_fcf / (r - tg)
    pv_terminal = terminal_value / ((1 + r) ** len(cashflows))

    equity_value = pv_operating + pv_terminal
    fair = equity_value / shares_out

    if not allow_high_growth:
        fcf_per_share = fcf_ttm / shares_out
        max_reasonable = fcf_per_share * MAX_FCF_MULTIPLE
        if fair > max_reasonable:
            fair = max_reasonable

    mos_price = fair * (1 - mos)
    verdict, upside = _verdict(current_price, fair, mos_price)

    return MethodResult(
        name="Two-Stage DCF",
        fair_value=fair,
        mos_price=mos_price,
        upside_pct=upside,
        verdict=verdict,
        assumptions={
            "fcf_ttm": fcf_ttm,
            "shares_out": shares_out,
            "growth_high": g_high,
            "high_growth_years": high_growth_years,
            "fade_years": fade_years,
            "terminal_growth": tg,
            "discount_rate": r,
            "margin_of_safety": mos,
            "allow_high_growth": allow_high_growth,
        },
    )


def peter_lynch_fair(
    current_eps: float | None,
    growth_rate: float | None,
    dividend_yield: float | None,
    current_price: float | None,
    mos: float = 0.25,
    allow_high_growth: bool = False,
) -> MethodResult | None:
    if current_eps is None or current_eps <= 0:
        return None
    if growth_rate is None or growth_rate <= 0:
        return None

    growth_capped = growth_rate if allow_high_growth else min(growth_rate, MAX_GROWTH_RATE)

    growth_pct = growth_capped * 100
    div_pct = (dividend_yield or 0) * 100
    fair_pe = growth_pct + div_pct

    if not allow_high_growth:
        fair_pe = min(fair_pe, MAX_PE_MULTIPLE)

    if fair_pe < MIN_FUTURE_PE:
        fair_pe = MIN_FUTURE_PE

    fair = current_eps * fair_pe
    mos_price = fair * (1 - mos)
    verdict, upside = _verdict(current_price, fair, mos_price)

    return MethodResult(
        name="Peter Lynch Fair Value",
        fair_value=fair,
        mos_price=mos_price,
        upside_pct=upside,
        verdict=verdict,
        assumptions={
            "current_eps": current_eps,
            "growth_rate": growth_capped,
            "dividend_yield": dividend_yield or 0,
            "fair_pe_used": fair_pe,
            "margin_of_safety": mos,
            "allow_high_growth": allow_high_growth,
        },
    )


def graham_formula(
    current_eps: float | None,
    growth_rate: float | None,
    current_price: float | None,
    aaa_bond_yield: float = 0.045,
    mos: float = 0.25,
    allow_high_growth: bool = False,
) -> MethodResult | None:
    if current_eps is None or current_eps <= 0:
        return None
    if growth_rate is None or growth_rate < 0:
        return None
    if aaa_bond_yield is None or aaa_bond_yield <= 0:
        return None

    growth_capped = growth_rate if allow_high_growth else min(growth_rate, MAX_GROWTH_RATE)

    growth_pct = growth_capped * 100
    y_pct = aaa_bond_yield * 100
    fair = current_eps * (8.5 + 2 * growth_pct) * 4.4 / y_pct
    if fair <= 0:
        return None

    if not allow_high_growth:
        max_fair = current_eps * MAX_PE_MULTIPLE
        if fair > max_fair:
            fair = max_fair

    mos_price = fair * (1 - mos)
    verdict, upside = _verdict(current_price, fair, mos_price)

    return MethodResult(
        name="Graham Formula",
        fair_value=fair,
        mos_price=mos_price,
        upside_pct=upside,
        verdict=verdict,
        assumptions={
            "current_eps": current_eps,
            "growth_rate": growth_capped,
            "aaa_bond_yield": aaa_bond_yield,
            "formula": "EPS * (8.5 + 2g) * 4.4 / Y",
            "margin_of_safety": mos,
            "allow_high_growth": allow_high_growth,
        },
    )


def peg_fair_value(
    current_eps: float | None,
    growth_rate: float | None,
    current_price: float | None,
    mos: float = 0.25,
    allow_high_growth: bool = False,
) -> MethodResult | None:
    if current_eps is None or current_eps <= 0:
        return None
    if growth_rate is None or growth_rate <= 0:
        return None

    growth_capped = growth_rate if allow_high_growth else min(growth_rate, MAX_GROWTH_RATE)

    fair_pe = growth_capped * 100
    if not allow_high_growth:
        fair_pe = min(fair_pe, MAX_PE_MULTIPLE)
    if fair_pe < MIN_FUTURE_PE:
        fair_pe = MIN_FUTURE_PE

    fair = current_eps * fair_pe
    mos_price = fair * (1 - mos)
    verdict, upside = _verdict(current_price, fair, mos_price)

    peg_current = None
    if current_price and current_price > 0:
        pe_now = current_price / current_eps
        peg_current = pe_now / (growth_capped * 100) if growth_capped > 0 else None

    return MethodResult(
        name="PEG (fair @ PEG=1)",
        fair_value=fair,
        mos_price=mos_price,
        upside_pct=upside,
        verdict=verdict,
        assumptions={
            "current_eps": current_eps,
            "growth_rate": growth_capped,
            "fair_pe_used": fair_pe,
            "peg_ratio_now": peg_current,
            "margin_of_safety": mos,
            "allow_high_growth": allow_high_growth,
        },
    )

def graham_number(
    current_eps: float | None,
    book_value_per_share: float | None,
    current_price: float | None,
    mos: float = 0.25,
) -> MethodResult | None:
    """Benjamin Graham's classic "Graham Number".

    Fair value = sqrt(22.5 * EPS * BVPS)
    The 22.5 constant comes from Graham's max P/E of 15 * max P/B of 1.5.
    A deep-value floor: many quality growth companies will always fail this
    (because BVPS is small relative to EPS on capital-light businesses),
    but it's a useful sanity check for margin of safety.
    """
    if current_eps is None or current_eps <= 0:
        return None
    if book_value_per_share is None or book_value_per_share <= 0:
        return None

    fair = math.sqrt(22.5 * current_eps * book_value_per_share)
    mos_price = fair * (1 - mos)
    verdict, upside = _verdict(current_price, fair, mos_price)

    return MethodResult(
        name="Graham Number",
        fair_value=fair,
        mos_price=mos_price,
        upside_pct=upside,
        verdict=verdict,
        assumptions={
            "current_eps": current_eps,
            "book_value_per_share": book_value_per_share,
            "formula": "sqrt(22.5 * EPS * BVPS)",
            "margin_of_safety": mos,
        },
    )


def graham_formula(
    current_eps: float | None,
    growth_rate: float | None,
    current_price: float | None,
    aaa_bond_yield: float = 0.045,
    mos: float = 0.25,
    allow_high_growth: bool = False,
) -> MethodResult | None:
    """Graham's revised (1974) intrinsic-value formula.

    V = EPS * (8.5 + 2g) * 4.4 / Y
    """
    if current_eps is None or current_eps <= 0:
        return None
    if growth_rate is None or growth_rate < 0:
        return None
    if aaa_bond_yield is None or aaa_bond_yield <= 0:
        return None

    growth_capped = growth_rate if allow_high_growth else min(growth_rate, MAX_GROWTH_RATE)

    growth_pct = growth_capped * 100
    y_pct = aaa_bond_yield * 100
    fair = current_eps * (8.5 + 2 * growth_pct) * 4.4 / y_pct
    if fair <= 0:
        return None

    max_fair = current_eps * MAX_PE_MULTIPLE
    if fair > max_fair:
        fair = max_fair

    mos_price = fair * (1 - mos)
    verdict, upside = _verdict(current_price, fair, mos_price)

    return MethodResult(
        name="Graham Formula",
        fair_value=fair,
        mos_price=mos_price,
        upside_pct=upside,
        verdict=verdict,
        assumptions={
            "current_eps": current_eps,
            "growth_rate": growth_capped,
            "aaa_bond_yield": aaa_bond_yield,
            "formula": "EPS * (8.5 + 2g) * 4.4 / Y",
            "margin_of_safety": mos,
        },
    )


def peg_fair_value(
    current_eps: float | None,
    growth_rate: float | None,
    current_price: float | None,
    mos: float = 0.25,
    allow_high_growth: bool = False,
) -> MethodResult | None:
    """PEG=1 anchor. Fair PE equals the growth rate (whole-number percent).

    PEG ratio = P/E divided by growth rate. Lynch popularized PEG < 1 as
    "cheap for its growth" and PEG > 2 as "overpriced". Setting PEG = 1
    gives us a fair-value price implied by the current growth outlook.
    """
    if current_eps is None or current_eps <= 0:
        return None
    if growth_rate is None or growth_rate <= 0:
        return None

    # --- FIX: Cap growth at 30% ---
    growth_capped = growth_rate if allow_high_growth else min(growth_rate, MAX_GROWTH_RATE)

    fair_pe = growth_capped * 100
    fair_pe = min(fair_pe, MAX_PE_MULTIPLE)  # cap same as Lynch — extrapolation guardrail
    if fair_pe < MIN_FUTURE_PE:
        fair_pe = MIN_FUTURE_PE  # Minimum PE of MIN_FUTURE_PE
    fair = current_eps * fair_pe
    mos_price = fair * (1 - mos)
    verdict, upside = _verdict(current_price, fair, mos_price)

    peg_current = None
    if current_price and current_price > 0:
        pe_now = current_price / current_eps
        peg_current = pe_now / (growth_capped * 100) if growth_capped > 0 else None

    return MethodResult(
        name="PEG (fair @ PEG=1)",
        fair_value=fair,
        mos_price=mos_price,
        upside_pct=upside,
        verdict=verdict,
        assumptions={
            "current_eps": current_eps,
            "growth_rate": growth_capped,
            "fair_pe_used": fair_pe,
            "peg_ratio_now": peg_current,
            "margin_of_safety": mos,
        },
    )

def buffett_dcf(
    fcf_ttm: float | None,
    shares_outstanding: float | None,
    current_price: float | None,
    growth_rate: float | None,
    discount_rate: float = 0.10,
    terminal_growth: float = 0.025,
    mos: float = 0.25,
    allow_high_growth: bool = False,
):
    if not fcf_ttm or fcf_ttm <= 0 or not shares_outstanding or shares_outstanding <= 0:
        return None

    raw_g = growth_rate or 0.0
    g = max(raw_g, 0.0) if allow_high_growth else min(max(raw_g, 0.0), MAX_GROWTH_RATE)
    r = max(discount_rate, 0.01)
    tg = min(max(terminal_growth, 0.0), r - 0.005)

    pv = 0.0
    for year in range(1, 11):
        fcf_year = fcf_ttm * (1 + g) ** year
        pv += fcf_year / (1 + r) ** year

    fcf_year_11 = fcf_ttm * (1 + g) ** 10 * (1 + tg)
    tv = fcf_year_11 / (r - tg)
    pv_tv = tv / (1 + r) ** 10

    total_equity_value = pv + pv_tv
    fair_value = total_equity_value / shares_outstanding
    mos_price = fair_value * (1 - mos)

    upside_pct = (fair_value - current_price) / current_price if current_price else None
    if upside_pct is None:
        verdict = "N/A"
    elif upside_pct >= 0.15:
        verdict = "BUY"
    elif upside_pct >= -0.05:
        verdict = "WATCH"
    else:
        verdict = "AVOID"

    return MethodResult(
        name="Buffett DCF",
        fair_value=fair_value,
        mos_price=mos_price,
        upside_pct=upside_pct,
        verdict=verdict,
        assumptions={
            "fcf_ttm": fcf_ttm,
            "growth_rate": g,
            "discount_rate": r,
            "terminal_growth": tg,
            "allow_high_growth": allow_high_growth,
        },
    )
