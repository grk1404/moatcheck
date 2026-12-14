from __future__ import annotations

from dataclasses import dataclass
import statistics

@dataclass
class ValuationResult:
    current_eps: float
    growth_rate: float
    future_pe: float
    future_eps: float
    future_price: float
    value_price: float
    mos_price: float
    discount_rate: float
    horizon_years: int
    growth_source: str


def value_price(
    current_eps: float,
    big5_eps_growth: float | None,
    analyst_growth: float | None,
    historical_pe: float | None,
    custom_growth: float | None = None,
    mos: float = 0.5,
    discount: float = 0.15,
    years: int = 10,
) -> ValuationResult | None:
    """Calculates Value Price (compounding EPS at growth rate)."""
    if current_eps is None or current_eps <= 0:
        return None

    if custom_growth is not None and custom_growth > 0:
        growth = custom_growth
        source = "custom"
    else:
        candidates = [
            g for g in (big5_eps_growth, analyst_growth)
            if g is not None and g > 0
        ]
        if not candidates:
            return None
        growth = min(candidates)
        if big5_eps_growth is not None and analyst_growth is not None:
            source = "min(big5, analyst)"
        elif big5_eps_growth is not None:
            source = "big5"
        else:
            source = "analyst"

    growth_pct = growth * 100
    default_pe = growth_pct * 2
    if historical_pe is not None and historical_pe > 0:
        future_pe = min(historical_pe, default_pe)
    else:
        future_pe = default_pe

    future_eps = current_eps * (1 + growth) ** years
    future_price = future_eps * future_pe
    value = future_price / ((1 + discount) ** years)
    mos_price = value * (1 - mos)

    return ValuationResult(
        current_eps=current_eps,
        growth_rate=growth,
        future_pe=future_pe,
        future_eps=future_eps,
        future_price=future_price,
        value_price=value,
        mos_price=mos_price,
        discount_rate=discount,
        horizon_years=years,
        growth_source=source,
    )


def payback_time(
    fcf_ttm: float | None,
    growth_rate: float | None,
    market_cap: float | None,
    max_years: int = 30,
) -> float | None:
    if fcf_ttm is None or fcf_ttm <= 0:
        return None
    if market_cap is None or market_cap <= 0:
        return None
    if growth_rate is None:
        growth_rate = 0.0
    growth_rate = min(max(growth_rate, 0.0), 0.20)

    cumulative = 0.0
    for year in range(1, max_years + 1):
        cumulative += fcf_ttm * (1 + growth_rate) ** year
        if cumulative >= market_cap:
            return float(year)
    return float(max_years)


def debt_to_fcf(long_term_debt: float | None, fcf_ttm: float | None) -> float | None:
    if long_term_debt is None or fcf_ttm is None:
        return None
    if fcf_ttm <= 0:
        return None
    if long_term_debt <= 0:
        return 0.0
    return long_term_debt / fcf_ttm


# ============================================================
# CONSTANTS & GROWTH HELPERS
# ============================================================
MAX_ANALYST_GROWTH_FORWARD = 0.40
MAX_ANALYST_GROWTH_TRAILING = 0.25
MAX_BIG5_GROWTH = 0.30
MIN_BIG5_GROWTH = 0.02

def get_model_growth(fin, big5_eps_values: dict) -> float | None:
    """The 'Model' growth rate: lower of (capped Big 5 EPS) and (capped Analyst).
    Used by the Stock Analyzer and My Investments pages.
    """
    # 1. Get capped analyst growth
    _ag = None
    _fg = getattr(fin, "analyst_forward_growth", None)
    if _fg is not None:
        _ag = min(_fg, MAX_ANALYST_GROWTH_FORWARD)
        
    # 2. Get capped Big 5 EPS growth using the central median helper
    _bg = None
    _raw_median = eps_median_growth(big5_eps_values)
    if _raw_median is not None:
        _bg = min(max(_raw_median, MIN_BIG5_GROWTH), MAX_BIG5_GROWTH)

    # 3. The Model chooses the lower of the positive Big 5 and Analyst
    cands = [g for g in (_bg, _ag) if g is not None and g > 0]
    return min(cands) if cands else None

# ============================================================
# CENTRALIZED VALUATION METHODS
# ============================================================
from .intrinsic import dcf_two_stage, peter_lynch_fair, graham_formula, peg_fair_value

def calculate_median_valuation(
    current_eps: float | None,
    fcf_ttm: float | None,
    shares_outstanding: float | None,
    book_value_per_share: float | None,
    dividend_yield: float | None,
    current_price: float | None,
    growth_rate: float | None,
    historical_pe: float | None = None,
    terminal_growth: float = 0.025,
    aaa_bond_yield: float = 0.045,
    discount_rate: float = 0.15,
    mos: float = 0.5,
    **kwargs,
) -> dict:
    """Calculates the 5 standard valuation methods and returns the median."""
    vals = []
    details = {}

    if current_eps and growth_rate:
        # 1. DCF
        if fcf_ttm is not None and fcf_ttm > 0 and shares_outstanding:
            dcf = dcf_two_stage(
                fcf_ttm=fcf_ttm, shares_out=shares_outstanding, current_price=current_price,
                growth_rate=growth_rate, discount_rate=discount_rate, terminal_growth=terminal_growth,
                mos=mos,
            )
            if dcf and dcf.fair_value:
                vals.append(("DCF", dcf.fair_value))
                details["DCF"] = dcf

        # 2. Peter Lynch
        lynch = peter_lynch_fair(
            current_eps=current_eps, growth_rate=growth_rate,
            dividend_yield=dividend_yield, current_price=current_price, mos=mos,
        )
        if lynch and lynch.fair_value:
            vals.append(("Lynch", lynch.fair_value))
            details["Lynch"] = lynch

        # 3. Buffett DCF
        b_dcf = buffett_dcf(
            fcf_ttm=fcf_ttm, shares_outstanding=shares_outstanding,
            current_price=current_price, growth_rate=growth_rate,
            discount_rate=discount_rate, terminal_growth=terminal_growth, mos=mos,
        )
        if b_dcf and b_dcf.fair_value:
            vals.append(("Buffett DCF", b_dcf.fair_value))
            details["Buffett DCF"] = b_dcf

        # 4. Graham Formula
        gf = graham_formula(
            current_eps=current_eps, growth_rate=growth_rate,
            current_price=current_price, aaa_bond_yield=aaa_bond_yield, mos=mos,
        )
        if gf and gf.fair_value:
            vals.append(("Graham F", gf.fair_value))
            details["Graham F"] = gf

        # 5. PEG
        peg = peg_fair_value(
            current_eps=current_eps, growth_rate=growth_rate,
            current_price=current_price, mos=mos,
        )
        if peg and peg.fair_value:
            vals.append(("PEG", peg.fair_value))
            details["PEG"] = peg

    if len(vals) >= 2:
        intrinsic = statistics.median(v for _, v in vals)
        method = f"median of {len(vals)}"
    elif len(vals) == 1:
        intrinsic = vals[0][1]
        method = vals[0][0]
    else:
        intrinsic = None
        if current_eps is None:
            method = "ETF / Fund"
        elif current_eps <= 0:
            method = "Negative EPS"
        else:
            method = "No models applicable"
    
    mos_price = intrinsic * (1 - mos) if intrinsic else None
    return {"intrinsic_value": intrinsic, "method": method, "details": details, "mos_price": mos_price}


def calculate_eps_growth_valuation(
    current_eps: float | None,
    fcf_ttm: float | None,
    shares_outstanding: float | None,
    book_value_per_share: float | None,
    dividend_yield: float | None,
    current_price: float | None,
    growth_rate: float | None,
    historical_pe: float | None = None,
    discount_rate: float = 0.15,
    mos: float = 0.5,
    **kwargs
) -> dict:
    """The 'EPS Growth Rate' strategy (formerly 'Model')."""
    if not current_eps or current_eps <= 0 or not growth_rate:
        return {"intrinsic_value": None, "method": "ETF / Fund" if current_eps is None else "No growth", "details": {}}

    val = value_price(
        current_eps=current_eps,
        big5_eps_growth=None,
        analyst_growth=None,
        historical_pe=historical_pe,
        custom_growth=growth_rate,
        discount=discount_rate,
        mos=mos,)
    
    if val and val.value_price:
                return {"intrinsic_value": val.value_price, "method": "EPS Growth Valuation", "details": {"Value Price": val}, "mos_price": val.mos_price}
    
    return {"intrinsic_value": None, "method": "Model Failed", "details": {}, "mos_price": None}


def buffett_dcf(
    fcf_ttm: float | None,
    shares_outstanding: float | None,
    current_price: float | None,
    growth_rate: float | None,
    discount_rate: float = 0.10,
    terminal_growth: float = 0.025,
    mos: float = 0.25,
):
    """Warren Buffett style Owner Earnings DCF."""
    if not fcf_ttm or fcf_ttm <= 0 or not shares_outstanding or shares_outstanding <= 0:
        return None

    g = min(max(growth_rate or 0.0, 0.0), 0.20)
    tg = terminal_growth
    r = discount_rate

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

    from .intrinsic import MethodResult
    return MethodResult(
        name="Buffett DCF",
        fair_value=fair_value,
        mos_price=mos_price,
        upside_pct=upside_pct,
        verdict=verdict,
        assumptions=(
            f"FCF: ${fcf_ttm/1e9:.2f}B | Growth: {g*100:.1f}% | Discount: {r*100:.0f}% | "
            f"Terminal: {tg*100:.1f}% | Margin of Safety: {mos*100:.1f}%"
        )
    )


def get_ui_growth_rate(mode: str, fin, big5_eps_values: dict | None = None, custom_pct: float = 0.0) -> float | None:
    """Translates the UI radio button selection into a growth rate."""
    if mode == "Model (lower of Big 5 & analyst)":
        return get_model_growth(fin, big5_eps_values or {})
    if mode == "Value conservative":
        return 0.15
    if mode == "Big 5 EPS growth":
        if not big5_eps_values:
            return None
        return eps_median_growth(big5_eps_values)
    if mode == "Analyst 5Y growth":
        return getattr(fin, "analyst_5yr_growth", None)
    if mode == "Custom":
        return custom_pct / 100.0 if custom_pct > 0 else None
    return None


# ============================================================
# 🎯 THE ROUTER — Now handles the Fallback Chain
# ============================================================
def calculate_intrinsic_value(
    current_eps: float | None,
    fcf_ttm: float | None,
    shares_outstanding: float | None,
    book_value_per_share: float | None,
    dividend_yield: float | None,
    current_price: float | None,
    growth_rate: float | None,
    valuation_method: str = "model",
    discount_rate: float = 0.15,
    mos: float = 0.5,
    big5_values: dict | None = None,
    **kwargs
) -> dict:
    """Central entry point for intrinsic valuation."""
    method = valuation_method.strip().lower()

    # --- FALLBACK CHAIN ---
    final_growth = growth_rate
    growth_source = "Direct (EPS/Analyst)" if growth_rate is not None else "None"

    if final_growth is None and big5_values:
        # 1. FCF Growth
        fcf_vals = big5_values.get("fcf", {})
        stable_fcf = [v for w, v in fcf_vals.items() if w in (5, 3, 10) and v is not None]
        if stable_fcf:
            final_growth = min(max(statistics.median(stable_fcf), MIN_BIG5_GROWTH), MAX_BIG5_GROWTH)
            growth_source = "FCF Fallback"

        # 2. Sales Growth
        if final_growth is None:
            sales_vals = big5_values.get("sales", {})
            stable_sales = [v for w, v in sales_vals.items() if w in (5, 3, 10) and v is not None]
            if stable_sales:
                final_growth = min(max(statistics.median(stable_sales), MIN_BIG5_GROWTH), MAX_BIG5_GROWTH)
                growth_source = "Sales Fallback"

        # 3. BVPS Growth
        if final_growth is None:
            eq_vals = big5_values.get("equity", {})
            stable_eq = [v for w, v in eq_vals.items() if w in (5, 3, 10) and v is not None]
            if stable_eq:
                final_growth = min(max(statistics.median(stable_eq), MIN_BIG5_GROWTH), MAX_BIG5_GROWTH)
                growth_source = "BVPS Fallback"

        # 4. ROIC Growth
        if final_growth is None:
            roic_vals = big5_values.get("roic", {})
            stable_roic = [v for w, v in roic_vals.items() if w in (5, 3, 10) and v is not None]
            if stable_roic:
                final_growth = min(max(statistics.median(stable_roic), MIN_BIG5_GROWTH), MAX_BIG5_GROWTH)
                growth_source = "ROIC Fallback"

    # Only print if we actually triggered a fallback
    if growth_source.endswith("Fallback"):
        print(f"🔄 FALLBACK TRIGGERED: {growth_source} used. Rate: {final_growth * 100:.1f}%")

    # --- ROUTING ---
    if method == "median":
        res = calculate_median_valuation(
            current_eps=current_eps,
            fcf_ttm=fcf_ttm,
            shares_outstanding=shares_outstanding,
            book_value_per_share=book_value_per_share,
            dividend_yield=dividend_yield,
            current_price=current_price,
            growth_rate=final_growth,
            discount_rate=discount_rate,
            mos=mos,
            **kwargs
        )
        res["growth_source"] = growth_source
        return res

    elif method == "model":
        res = calculate_eps_growth_valuation(
            current_eps=current_eps,
            fcf_ttm=fcf_ttm,
            shares_outstanding=shares_outstanding,
            book_value_per_share=book_value_per_share,
            dividend_yield=dividend_yield,
            current_price=current_price,
            growth_rate=final_growth,
            discount_rate=discount_rate,
            mos=mos,
            **kwargs
        )
        res["growth_source"] = growth_source
        return res

    else:
        raise ValueError(f"Unknown valuation_method: {valuation_method}.")

def eps_median_growth(big5_eps_values: dict | None) -> float | None:
    """Return median Big 5 EPS growth using 10-, 5-, and 3-year values."""
    if not big5_eps_values:
        return None
    stable_eps = [
        value for window, value in big5_eps_values.items()
        if int(window) in (10, 5, 3) and value is not None
    ]
    if stable_eps:
        return statistics.median(stable_eps)
    return big5_eps_values.get("1")
