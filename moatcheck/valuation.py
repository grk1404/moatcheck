from __future__ import annotations


from dataclasses import dataclass
import statistics
import math
import sys
from .intrinsic import dcf_two_stage, peter_lynch_fair, graham_formula, peg_fair_value, buffett_dcf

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

# ============================================================
# CONSTANTS
# ============================================================
MAX_ANALYST_GROWTH_FORWARD = 0.40
MAX_ANALYST_GROWTH_TRAILING = 0.25
MAX_BIG5_GROWTH = 0.30
MIN_BIG5_GROWTH = 0.02
MAX_PE_RATIO = 25.0

# ============================================================
# 1. GROWTH CALCULATION HELPERS
# ============================================================

def eps_median_growth(big5_eps_values: dict | None) -> float | None:
    """Return raw median Big 5 EPS growth using 10-, 5-, and 3-year values."""
    if not big5_eps_values:
        return None
    stable_eps = [
        value for window, value in big5_eps_values.items()
        if int(window) in (10, 5, 3) and value is not None
    ]
    if stable_eps:
        return statistics.median(stable_eps)
    return big5_eps_values.get("1") or big5_eps_values.get(1)

def get_fcf_median_growth(big5_values: dict) -> float | None:
    """Extract the median FCF growth from the Big 5 dictionary."""
    if not big5_values: return None
    fcf_vals = big5_values.get("fcf", {})
    stable_fcf = [v for w, v in fcf_vals.items() if int(w) in (5, 3, 10) and v is not None]
    if stable_fcf:
        return statistics.median(stable_fcf)
    return None

def blend_with_analyst(historical_growth: float, analyst_5y: float | None) -> float:
    """Guardrail 2: Blend historical growth with analyst 5Y. Takes the lower positive value."""
    if analyst_5y is not None and analyst_5y > 0:
        return min(historical_growth, analyst_5y)
    # If analyst is negative or missing, we still return historical, but the caller 
    # can decide to discard if it's a special situation.
    return historical_growth

def get_model_growth(fin, big5_values: dict) -> tuple[float | None, str]:
    """The 'Model' growth rate. Returns (growth_rate, source_string)."""
    # 1. Base Big 5 EPS
    _raw_eps_median = eps_median_growth(big5_values.get("eps", {}))
    
    # 2. Analyst Forward
    _ag = None
    _fg = getattr(fin, "analyst_forward_growth", None)
    if _fg is not None:
        _ag = min(_fg, MAX_ANALYST_GROWTH_FORWARD)

    # 3. Check for EPS Fallback to FCF
    source = "Direct (EPS/Analyst)"
    if _raw_eps_median is not None and _raw_eps_median <= 0:
        # Fallback to FCF
        fcf_median = get_fcf_median_growth(big5_values)
        if fcf_median is not None:
            analyst_5y = getattr(fin, "analyst_5yr_growth", None)
            _raw_eps_median = blend_with_analyst(fcf_median, analyst_5y)
            source = "FCF Fallback (Negative EPS)"

    if _raw_eps_median is not None:
        _bg = min(max(_raw_eps_median, MIN_BIG5_GROWTH), MAX_BIG5_GROWTH)
    else:
        _bg = None

    # Model chooses the lower of positive Big 5 and Analyst
    cands = [g for g in (_bg, _ag) if g is not None and g > 0]
    if cands:
        return min(cands), source
    return None, "None"

def get_ui_growth_rate(mode: str, fin, big5_values: dict | None = None, custom_pct: float = 0.0) -> float | None:
    """Translates the UI radio button selection into a growth rate."""
    if mode == "Model (lower of Big 5 & analyst)":
        return get_model_growth(fin, big5_values or {})[0]
    if mode == "Value conservative":
        return 0.15
    if mode == "Big 5 EPS growth":
        return eps_median_growth(big5_values.get("eps", {}))
    if mode == "Analyst 5Y growth":
        return getattr(fin, "analyst_5yr_growth", None)
    if mode == "Custom":
        return custom_pct / 100.0 if custom_pct > 0 else None
    return None

def run_fallback_chain(big5_values: dict | None) -> tuple[float | None, str]:
    """The 4-step fallback chain: FCF -> Sales -> BVPS -> ROIC."""
    if not big5_values:
        return None, "None"
        
    def _median(key):
        vals = big5_values.get(key, {})
        stable = [v for w, v in vals.items() if int(w) in (5, 3, 10) and v is not None]
        return statistics.median(stable) if stable else None

    for metric, source_name in [("fcf", "FCF Fallback"), ("sales", "Sales Fallback"), 
                                ("equity", "BVPS Fallback"), ("roic", "ROIC Fallback")]:
        raw = _median(metric)
        if raw is not None:
            return min(max(raw, MIN_BIG5_GROWTH), MAX_BIG5_GROWTH), source_name
            
    return None, "Missing Growth (EPS, FCF, Sales, BVPS, ROIC)"

# ============================================================
# 2. CORE VALUATION MATH
# ============================================================
def value_price(
    current_eps: float,
    growth: float,
    historical_pe: float | None,
    mos: float = 0.5,
    discount: float = 0.15,
    years: int = 10,
    max_pe: float | None = None,
    is_custom: bool = False,
) -> ValuationResult | None:
    """Authentic Phil Town Rule #1 Sticker Price & Margin of Safety calculation."""
    if current_eps is None or current_eps <= 0:
        return None
    if growth is None or growth <= 0:
        return None

    # 1. Compound current EPS at constant growth rate for `years` (default 10)
    future_eps = current_eps * ((1.0 + growth) ** years)

    # 2. Future P/E = min(historical P/E, 2 * growth_rate_pct)
    # Optional `max_pe` cap (None = pure Rule #1 with no arbitrary ceiling)
    default_pe = (growth * 100.0) * 2.0
    pe_candidates = [default_pe]
    if historical_pe is not None and historical_pe > 0:
        pe_candidates.append(historical_pe)
    if max_pe is not None and max_pe > 0:
        pe_candidates.append(max_pe)

    future_pe = min(pe_candidates)

    # 3. Future Price -> Discount back at MARR (default 15%) -> Apply MOS
    future_price = future_eps * future_pe
    value = future_price / ((1.0 + discount) ** years)
    mos_price = value * (1.0 - mos)

    # print("\n" + "=" * 60)
    # print("[DEBUG value_price()]")
    # print(f"  current_eps    : {current_eps}")
    # print(f"  raw growth     : {growth} ({growth*100:.2f}%) | is_custom: {is_custom}")
    # print(f"  future_eps     : {future_eps:.4f}")
    # print(f"  historical_pe  : {historical_pe} | default_pe (2*g2): {default_pe:.2f} | cap: {MAX_PE_RATIO}")
    # print(f"  future_pe used : {future_pe:.2f}")
    # print(f"  future_price   : {future_price:.2f}")
    # print(f"  discount_rate  : {discount*100:.2f}% | years: {years}")
    # print(f"  value_price    : {value:.2f} | mos_price: {mos_price:.2f}")
    # print("=" * 60 + "\n")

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
        growth_source="",  # Set by router
    )

def value_price_fade(
    current_eps: float,
    growth: float,
    historical_pe: float | None,
    mos: float = 0.5,
    discount: float = 0.15,
    years: int = 10,
    is_custom: bool = False,
) -> ValuationResult | None:
    """Guardrail 1: EPS compounding with fade and P/E caps."""
    if current_eps is None or current_eps <= 0:
        return None

    # Cap stage 1 growth at 20% ONLY if it's NOT a custom input
    if is_custom:
        g_stage1 = growth
    else:
        g_stage1 = min(growth, 0.20)
    
    # Fade to 8% for years 6-10
    g_stage2 = 0.08 if years > 5 else g_stage1
    
    # Compound EPS
    if years <= 5:
        future_eps = current_eps * (1 + g_stage1) ** years
    else:
        eps_at_year_5 = current_eps * (1 + g_stage1) ** 5
        future_eps = eps_at_year_5 * (1 + g_stage2) ** (years - 5)

    # Cap P/E at MAX_PE_RATIO
    growth_pct = g_stage2 * 100
    default_pe = growth_pct * 2
    if historical_pe is not None and historical_pe > 0:
        future_pe = min(historical_pe, default_pe, MAX_PE_RATIO)
    else:
        future_pe = min(default_pe, MAX_PE_RATIO)

    future_price = future_eps * future_pe
    value = future_price / ((1 + discount) ** years)
    mos_price = value * (1 - mos)

    print("\n" + "=" * 60)
    print("[DEBUG value_price()]")
    print(f"  current_eps    : {current_eps}")
    print(f"  raw growth     : {growth} ({growth*100:.2f}%) | is_custom: {is_custom}")
    print(f"  g_stage1 (1-5) : {g_stage1*100:.2f}% | g_stage2 (6-10): {g_stage2*100:.2f}%")
    print(f"  future_eps     : {future_eps:.4f}")
    print(f"  historical_pe  : {historical_pe} | default_pe (2*g2): {default_pe:.2f} | cap: {MAX_PE_RATIO}")
    print(f"  future_pe used : {future_pe:.2f}")
    print(f"  future_price   : {future_price:.2f}")
    print(f"  discount_rate  : {discount*100:.2f}% | years: {years}")
    print(f"  value_price    : {value:.2f} | mos_price: {mos_price:.2f}")
    print("=" * 60 + "\n")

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
        growth_source="", # Set by router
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
# 3. STRATEGY ROUTING
# ============================================================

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
    """Calculates the standard valuation methods and returns the median. 
    Skips EPS-based models if EPS is negative."""
    vals = []
    details = {}

    if growth_rate:
        # 1. DCF (Always run if we have FCF)
        if fcf_ttm is not None and fcf_ttm > 0 and shares_outstanding:
            dcf = dcf_two_stage(
                fcf_ttm=fcf_ttm, shares_out=shares_outstanding, current_price=current_price,
                growth_rate=growth_rate, discount_rate=discount_rate, terminal_growth=terminal_growth,
                mos=mos,
            )
            if dcf and dcf.fair_value:
                vals.append(("DCF", dcf.fair_value))
                details["DCF"] = dcf

        # 2. Buffett DCF (Always run if we have FCF)
        b_dcf = buffett_dcf(
            fcf_ttm=fcf_ttm, shares_outstanding=shares_outstanding,
            current_price=current_price, growth_rate=growth_rate,
            discount_rate=discount_rate, terminal_growth=terminal_growth, mos=mos,
        )
        if b_dcf and b_dcf.fair_value:
            vals.append(("Buffett DCF", b_dcf.fair_value))
            details["Buffett DCF"] = b_dcf

        # 3. EPS-Based Methods (ONLY run if current_eps is positive)
        if current_eps and current_eps > 0:
            # Peter Lynch
            lynch = peter_lynch_fair(
                current_eps=current_eps, growth_rate=growth_rate,
                dividend_yield=dividend_yield, current_price=current_price, mos=mos,
            )
            if lynch and lynch.fair_value:
                vals.append(("Lynch", lynch.fair_value))
                details["Lynch"] = lynch

            # Graham Formula
            gf = graham_formula(
                current_eps=current_eps, growth_rate=growth_rate,
                current_price=current_price, aaa_bond_yield=aaa_bond_yield, mos=mos,
            )
            if gf and gf.fair_value:
                vals.append(("Graham F", gf.fair_value))
                details["Graham F"] = gf

            # PEG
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
    current_eps: float | None, fcf_ttm: float | None, shares_outstanding: float | None,
    book_value_per_share: float | None, dividend_yield: float | None, current_price: float | None,
    growth_rate: float | None, historical_pe: float | None = None,
    discount_rate: float = 0.15, mos: float = 0.5, **kwargs
) -> dict:
    """The 'EPS Growth Rate' strategy (formerly 'Model')."""
    if not current_eps or current_eps <= 0 or not growth_rate:
        return {"intrinsic_value": None, "method": "No EPS/Growth", "details": {}, "mos_price": None}

    # Check if this is a custom growth input
    is_custom = kwargs.get("is_custom_growth", False)

    val = value_price(
        current_eps=current_eps,
        growth=growth_rate,
        historical_pe=historical_pe,
        discount=discount_rate,
        mos=mos,
        is_custom=is_custom,
    )
    
    if val and val.value_price:
        val.growth_source = "Custom growth" if is_custom else "EPS Growth"
        return {"intrinsic_value": val.value_price, "method": "EPS Growth Valuation", "details": {"Value Price": val}, "mos_price": val.mos_price}
    
    return {"intrinsic_value": None, "method": "Model Failed", "details": {}, "mos_price": None}

# ============================================================
# 4. CENTRAL ROUTER
# ============================================================

def calculate_intrinsic_value(
    current_eps: float | None, fcf_ttm: float | None, shares_outstanding: float | None,
    book_value_per_share: float | None, dividend_yield: float | None, current_price: float | None,
    growth_rate: float | None, valuation_method: str = "model", discount_rate: float = 0.15,
    mos: float = 0.5, big5_values: dict | None = None, **kwargs
) -> dict:
    """Central entry point for intrinsic valuation."""
    
    final_growth = growth_rate
    growth_source = "Direct (EPS/Analyst)"
    
    # 1. Fallback Chain
    if final_growth is None:
        final_growth, growth_source = run_fallback_chain(big5_values)
    else:
        growth_source = "Direct (EPS/Analyst)"
        
    if growth_source.endswith("Fallback"):
        print(f"🔄 FALLBACK TRIGGERED: {growth_source} used. Rate: {final_growth * 100:.1f}%")

    # 2. Runway Check (Guardrail 3)
    # Only bypass the Rule #1 EPS compounding model if current EPS is negative/missing
    # or the selected growth rate itself is non-positive.
    has_negative_eps = current_eps is None or current_eps <= 0
    if isinstance(final_growth, tuple):
        final_growth = final_growth[0] if final_growth else None
    has_non_positive_growth = final_growth is None or final_growth <= 0

    if valuation_method == "model" and (has_negative_eps or has_non_positive_growth):
        valuation_method = "median"
        if has_negative_eps:
            growth_source = "Runway Check (Negative EPS -> Median)"
        else:
            growth_source = "Runway Check (Non-Positive Growth -> Median)"

    #print(f"[DEBUG router] method={valuation_method}, final_growth={final_growth}, source={growth_source}, current_eps={current_eps}, kwargs={kwargs}")

    # 3. Route
    if valuation_method == "median":
        res = calculate_median_valuation(
            current_eps=current_eps, fcf_ttm=fcf_ttm, shares_outstanding=shares_outstanding,
            book_value_per_share=book_value_per_share, dividend_yield=dividend_yield,
            current_price=current_price, growth_rate=final_growth,
            discount_rate=discount_rate, mos=mos, **kwargs
        )
        if not isinstance(res, dict) or res.get("intrinsic_value") is None:
            print(f"[NOMODEL-RES] branch={valuation_method!r}, res={res!r}", file=sys.stdout, flush=True)
    elif valuation_method == "model":
        res = calculate_eps_growth_valuation(
            current_eps=current_eps, fcf_ttm=fcf_ttm, shares_outstanding=shares_outstanding,
            book_value_per_share=book_value_per_share, dividend_yield=dividend_yield,
            current_price=current_price, growth_rate=final_growth,
            discount_rate=discount_rate, mos=mos,            
            **kwargs
        )
        if not isinstance(res, dict) or res.get("intrinsic_value") is None:
            print(f"[NOMODEL-RES] branch={valuation_method!r}, res={res!r}", file=sys.stdout, flush=True)
    else:
        raise ValueError(f"Unknown valuation_method: {valuation_method}.")

    print(
        f"[NOMODEL-ROUTE] method={valuation_method!r}, source={growth_source!r}, "
        f"eps={current_eps!r}, growth={final_growth!r}, fcf={fcf_ttm!r}, bvps={book_value_per_share!r}",
        file=sys.stdout,
        flush=True,)

    res["growth_source"] = growth_source
    return res