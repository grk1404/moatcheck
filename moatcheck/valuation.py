from __future__ import annotations


from dataclasses import dataclass
import statistics
import math
import sys
from .intrinsic import dcf_two_stage, peter_lynch_fair, graham_formula, peg_fair_value, buffett_dcf
from .big5 import compute_big5, big5_values_dict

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

from dataclasses import dataclass

@dataclass(frozen=True)
class DiscountTier:
    label: str
    accent: str
    bg: str
    text_color: str
    min_pct: float

DISCOUNT_TIERS: tuple[DiscountTier, ...] = (
    DiscountTier("BARGAIN BUY", "#00E676", "rgba(0, 230, 118, 0.28)", "#E8FFF3", 50.0),
    DiscountTier("DEEP DISCOUNT", "#26C6DA", "rgba(0, 188, 212, 0.28)", "#E0FAFF", 30.0),
    DiscountTier("BUY ZONE", "#66BB6A", "rgba(76, 175, 80, 0.28)", "#EAF9EC", 15.0),
    DiscountTier("MILD DISCOUNT", "#FFCA28", "rgba(255, 193, 7, 0.28)", "#FFF8E1", 10.0),
)

def classify_discount_tier(discount_pct: float | None) -> DiscountTier | None:
    if discount_pct is None:
        return None
    for t in DISCOUNT_TIERS:
        if discount_pct >= t.min_pct:
            return t
    return None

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
    cands = [g for g in (_bg, _ag) if g is not None]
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
    is_custom_growth: bool = False,
    **kwargs,
) -> dict:
    """Calculates the standard valuation methods and returns the median. 
    Skips EPS-based models if EPS is negative."""
    vals = []
    details = {}

    # For non-custom runs, keep DCF growth within the 40% ceiling;
    # for explicit Custom overrides, preserve the requested rate.
    dcf_growth = growth_rate
    if dcf_growth is not None and not is_custom_growth:
        dcf_growth = min(dcf_growth, MAX_ANALYST_GROWTH_FORWARD)
    
    if growth_rate:
        # 1. DCF (Always run if we have FCF)
        if fcf_ttm is not None and fcf_ttm > 0 and shares_outstanding:
            dcf = dcf_two_stage(
                fcf_ttm=fcf_ttm, shares_out=shares_outstanding, current_price=current_price,
                growth_rate=growth_rate, discount_rate=discount_rate, terminal_growth=terminal_growth,
                mos=mos, allow_high_growth=is_custom_growth,)
            
            if dcf and dcf.fair_value:
                vals.append(("DCF", dcf.fair_value))
                details["DCF"] = dcf

        # 2. Buffett DCF (Always run if we have FCF)
        b_dcf = buffett_dcf(
            fcf_ttm=fcf_ttm, shares_outstanding=shares_outstanding,
            current_price=current_price, growth_rate=growth_rate,
            discount_rate=discount_rate, terminal_growth=terminal_growth, mos=mos, allow_high_growth=is_custom_growth,)
        
        if b_dcf and b_dcf.fair_value:
            vals.append(("Buffett DCF", b_dcf.fair_value))
            details["Buffett DCF"] = b_dcf

        # 3. EPS-Based Methods (ONLY run if current_eps is positive)
        if current_eps and current_eps > 0:
            # Peter Lynch
            lynch = peter_lynch_fair(
                current_eps=current_eps, growth_rate=growth_rate,
                dividend_yield=dividend_yield, current_price=current_price, mos=mos, allow_high_growth=is_custom_growth,)
            
            if lynch and lynch.fair_value:
                vals.append(("Lynch", lynch.fair_value))
                details["Lynch"] = lynch

            # Graham Formula
            gf = graham_formula(
                current_eps=current_eps, growth_rate=growth_rate,
                current_price=current_price, aaa_bond_yield=aaa_bond_yield, mos=mos, allow_high_growth=is_custom_growth,)
            
            if gf and gf.fair_value:
                vals.append(("Graham F", gf.fair_value))
                details["Graham F"] = gf

            # PEG
            peg = peg_fair_value(
                current_eps=current_eps, growth_rate=growth_rate,
                current_price=current_price, mos=mos, allow_high_growth=is_custom_growth,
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
    discount_rate: float = 0.15, mos: float = 0.5, is_custom_growth: bool = False, **kwargs
) -> dict:
    """The 'EPS Growth Rate' strategy (formerly 'Model')."""
    
    if not current_eps or current_eps <= 0 or not growth_rate:
        return {"intrinsic_value": None, "method": "No EPS/Growth", "details": {}, "mos_price": None}

    # Check if this is a custom growth input
    is_custom = bool(is_custom_growth or kwargs.get("is_custom_growth", False))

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
    mos: float = 0.5, big5_values: dict | None = None, is_custom_growth: bool = False, **kwargs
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

    # Normalize tuple if a caller passed one
    if isinstance(final_growth, tuple):
        final_growth = final_growth[0] if final_growth else None

    # 1b. Cap non-custom growth at 40% BEFORE Runway Check / routing
    if final_growth is not None and not is_custom_growth:
        final_growth = min(final_growth, MAX_ANALYST_GROWTH_FORWARD)

    # 2. Runway Check (Guardrail 3)
    # Only bypass the Rule #1 EPS compounding model if current EPS is negative/missing
    # or the selected growth rate itself is non-positive.
    has_negative_eps = current_eps is None or current_eps <= 0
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
            discount_rate=discount_rate, mos=mos, is_custom_growth=is_custom_growth, **kwargs)
        if not isinstance(res, dict) or res.get("intrinsic_value") is None:
            print(f"[NOMODEL-RES] branch={valuation_method!r}, res={res!r}", file=sys.stdout, flush=True)
    elif valuation_method == "model":
        res = calculate_eps_growth_valuation(
            current_eps=current_eps, fcf_ttm=fcf_ttm, shares_outstanding=shares_outstanding,
            book_value_per_share=book_value_per_share, dividend_yield=dividend_yield,
            current_price=current_price, growth_rate=final_growth,
            discount_rate=discount_rate, mos=mos, is_custom_growth=is_custom_growth, **kwargs)
        if not isinstance(res, dict) or res.get("intrinsic_value") is None:
            print(f"[NOMODEL-RES] branch={valuation_method!r}, res={res!r}", file=sys.stdout, flush=True)
    else:
        raise ValueError(f"Unknown valuation_method: {valuation_method}.")

    #print(f"[NOMODEL-ROUTE] method={valuation_method!r}, source={growth_source!r}, "  f"eps={current_eps!r}, growth={final_growth!r}, fcf={fcf_ttm!r}, bvps={book_value_per_share!r}", file=sys.stdout, flush=True,)

    res["growth_source"] = growth_source
    return res

# ============================================================
# SHARED ENTRY POINT — one behavior across Screener / Analyzer / tests
# ============================================================
from dataclasses import dataclass as _dc


@_dc
class AnalysisResult:
    """Result of a full MoatCheck analysis of one ticker.

    Never raises, never returns None. Errors become `error=...` and
    `verdict="Error"` (or `"Retry"` for transient failures).
    """
    ticker: str
    company: str = ""
    score: float | None = None
    stock_price: float | None = None
    value_price: float | None = None
    mos_price: float | None = None
    verdict: str = "Unknown"
    growth_rate: float | None = None
    growth_source: str = ""
    method: str = ""
    error: str = ""
    transient: bool = False    
    big5_values: dict | None = None
    data_source: str = ""
    is_ifrs: bool = False
    pe_ratio: float | None = None
    exchange: str = ""
    sector: str = ""
    industry: str = ""
    market_cap: float | None = None
    future_pe: float | None = None
    future_eps: float | None = None
    future_price: float | None = None
    discount_rate_used: float | None = None
    horizon_years: int = 10
    current_eps: float | None = None
    details: dict | None = None
    fin: object | None = None
    big5: object | None = None


def _verdict_from_prices(current: float | None, mos: float | None, value: float | None) -> str:
    if current is None or mos is None or value is None or value <= 0 or mos <= 0:
        return "Unknown"
    if current <= mos * 0.5:
        return "BARGAIN BUY"
    if current <= mos:
        return "BUY"
    if current <= value:
        return "WATCH"
    return "AVOID"


def analyze_ticker_safe(
    ticker: str,
    *,
    time_horizon: str = "10y",
    discount_rate: float = 0.15,
    mos: float = 0.5,
    growth_override: float | None = None,
    valuation_method: str = "model",
    thresholds: dict | None = None,
    include_ml: bool = True,
    light: bool = False,
    persist: bool = False,
    fin=None,
    is_custom_growth: bool = False,
) -> AnalysisResult:
    """Single shared analysis entry point for Screener, Analyzer, and tests.

    Guarantees:
      - Never raises (except KeyboardInterrupt / MemoryError)
      - Never returns None
      - Same ticker + same arguments → identical result everywhere

    If `fin` is provided, fetch() is skipped (Analyzer passes its already-fetched
    Financials). Otherwise fetch() runs internally.
    """
    # Lazy imports — keeps valuation.py importable without yfinance/EDGAR loaded.
    from .combined import fetch as _fetch
    from .big5 import compute_big5
    from .fetcher import FetchError
    from .edgar import EdgarTransientError

    tkr = (ticker or "").strip().upper()
    if not tkr:
        return AnalysisResult(ticker="", verdict="Error", error="empty ticker")

    # ---- 1. Fetch ----
    try:
        if fin is None:
            fin = _fetch(tkr, light=light, persist=persist)
    except EdgarTransientError as e:
        return AnalysisResult(ticker=tkr, verdict="Retry", error=str(e)[:300], transient=True)
    except FetchError as e:
        return AnalysisResult(ticker=tkr, verdict="Error", error=str(e)[:300])
    except Exception as e:
        return AnalysisResult(ticker=tkr, verdict="Error",
                              error=f"{type(e).__name__}: {e}"[:300])

    if fin is None:
        return AnalysisResult(
            ticker=tkr,
            company=tkr,
            verdict="Error",
            error="fetch returned None",
        )
    _eps_series = getattr(fin, "eps", None)
    _has_eps_history = _eps_series is not None and not _eps_series.empty
    _eps_gap_note = "" if _has_eps_history else "no EPS history (fallback valuation)"

    # ---- 2. Big 5 ----
    try:
        big5 = compute_big5(fin, thresholds=thresholds, time_horizon=time_horizon)
        score = big5.wonderfulness(time_horizon=time_horizon).overall
    except Exception as e:
        return AnalysisResult(
            ticker=tkr, company=getattr(fin, "company_name", "") or tkr,
            verdict="Error", error=f"compute_big5: {type(e).__name__}: {e}"[:300],
            stock_price=getattr(fin, "current_price", None),
        )

    _all_big5 = {
        "eps": big5.eps.values, "fcf": big5.fcf.values, "sales": big5.sales.values,
        "equity": big5.equity.values, "roic": big5.roic.values,
    }

    # ---- 3. Growth ----
    growth_source_hint = ""
    if growth_override is not None:
        growth_rate = float(growth_override)
        growth_source_hint = "UI Override"
    else:
        try:
            growth_rate, growth_source_hint = get_model_growth(fin, _all_big5)
        except Exception:
            growth_rate = None

    # ---- 4. Valuation via the router ----
    raw_eps = float(fin.eps.iloc[-1]) if not fin.eps.empty else None
    _fcf_series = getattr(fin, "free_cash_flow", None)
    _fcf_ttm = float(_fcf_series.iloc[-1]) if (_fcf_series is not None and not _fcf_series.empty) else None

    try:
        res = calculate_intrinsic_value(
            current_eps=raw_eps,
            fcf_ttm=_fcf_ttm,
            shares_outstanding=fin.shares_outstanding,
            book_value_per_share=fin.book_value_per_share,
            dividend_yield=fin.dividend_yield,
            current_price=fin.current_price,
            growth_rate=growth_rate,
            historical_pe=fin.pe_ratio_ttm,
            discount_rate=discount_rate,
            mos=mos,
            valuation_method=valuation_method,
            big5_values=_all_big5,
            is_custom_growth=is_custom_growth,
        )
    except Exception as e:
        return AnalysisResult(
            ticker=tkr, company=getattr(fin, "company_name", "") or tkr,
            score=score, stock_price=getattr(fin, "current_price", None),
            verdict="Error", error=f"calculate_intrinsic_value: {type(e).__name__}: {e}"[:300],
        )

    value_price = res.get("intrinsic_value")
    mos_price = res.get("mos_price")
    growth_source = res.get("growth_source", "") or growth_source_hint
    method = res.get("method", "")

    # ---- 5. 25x guardrail (same rule both pages) ----
    error = ""
    if value_price is not None and not math.isfinite(value_price):
        value_price = None
        mos_price = None
        error = "Intrinsic value is non-finite (discarded)"
    elif (value_price is not None and fin.current_price and fin.current_price > 0 and not is_custom_growth):
        if value_price / fin.current_price > 25:
            value_price = None
            mos_price = None
            error = "Intrinsic value > 25x the market price (discarded)"
    elif value_price is None and _eps_gap_note:
        error = _eps_gap_note

    # ---- 6. Verdict ----
    verdict = _verdict_from_prices(fin.current_price, mos_price, value_price)

    _details = res.get("details") or {}
    _val_obj = _details.get("Value Price") if isinstance(_details, dict) else None
    future_pe = getattr(_val_obj, "future_pe", None) if _val_obj else None
    future_eps = getattr(_val_obj, "future_eps", None) if _val_obj else None
    future_price = getattr(_val_obj, "future_price", None) if _val_obj else None

    return AnalysisResult(
        ticker=tkr,
        company=getattr(fin, "company_name", "") or tkr,
        score=score,
        stock_price=getattr(fin, "current_price", None),
        value_price=value_price,
        mos_price=mos_price,
        verdict=verdict,
        growth_rate=growth_rate,
        growth_source=growth_source,
        method=method,
        error=error,
        transient=False,
        big5_values=big5_values_dict(big5),
        data_source=getattr(fin, "data_source", ""),
        is_ifrs=(getattr(fin, "taxonomy", "us-gaap") == "ifrs-full"),
        pe_ratio=getattr(fin, "pe_ratio_ttm", None),
        exchange=getattr(fin, "exchange", "") or "",
        sector=getattr(fin, "company_sector", "") or "",
        industry=getattr(fin, "company_industry", "") or "",
        market_cap=getattr(fin, "market_cap", None),
        future_pe=future_pe,
        future_eps=future_eps,
        future_price=future_price,
        discount_rate_used=discount_rate,
        horizon_years=(5 if str(time_horizon).startswith('5') else 10),
        current_eps=raw_eps,
        details=_details,
        fin=fin,
        big5=big5,
    )