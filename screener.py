"""Stock Screener — Uses built-in universe + MoatCheck deep analysis (No API Key Needed)."""

from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import threading
import time
import re

import pandas as pd
import streamlit as st
from data_provider import get_live_quote, get_ticker
from datetime import datetime, timedelta

from moatcheck import compute_big5, fetch
from moatcheck.valuation import _verdict_from_prices, get_model_growth, calculate_intrinsic_value, analyze_ticker_safe
from moatcheck.big5 import resolve_thresholds, big5_values_dict, METRIC_LABELS
from moatcheck.edgar import EdgarTransientError
from moatcheck.fetcher import FetchError
from moatcheck.tickerlist import (
    get_combined_tickers,
    get_us_stock_tickers,
    get_us_stock_universe,
    get_indian_stock_tickers,
)

from moatcheck.ml_features import compute_ml_features, predict_beat_sp500_prob
from data_provider import get_live_prices

import json
import joblib
from pathlib import Path

from log_setup import debug_log


SCREENER_DIR = Path("data/screener")
SCREENER_DIR.mkdir(parents=True, exist_ok=True)

SCREENER_CACHE = SCREENER_DIR / "screener_results.json"
SCREENER_TTL = 7 * 24 * 3600      # a successful analysis stays valid for 7 days (prices are refreshed every run)
ERROR_TTL = 3 * 24 * 3600         # a hard failure (no SEC filings / bad data) is re-tried after 3 days
CACHE_VERSION = 4                 # bump when scoring/valuation logic changes; older rows are recomputed
SAVE_EVERY = 50                   # write progress to disk every N finished tickers
UNIVERSE_CACHE = SCREENER_DIR / "screener_universe_v2.csv"      # v2: includes NASDAQ + quote type
_OLD_UNIVERSE_CACHE = SCREENER_DIR / "screener_universe_cache.csv"
UNIVERSE_CACHE_TTL = timedelta(days=7)
UNIVERSE_WORKERS = 4
UNIVERSE_MAX_BLANK = 0.10                      # more than this share of empty rows = incomplete list
UNIVERSE_RETRY_AFTER = timedelta(hours=1)      # how soon an incomplete list may be re-fetched
_INVALID_TICKERS = {"", "NAN", "NONE", "NULL", "NA", "N/A"}
SKIPPED_CACHE = SCREENER_DIR / "skipped_tickers.json"
SKIPPED_TTL = SCREENER_TTL  # 7 days


# Load the ML model (if it exists)
ML_MODEL_PATH = Path("data/moat_ml_model.pkl")
ML_MODEL = None
if ML_MODEL_PATH.exists():
    try:
        ML_MODEL = joblib.load(ML_MODEL_PATH)
    except Exception as e:
        print(f"⚠️ Could not load ML model: {e}")

from collections import deque
import math


def _load_skipped_cache() -> dict[str, dict]:
    if not SKIPPED_CACHE.exists():
        return {}
    try:
        data = json.loads(SKIPPED_CACHE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        now = time.time()
        return {
            safe_ticker(k): v
            for k, v in data.items()
            if isinstance(v, dict) and safe_ticker(k) and (now - v.get("at", 0) < SKIPPED_TTL)
        }
    except (json.JSONDecodeError, OSError):
        return {}

def _save_skipped_cache(skipped: dict[str, dict]) -> None:
    SKIPPED_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SKIPPED_CACHE.with_suffix(f".{os.getpid()}.tmp")
    with _CACHE_LOCK:
        tmp.write_text(json.dumps(dict(skipped)), encoding="utf-8")
        tmp.replace(SKIPPED_CACHE)

def safe_strip(val) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    if isinstance(val, str):
        return val.strip()
    return str(val).strip()

def safe_ticker(val) -> str:
    sym = safe_strip(val).upper()
    return "" if sym in _INVALID_TICKERS else sym

def interleave_universe(tickers: list[str], bands: int = 3) -> list[str]:
    """Round-robin across head/middle/end slices so tail tickers (e.g. Z*) aren't starved."""
    clean = [str(t).strip().upper() for t in tickers if str(t).strip()]
    if len(clean) <= bands or bands <= 1:
        return clean
    step = (len(clean) + bands - 1) // bands
    queues = [deque(clean[i:i + step]) for i in range(0, len(clean), step)]
    out: list[str] = []
    while any(queues):
        for q in queues:
            if q:
                out.append(q.popleft())
    return out


def iter_chunks(tickers: list[str], chunk_size: int = 300, stratified: bool = True):
    ordered = interleave_universe(tickers) if stratified else list(tickers)
    for i in range(0, len(ordered), max(1, chunk_size)):
        yield i // max(1, chunk_size) + 1, ordered[i:i + chunk_size]

DROPPED_CACHE = SCREENER_DIR / "dropped_tickers.csv"
def _log_dropped(ticker: str, company: str, reason: str) -> None:
    """Append a dropped ticker to the CSV for auditing."""
    try:
        DROPPED_CACHE.parent.mkdir(parents=True, exist_ok=True)
        # Check if file exists to write header
        write_header = not DROPPED_CACHE.exists()
        with open(DROPPED_CACHE, "a", encoding="utf-8") as f:
            if write_header:
                f.write("ticker,company,reason\n")
            # Clean company name to prevent CSV formatting issues
            safe_company = str(company).replace(",", " ").replace('"', '')
            f.write(f"{ticker},{safe_company},{reason}\n")
    except Exception:
        pass # Never crash the screener because of a logging error

# Yahoo exchange codes -> the names shown in the Exchange dropdown
EXCHANGE_DISPLAY = {
    "NSI": "NSE", "BSE": "BSE",
    "NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ", "NASDAQ": "NASDAQ",
    "NYQ": "NYSE", "NYSE": "NYSE", "PCX": "NYSE Arca", "ASE": "AMEX", "AMEX": "AMEX",
    "BTS": "BATS", "BATS": "BATS", "OQB": "OTC", "OQX": "OTC", "PNK": "OTC", "ICE": "ICE",
    "PNK": "PNK",
}

_WARRANT_UNIT_ALLOWLIST = {
    "NWSA", "NWS", "FOX", "FOXA", "LBRDA", "LBRDK", "FWONA", "FWONK",
    "LSXMA", "LSXMK", "SIRI", "TMUS", "VOD", "WBD", "DIS", "CMCSA",
}

_ADR_WORD_RE = re.compile(r"\b(adr|ads)\b", re.IGNORECASE)

_NON_OPERATING_KEYWORDS = (
    # Warrants, Rights, Units
    "warrant", "warrants", "rights offering", "subscription right",
    # Depositary Shares / ADRs
    "depositary share", "depositary shares", "depositary receipt", "depositary receipts", "american depositary",
    # Preferreds
    "preferred stock", "preferred share",
    # Funds, Trusts, ETFs
    "closed-end fund", "income fund", "bond fund", "municipal fund",
    # SPACs (Blank Check)
    "acquisition corp", "acquisition corporation", "acquisition company", "blank check",
    # Explicitly structured shell/holding vehicles
    #"holding corp", "holding company", "holdings corp",
    # Foreign Financial/Bank groups
    #"financial group", "bank ltd", "bank limited", "banco", "bancorp", "financial corp"
)

_NON_OPERATING_WORD_RE = re.compile(
    r"\b(?:etf|etns?|spac|adr|ads|rights?|units?|funds?)\b",
    re.IGNORECASE,
)

_PREFERRED_RE = re.compile(r"-P[A-Z0-9]*$")
_UNIT_WARRANT_RIGHT_RE = re.compile(r"^[A-Z]{4}[WRU]$")

def _skip_non_operating(
    ticker: str,
    company: str = "",
    quote_type: str = "",
    exclude_adr: bool = True,
) -> bool:
    t = (ticker or "").strip().upper()
    name = (company or "").strip().lower()
    qt = (quote_type or "").strip().upper()

    # 1. Indian tickers are always kept (if they made it this far)
    if t.endswith((".NS", ".BO")) or t in _WARRANT_UNIT_ALLOWLIST:
        return False

    # 1b. Drop preferred shares (e.g. NEE-PN, WRB-PF) and 5-letter warrants/rights/units (e.g. AENTW)
    if _PREFERRED_RE.search(t) or _UNIT_WARRANT_RIGHT_RE.match(t):
        return True
    
    # 2.Drop  Explicitly tagged ADRs
    if exclude_adr and "ADR" in qt:
        return True
    
     # 3. Drop anything that is NOT a common stock (ETFs, Funds, Indexes) Note: if qt is empty (Yahoo failed), we keep it and let the taxonomy check decide.
    if qt and qt not in ("EQUITY", ""):
        return True    
        
    # 4. Drop by non-operating keywords (Funds, SPACs, etc)
    if any(k in name for k in _NON_OPERATING_KEYWORDS):
        return True
    match = _NON_OPERATING_WORD_RE.search(name)
    if match:
        word = match.group(0).lower()
        if word in ("adr", "ads"):
            return exclude_adr
        return True
        
    return False

MIN_SCREENER_SCORE = 3.0   # Global floor: anything below this is dropped and never cached
MIN_MARKET_CAP = 500_000_000 # $500M: Drops micro-caps, OTC shells, and pump-and-dumps
MIN_MARKET_CAP_OTC = 50_000_000 # $50M: almost all OTC stocks are above this

def _fetch_meta(sym: str) -> dict:
    from data_provider import get_ticker
    import sys

    info = None
    last_err = None
    for attempt in range(4):
        try:
            info = get_ticker(sym).info or {}
            break
        except Exception as e:
            last_err = e
            throttled = "ratelimit" in type(e).__name__.lower() or "too many" in str(e).lower() or "429" in str(e)
            if not throttled:
                break
            time.sleep(2 ** attempt + 1)      # 2s, 3s, 5s, 9s

    if info is not None and (info.get("marketCap") or info.get("exchange")):
        last, prev = get_live_quote(sym)   # uses the same retry/fallback
        return {
            "ticker": sym,
            "company": info.get("longName") or info.get("shortName") or sym,
            "exchange": info.get("exchange") or "",
            "sector": info.get("sector") or "",
            "industry": info.get("industry") or "",
            "market_cap": info.get("marketCap") or 0,
            "quote_type": info.get("quoteType") or "",
            "price": last or info.get("currentPrice") or info.get("regularMarketPrice") or 0,
            "country": info.get("country") or "", 
        }
    
    # --- NEW: Log the failure and reason ---
    err_msg = str(last_err) if last_err else "empty response"
    # Print to stderr (red in terminal) so it doesn't mix with Streamlit's logs
    print(f"⚠️  [Universe Build] Failed {sym}: {err_msg}", file=sys.stderr)
    
    return {"ticker": sym, "company": sym, "exchange": "", "sector": "", "industry": "",
            "market_cap": 0, "quote_type": "", "price": 0, "country": ""}


def _blank_share(df: pd.DataFrame) -> float:
    """Share of rows with neither an exchange nor a market cap (Yahoo returned nothing for them)."""
    if df is None or df.empty:
        return 0
    no_exch = df["exchange"].fillna("").astype(str).str.strip() == ""
    no_cap = pd.to_numeric(df["market_cap"], errors="coerce").fillna(0) <= 0
    return float((no_exch & no_cap).mean())


def _seed_rows() -> dict[str, dict]:
    """Rows from earlier universe files that already have usable metadata (so a rebuild only
    fetches tickers it has never seen, or ones that failed last time)."""
    seed: dict[str, dict] = {}
    for path in (UNIVERSE_CACHE, _OLD_UNIVERSE_CACHE):
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path, dtype={"ticker": str}, keep_default_na=False)
        except Exception:
            continue
        if "quote_type" not in df.columns:
            df["quote_type"] = ""
        for r in df.to_dict(orient="records"):
            ok = (r.get("market_cap") or 0) > 0 or str(r.get("exchange") or "").strip()
            sym = safe_ticker(r.get("ticker"))
            if ok and sym and sym not in seed:
                seed[sym] = {k: ("" if pd.isna(v) else v) for k, v in r.items()}
    return seed

def _build_universe_cache(force: bool = False) -> pd.DataFrame:
    """Build or refresh the screener universe (sector, exchange, market cap, quote type)."""
    if not force and UNIVERSE_CACHE.exists():
        age = datetime.now() - datetime.fromtimestamp(UNIVERSE_CACHE.stat().st_mtime)
        cached = pd.read_csv(UNIVERSE_CACHE, dtype={"ticker": str}, keep_default_na=False)
        blank = _blank_share(cached)
        incomplete = blank > UNIVERSE_MAX_BLANK and age > UNIVERSE_RETRY_AFTER
        if age < UNIVERSE_CACHE_TTL and not incomplete:
            return cached

    with st.spinner("📊 Loading raw ticker list from SEC..."):
        raw = get_us_stock_universe()
        if isinstance(raw, pd.DataFrame):
            tickers = raw["ticker"].tolist() if "ticker" in raw.columns else raw.iloc[:, 0].tolist()
        else:
            tickers = list(raw)

    seed = {} if force else _seed_rows()
    todo = [t for t in tickers if t not in seed]
    st.info(f"Universe: {len(tickers):,} tickers ({len(tickers) - len(todo):,} reused, {len(todo):,} to fetch).")

    fetched: dict[str, dict] = {}
    if todo:
        progress = st.progress(0, text="Fetching metadata…")
        with ThreadPoolExecutor(max_workers=UNIVERSE_WORKERS) as ex:
            futs = {ex.submit(_fetch_meta, t): t for t in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    row = fut.result(timeout=120)
                except Exception:
                    t = futs[fut]
                    # ADD PRICE HERE
                    row = {"ticker": t, "company": t, "exchange": "", "sector": "", "industry": "",
                           "market_cap": 0, "quote_type": "", "price": 0}
                fetched[row["ticker"]] = row
                if i % 25 == 0 or i == len(todo):
                    progress.progress(i / len(todo), text=f"Fetched {i:,}/{len(todo):,}")
        progress.empty()

    # ADD PRICE TO COLS
    cols = ["ticker", "company", "exchange", "sector", "industry", "market_cap", "quote_type", "price", "country"]
    rows = [{c: (seed.get(t) or fetched.get(t) or {}).get(c, "") for c in cols} for t in tickers]
    df = pd.DataFrame(rows, columns=cols)
    UNIVERSE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = UNIVERSE_CACHE.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(UNIVERSE_CACHE)
    
    failed = sum(1 for t in todo if not (fetched.get(t) or {}).get("exchange") and not (fetched.get(t) or {}).get("market_cap"))
    if todo and failed / len(todo) > 0.10:
        st.warning(f"⚠️ {failed:,} of {len(todo):,} new tickers returned no metadata (Yahoo throttling?). "
                   "Click 'Rebuild universe cache' again later; only those tickers are re-fetched.")
    st.success(f"✅ Cached {len(df):,} tickers → {UNIVERSE_CACHE}")
    return df


_CACHE_LOCK = threading.Lock()


def _load_screener_cache() -> dict[str, dict]:
    if not SCREENER_CACHE.exists():
        return {}
    try:
        data = json.loads(SCREENER_CACHE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        return {
            safe_ticker(k): v
            for k, v in data.items()
            if isinstance(v, dict) and safe_ticker(k)
        }
    except (json.JSONDecodeError, OSError):
        return {}


def _save_screener_cache(cache: dict[str, dict]) -> None:
    """Atomic write (temp file + replace), so a stop mid-save can't corrupt the cache."""
    SCREENER_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SCREENER_CACHE.with_suffix(f".{os.getpid()}.tmp")
    with _CACHE_LOCK:
        snapshot = dict(cache)
        payload = json.dumps(snapshot)
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(SCREENER_CACHE)

def score_from_values(vals: dict | None, thresholds: dict | None, time_horizon: str = "10y") -> float | None:
    from moatcheck.big5 import Big5Result, MetricResult, _windows_for

    if not vals:
        return None

    windows = _windows_for(time_horizon)

    def mk(key: str) -> MetricResult:
        v = vals.get(key) or {}
        return MetricResult(
            label=METRIC_LABELS[key],
            values={w: v.get(str(w)) for w in windows},
            passes=False,
        )

    b = Big5Result(
        roic=mk("roic"), sales=mk("sales"), eps=mk("eps"), equity=mk("equity"), fcf=mk("fcf"),
        cash_conversion=mk("cash_conversion") if "cash_conversion" in vals else None,
        discount_fcf=mk("discount_fcf") if "discount_fcf" in vals else None,
        discount_np=mk("discount_np") if "discount_np" in vals else None,
        thresholds=resolve_thresholds(thresholds),
        time_horizon=time_horizon,
    )
    return b.wonderfulness(time_horizon=time_horizon).overall


def _cache_entry_valid(entry: dict | None, now: float) -> bool:
    if not entry or entry.get("v") != CACHE_VERSION:
        return False
    row = entry.get("row") or {}
    ttl = ERROR_TTL if row.get("error") else SCREENER_TTL
    return now - entry.get("cached_at", 0) < ttl

def _row_to_dict(r: ScreenerRow) -> dict:
    return {
        "company": r.company, "ticker": r.ticker, "score": r.score,
        "stock_price": r.stock_price, "value_price": r.value_price,
        "mos_price": r.mos_price, "verdict": r.verdict,
        "pe_ratio": r.pe_ratio, "exchange": r.exchange,
        "sector": r.sector, "industry": r.industry,
        "market_cap": r.market_cap, "error": r.error,
        "big5_values": r.big5_values,
        "growth_info": r.growth_info,
        "ml_score": r.ml_score,
    }


def _row_from_dict(d: dict) -> ScreenerRow:
    """Reconstruct a ScreenerRow, coercing numeric fields to float."""
    def _f(v):
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return float(v)
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    return ScreenerRow(
        company=d.get("company", ""),
        ticker=d.get("ticker", ""),
        score=_f(d.get("score")),
        stock_price=_f(d.get("stock_price")),
        value_price=_f(d.get("value_price")),
        mos_price=_f(d.get("mos_price")),
        verdict=d.get("verdict", "Unknown"),
        pe_ratio=_f(d.get("pe_ratio")),
        exchange=d.get("exchange"),
        sector=d.get("sector"),
        industry=d.get("industry"),
        market_cap=_f(d.get("market_cap")),
        error=d.get("error"),
        big5_values=d.get("big5_values"),
        growth_info=d.get("growth_info"),
        ml_score=d.get("ml_score"),
    )

# ==================== CONFIGURATION ====================
DEFAULT_MAX_WORKERS = 5           # total concurrent fetches (processes x threads)
PROCESS_MIN_BATCH = 150           # below this, threads in one process are quicker than starting workers
THREADS_PER_PROCESS = 4
DEFAULT_MAX_CANDIDATES = 100

# Filter Options
MARKET_CAP_RANGES = {
    "All Sizes": (0, float("inf")),
    "Micro Cap": (0, 300_000_000),
    "Small Cap": (300_000_000, 2_000_000_000),
    "Mid Cap": (2_000_000_000, 10_000_000_000),
    "Large Cap": (10_000_000_000, 100_000_000_000),
    "Mega Cap": (100_000_000_000, float("inf")),
}

EXCHANGES = ["All Exchanges", "NYSE", "NASDAQ", "AMEX", "BATS", "OTC", "NSE", "BSE", "ICE", "PNK"]

SECTORS = [
    "All Sectors",
    "Technology",
    "Financial Services",
    "Healthcare",
    "Consumer Cyclical",
    "Consumer Defensive",
    "Industrials",
    "Energy",
    "Real Estate",
    "Utilities",
    "Communication Services",
    "Basic Materials",
]


# ==================== DATA CLASSES ====================
@dataclass
class ScreenerRow:
    company: str
    ticker: str
    score: float | None
    stock_price: float | None
    value_price: float | None
    mos_price: float | None
    verdict: str
    pe_ratio: float | None = None
    exchange: str | None = None
    week52_high: float | None = None
    week52_low: float | None = None
    sector: str | None = None
    industry: str | None = None
    market_cap: float | None = None
    error: str | None = None
    transient: bool = False    # SEC/Yahoo hiccup: retry, never cache
    big5_values: dict | None = None   # growth numbers per metric/window (independent of thresholds)
    growth_info: str | None = None
    ml_score: float | None = None


_VERDICT_COLORS = {
    "BARGAIN BUY": "background-color: #0d3d1f; color: #00E676;",
    "BUY": "background-color: #1e4620; color: #b6f0b6;",
    "WATCH": "background-color: #4a3a1e; color: #f0d8a6;",
    "AVOID": "background-color: #4b1e1e; color: #f0b6b6;",
    "Unknown": "background-color: #2a2a2a; color: #9aa0a6;",
    "Error": "background-color: #4b1e1e; color: #f0b6b6;",
}


# ==================== HELPERS ====================
def _currency_symbol(ticker: str) -> str:
    """Return the currency symbol for a ticker based on its suffix."""
    t = (ticker or "").upper()
    if t.endswith(".NS") or t.endswith(".BO"):
        return "₹"
    return "$"


def fmt_price(v: float | None, ticker: str = "") -> str:
    """Format a per-share price with the correct currency symbol."""
    if v is None:
        return "n/a"
    symbol = _currency_symbol(ticker)
    return f"{symbol}{v:,.2f}"


def fmt_money(v: float | None, ticker: str = "") -> str:
    if v is None:
        return "n/a"
    symbol = _currency_symbol(ticker)
    if abs(v) >= 1e12:
        return f"{symbol}{v / 1e12:.2f}T"
    if abs(v) >= 1e9:
        return f"{symbol}{v / 1e9:.2f}B"
    if abs(v) >= 1e6:
        return f"{symbol}{v / 1e6:.2f}M"
    return f"{symbol}{v:,.2f}"

# ==================== LOAD UNIVERSE (NO API KEY) ====================
@st.cache_data(ttl=3600, show_spinner=False)
def load_stock_universe(exclude_adr: bool = True) -> pd.DataFrame:
    """Load the enriched stock universe: exchange names normalized to the dropdown values and
    funds / ETFs / warrants / rights / units / trusts (and optionally ADRs) removed.
    
    Note: Foreign filers (IFRS) are NOT dropped here. They are dropped in analyze_ticker()
    after fetching their SEC taxonomy, which is the only reliable way to identify them.
    """
    
    # Clear the old log so we only see drops from this run
    if DROPPED_CACHE.exists():
        try: 
            DROPPED_CACHE.unlink()
        except: 
            pass

    df = _build_universe_cache(force=False).copy()
    df["exchange"] = (
        df["exchange"]
        .fillna("")
        .astype(str)
        .map(lambda x: EXCHANGE_DISPLAY.get(safe_strip(x).upper(), safe_strip(x)))
    )
    
    valid_indices = []
    
    for idx, row in df.iterrows():
        ticker = str(row.get("ticker", ""))
        company = str(row.get("company", ""))

        # FIX: Treat NaN/None quote types as empty strings
        qt = str(row.get("quote_type", "")).strip().upper()
        if qt.lower() in ("nan", "none"):
            qt = ""
        
        # 1. Quote Type Filter (ETFs, Funds, Indexes)
        if qt and qt.upper() not in ("EQUITY", ""):
            _log_dropped(ticker, company, f"QuoteType is {qt}")
            continue
            
        # 2. Non-Operating Keyword Filter (SPACs, Funds, Trusts, etc.)
        if _skip_non_operating(ticker, company, qt, exclude_adr=exclude_adr):
            name_lower = company.lower()
            reason = "Non-operating/SPAC/Fund"
            
            if any(k in name_lower for k in _NON_OPERATING_KEYWORDS):
                reason = "Non-operating keyword"
            elif exclude_adr and _ADR_WORD_RE.search(name_lower):
                reason = "ADR in name"
            elif "ADR" in qt.upper():
                reason = "QuoteType is ADR"
            
            _log_dropped(ticker, company, reason)
            continue
            
        # If it survived all filters, keep it
        valid_indices.append(idx)
        
    df = df.loc[valid_indices].copy()
    df["market_cap"] = pd.to_numeric(df["market_cap"], errors="coerce").fillna(0)
    return df.reset_index(drop=True)

# ==================== DEEP ANALYSIS ====================
def big5_eps_growth(big5) -> float | None:
    windows = big5.eps.values
    stable = [v for w, v in windows.items() if w in (5, 3, 10) and v is not None]
    if stable:
        stable.sort()
        n = len(stable)
        if n % 2:
            return stable[n // 2]
        return (stable[n // 2 - 1] + stable[n // 2]) / 2
    one = windows.get(1)
    return one if one is not None else None


def positive_eps(fin) -> float | None:
    """Return a plausible per-share EPS, or None if the data looks corrupted."""
    if fin.eps.empty:
        return None

    eps_ttm = float(fin.eps.iloc[-1])
    if eps_ttm > 0:
        if fin.current_price and fin.current_price > 0:
            # Tightened: a real per-share EPS is never more than 50% of the
            # stock price (that would be a P/E below 2, essentially impossible).
            if abs(eps_ttm) / fin.current_price > 0.5:
                return None
        return eps_ttm

    positive_history = fin.eps[fin.eps > 0]
    if positive_history.empty:
        return None

    candidate = float(positive_history.tail(3).mean())
    if fin.current_price and fin.current_price > 0:
        if abs(candidate) / fin.current_price > 0.5:
            return None
    return candidate


def verdict_price(current: float | None, mos: float | None, value: float | None) -> str:
    if current is None or mos is None or value is None or value <= 0 or mos <= 0:
        return "Unknown"
    if current <= mos * 0.5:
        return "BARGAIN BUY"
    if current <= mos:
        return "BUY"
    if current <= value:
        return "WATCH"
    return "AVOID"

def _is_transient_err(exc: Exception | str | None, *, explicit: bool = False) -> bool:
    if explicit:
        return True
    if exc is None:
        return False
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower() if not isinstance(exc, str) else ""
    msg = (exc if isinstance(exc, str) else str(exc)).lower()
    return (
        "ratelimit" in name
        or "429" in msg
        or "too many requests" in msg
        or "rate limit" in msg
        or "throttl" in msg
        or "timed out" in msg
        or "timeout" in msg
        or "503" in msg
        or "service unavailable" in msg
    )

def _error_row(ticker: str, err: Exception, transient: bool) -> ScreenerRow:
    """ Row for a failed analysis, with whatever basic Yahoo info is available.
    Deliberately does NOT call Yahoo. Failures cluster around throttling windows,
    and re-querying .info for every failed ticker fires extra requests exactly
    when Yahoo is least willing to serve them — extending the window and slowing
    the rest of the batch. The error message already identifies the security; the
    error expander only needs ticker + error text.
    """
    return ScreenerRow(
        company=ticker,
        ticker=ticker,
        score=None,
        stock_price=None,
        value_price=None,
        mos_price=None,
        verdict="Retry" if transient else "Error",
        error=str(err)[:300],
        transient=transient,
    )

def analyze_ticker(
    ticker: str,
    thresholds: dict | None,
    time_horizon: str = "10y",
    discount_rate: float = 0.15,
    mos: float = 0.5,
) -> ScreenerRow | None:
    """Full MoatCheck analysis — thin wrapper over analyze_ticker_safe().

    Keeps the Screener-specific behaviors:
      - returns None for IFRS filers / low-score tickers (so they don't enter
        the results table)
      - returns a _error_row for transient (retry) / fetch failures
      - everything else maps AnalysisResult -> ScreenerRow
    """
    res = analyze_ticker_safe(
        ticker,
        time_horizon=time_horizon,
        discount_rate=discount_rate,
        mos=mos,
        valuation_method="model",
        thresholds=thresholds,
        include_ml=True,
        light=True,
        persist=False,
    )

    # 1. IFRS filer — drop (preserved from the old Screener behavior)
    # is_ifrs is always False today (financials has no taxonomy), so this is
    # the same no-op it has always been.
    if getattr(res, "is_ifrs", False):
        _log_dropped(ticker, res.company or ticker, "Foreign Filer (IFRS)")
        return None

    # 2. Transient failure — surface as Retry row (not cached)
    if res.transient:
        return ScreenerRow(
            company=ticker, ticker=ticker,
            score=None, stock_price=None, value_price=None, mos_price=None,
            verdict="Retry",
            error=(res.error or "")[:300],
            transient=True,
        )

    # 2b. Missing price — Yahoo metadata failed (throttle / empty .info). analyze_ticker_safe computes a score from EDGAR and returns transient=False,
    # so the row would otherwise fall through to branch 5 and be cached with stock_price=None / pe_ratio=None.
    if res.stock_price is None:
        res_transient = bool(getattr(res, "transient", False))
        res_err = str(getattr(res, "error", "") or "")
        is_throttle = _is_transient_err(res_err, explicit=res_transient)
        err_msg = (
            ("missing price (Yahoo throttle?)" if _is_transient_err(getattr(res, "error", ""), explicit=bool(getattr(res, "transient", False))) else (str(getattr(res, "error", "") or "") or "missing price (no quote/statements)"))
            if is_throttle
            else (res_err or "missing price (no quote/statements)")
        )
        debug_log.warning(
            "RETRY_MISSING_PRICE ticker=%s score=%s pe=%s ml_score=%s px=%s mos=%s val=%s ex=%r verdict=%r transient=%s is_throttle=%s err=%r",
            ticker,
            getattr(res, "score", None), getattr(res, "pe_ratio", None), getattr(res, "ml_score", None),
            getattr(res, "stock_price", None), getattr(res, "mos_price", None), getattr(res, "value_price", None),
            getattr(res, "exchange", None), getattr(res, "verdict", None), res_transient, is_throttle, err_msg,
        )
        return ScreenerRow(
            company=ticker, ticker=ticker,
            score=None, stock_price=None, value_price=None, mos_price=None,
            verdict="Retry" if is_throttle else "Error",
            error=err_msg,
            transient=is_throttle,
        )
    
    # 3. ML score via the 14-feature model ---
    ml_score = None
    try:
        # Res may expose fin / big5 if analyze_ticker_safe passes them through;
        # otherwise fall back to a fresh fetch (slower, but correct).
        _fin = getattr(res, "fin", None)
        _big5 = getattr(res, "big5", None)
        if _fin is None or _big5 is None:
            _fin = fetch(ticker, light=True, persist=False) # <-- full yf_fetch
            _big5 = compute_big5(_fin) if _fin is not None else None
        _pe = getattr(res, "pe_ratio", None) or getattr(_fin, "pe_ratio_ttm", None)
        if _fin is not None and _big5 is not None and _pe is not None:
            # Fetch 10y price history for the P/E-vs-history features
            price_hist = None
            try:
                import yfinance as yf
                hist = yf.Ticker(ticker).history(period="10y")
                if not hist.empty:
                    hist.index = hist.index.tz_localize(None)
                    price_hist = hist["Close"].dropna().sort_index()
            except Exception:
                price_hist = None

            feats = compute_ml_features(_fin, _big5, _pe, price_history=price_hist)
            ml_score = predict_beat_sp500_prob(feats) * 100  # 0-100 for display
    except Exception as e:
        print(f"[ml_score] {ticker}: {type(e).__name__}: {e}")
        ml_score = None

    # 4. Hard failure with no score — Error row
    if res.score is None:
        return ScreenerRow(
            company=res.company or ticker,
            ticker=res.ticker or ticker,
            score=None,
            stock_price=res.stock_price,
            value_price=None,
            mos_price=None,
            verdict="Error",
            error=(res.error or "")[:300],
            transient=False,
        )

    # 4. Score cutoff — drop low-quality tickers (no Screener row)
    if res.score < MIN_SCREENER_SCORE:
        return None

    # 5. Success — map AnalysisResult -> ScreenerRow
    exch = None
    if res.exchange:
        exch = EXCHANGE_DISPLAY.get(str(res.exchange).upper(), res.exchange)
    t_up = ticker.upper()
    if t_up.endswith(".NS"):
        exch = "NSE"
    elif t_up.endswith(".BO"):
        exch = "BSE"

    # growth_info: same format the old Screener produced ("g=X.X% | Source")
    _g_rate = res.growth_rate
    _g_src = res.growth_source or ""
    _g_txt = f"g={_g_rate * 100:.1f}%" if _g_rate is not None else "g=n/a"
    if "Fallback" in _g_src:
        _g_txt = f"{_g_txt} | {_g_src}"

    # final_error: same format as the old Screener — error text + growth info
    if res.error:
        final_error = f"{res.error} | {_g_txt}"
    else:
        final_error = None

    return ScreenerRow(
        company=res.company or ticker,
        ticker=res.ticker or ticker,
        score=res.score,
        stock_price=res.stock_price,
        value_price=res.value_price,
        mos_price=res.mos_price,
        verdict=res.verdict,
        pe_ratio=res.pe_ratio if hasattr(res, "pe_ratio") else None,
        exchange=exch,
        sector=res.sector if hasattr(res, "sector") else None,
        industry=res.industry if hasattr(res, "industry") else None,
        market_cap=res.market_cap if hasattr(res, "market_cap") else None,
        error=final_error,
        big5_values=res.big5_values,
        growth_info=_g_txt,
        ml_score=ml_score,
    )


def _worker_init(sec_rate: float) -> None:
    """Runs once in each worker process: quiet warnings and take this process's SEC rate share."""
    import warnings
    import logging
    warnings.filterwarnings("ignore")
    # ADD THESE TWO LINES
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    logging.getLogger("urllib3").setLevel(logging.CRITICAL)

    # Disable yfinance_cache in worker processes — yfc is not safe to share across
    # concurrent workers and returns empty .info for cold-cache tickers.
    from data_provider import disable_yfinance_cache
    disable_yfinance_cache()
    
    from moatcheck.fetcher import set_yf_rate
    set_yf_rate(1.0)     # per worker; 5 workers x 0.5 = 2.5 req/s total
    from moatcheck.edgar import set_sec_rate

    from moatcheck.edgar import set_sec_rate
    set_sec_rate(sec_rate)


def _analyze_chunk(tickers: list[str], thresholds: dict | None, threads: int, time_horizon: str = "10y", discount_rate: float = 0.15, mos: float = 0.5,) -> list[ScreenerRow]:
    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        return list(ex.map(lambda t: analyze_ticker(t, thresholds, time_horizon=time_horizon,discount_rate=discount_rate, mos=mos,), tickers))


def deep_analyze_ticker(ticker: str, thresholds_tuple: tuple) -> ScreenerRow:
    """Backward-compatible wrapper (takes the hashable thresholds tuple)."""
    return analyze_ticker(ticker, dict(thresholds_tuple) if thresholds_tuple else None)

def refresh_prices(rows: list[ScreenerRow], chunk: int = 50) -> int:
    """Replace each row's price with the latest close and recompute its verdict.

    Cached rows are up to 7 days old and Yahoo's `info` price can lag by days, so the
    verdict (price vs MOS) must not come from them. Consumes the dict returned by
    `get_live_prices()` (`{symbol: (last, prev, date, ...)}`). Rows whose lookup fails
    keep their previous price. Returns the number of rows updated.
    """
    def _norm_sym(sym: str | None) -> str:
        return (sym or "").strip().upper()

    # Only stocks with a valuation need a fresh price (their verdict is price vs MOS).
    targets = [r for r in rows if r.error is None and r.value_price and r.mos_price]
    by_sym: dict[str, ScreenerRow] = {}
    for r in targets:
        k = _norm_sym(r.ticker)
        if k and k not in by_sym:
            by_sym[k] = r

    syms = list(by_sym)
    if not syms:
        return 0

    def _one(part: list[str]) -> int:
        part_norm = [_norm_sym(s) for s in part if _norm_sym(s)]
        if not part_norm:
            return 0
        try:
            prices = get_live_prices(part_norm)
        except Exception as e:            
            debug_log.error("REFRESH_PRICES_ERR chunk_size=%d err=%r", len(part_norm), type(e).__name__, e)
            return 0
        if not isinstance(prices, dict) or not prices:
            debug_log.error("REFRESH_PRICES_ERR chunk_size=%d Yahoo returned nothing", len(part_norm))
            return 0

        prices_norm = {_norm_sym(k): v for k, v in prices.items() if _norm_sym(k)}
        n = 0
        now_ts = pd.Timestamp.now(tz="UTC").tz_localize(None)
        for sym in part_norm:
            entry = prices_norm.get(sym)
            r = by_sym.get(sym)
            if r is None:
                continue
            if not isinstance(entry, (tuple, list)):
                debug_log.debug("REFRESH_SKIP sym=%s reason=bad_entry entry=%r", sym, entry)
                continue
            try:
                px = float(entry[0])
                dt = pd.Timestamp(entry[2])
            except (TypeError, ValueError, IndexError) as exc:
                debug_log.debug("REFRESH_SKIP sym=%s reason=parse_err entry=%r err=%r", sym, entry, exc)
                continue
            if pd.isna(dt) or px <= 0:
                debug_log.debug("REFRESH_SKIP sym=%s reason=invalid_px_or_dt px=%r dt=%r", sym, px, dt)
                continue
            if dt.tzinfo is None:
                dt = dt.tz_localize("UTC")
            else:
                dt = dt.tz_convert("UTC")
            dt_naive = dt.tz_localize(None)
            if (now_ts - dt_naive).days > 7:
                debug_log.debug("REFRESH_SKIP sym=%s reason=stale px=%r dt=%r now_ts=%r", sym, px, dt_naive, now_ts)
                continue

            r.stock_price = px
            r.verdict = verdict_price(px, r.mos_price, r.value_price)
            n += 1
        return n    
    chunks = [syms[i:i + chunk] for i in range(0, len(syms), chunk)]
    with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as ex:
        return sum(ex.map(_one, chunks))


def deep_analyze_batch(
    tickers: list[str],
    max_workers: int = DEFAULT_MAX_WORKERS,
    show_live: bool = True,
    thresholds: dict | None = None,
    time_horizon: str = "10y",
    discount_rate: float = 0.15,
    mos: float = 0.5,
) -> list[ScreenerRow]:
    """Analyze tickers in parallel with live results, periodic saves and one retry pass for
    transient failures. Cached rows are reused only if their thresholds and version match."""
    
    if not tickers:
        return []

    from data_provider import disable_yfinance_cache
    disable_yfinance_cache()
    
    # NEW: lower Yahoo request rate (per worker process); parent/thread fallback uses this too
    from moatcheck.fetcher import set_yf_rate
    set_yf_rate(1.0)

    debug_log.info("=" * 70)
    debug_log.info("SCREENER_RUN_START tickers=%d workers=%d horizon=%s discount=%.2f mos=%.2f",
                   len(tickers), max_workers, time_horizon, discount_rate, mos)
    debug_log.info("=" * 70)

    now = time.time()
    cache = {k: v for k, v in _load_screener_cache().items() if _cache_entry_valid(v, now)}   # drops stale/old-format rows
    skipped_cache = _load_skipped_cache()
    new_skipped = dict(skipped_cache)

    to_run: list[str] = []
    from_cache: list[ScreenerRow] = []
    for t in tickers:
        entry = cache.get(t)
        if entry:
            row = _row_from_dict(entry["row"])
            if row.big5_values:                      # re-score under the CURRENT thresholds
                row.score = score_from_values(row.big5_values, thresholds, time_horizon=time_horizon)
            from_cache.append(row)
        elif t in skipped_cache:
            continue  # already evaluated recently (IFRS or score < MIN_SCREENER_SCORE)
        else:
            to_run.append(t)

    cached_tickers = {r.ticker for r in from_cache}
    def _finish(rows_: list[ScreenerRow]) -> list[ScreenerRow]:
        stale_cached = [r for r in rows_ if r.ticker in cached_tickers]
        if stale_cached:
            n = refresh_prices(stale_cached)
            debug_log.info("BATCH_SUMMARY total=%d errors=%d retry=%d missing_ml=%d updated_prices=%d",len(rows_),sum(1 for r in rows_ if r.error),sum(1 for r in rows_ if getattr(r, "verdict", None) == "Retry" or getattr(r, "transient", False)),sum(1 for r in rows_ if getattr(r, "ml_score", None) is None),n,)
            if n:
                st.caption(f"💲 Refreshed latest prices for {n:,} cached stocks")
        rows_.sort(key=lambda r: (r.score is None, -(r.score or 0)))
        return rows_

    if not to_run:
        st.info("✅ All results loaded from cache")
        return _finish(list(from_cache))

    st.write(f"🔄 Deep analysis of **{len(to_run):,}** of {len(tickers):,} stocks " f"({len(from_cache):,} reused from cache)...")
    debug_log.info("SCREENER_RUN_START total=%d to_run=%d from_cache=%d workers=%d", len(tickers), len(to_run), len(from_cache), max_workers)

    live_container = st.empty() if show_live else None
    results: list[ScreenerRow] = []
    total = len(to_run)
    progress_bar = st.progress(0)
    status_text = st.empty()
    new_cache = dict(cache)
    since_save = 0

    _last_csv_flush = 0.0
    def _store(row: ScreenerRow) -> None:
        nonlocal since_save, _last_csv_flush
        sym = safe_ticker(row.ticker)
        if not sym:
            debug_log.warning("CACHE_SKIP invalid ticker=%r verdict=%s", row.ticker, row.verdict)
            return
        if row.transient:
            debug_log.info("CACHE_SKIP ticker=%s reason=transient verdict=%s err=%r", sym, row.verdict, (row.error or "")[:120])
            return                       # never cache a hiccup
        new_cache[sym] = {"cached_at": time.time(), "v": CACHE_VERSION, "row": _row_to_dict(row)}
        since_save += 1
        if since_save >= SAVE_EVERY:
            _save_screener_cache(new_cache)
            since_save = 0

            # Flush partial CSV at most once every 30s so a kill still leaves recent results on disk.
            now_m = time.monotonic()
            if now_m - _last_csv_flush >= 30.0:
                _last_csv_flush = now_m
                partial_rows = [
                    _row_from_dict(v["row"])
                    for v in new_cache.values()
                    if isinstance(v, dict) and isinstance(v.get("row"), dict)
                ]
                if partial_rows:
                    partial_meta = {
                        "finished_at": datetime.now().isoformat(timespec="seconds"),
                        "partial": True,
                        "n_cached": len(partial_rows),
                        "settings": {"size": "All Sizes", "exchange": "All Exchanges", "sectors": [], "include_india": False},
                        "thresholds_pct": {},}
                    if not save_results(partial_rows, partial_meta):
                        debug_log.warning("PARTIAL_CSV_LOCKED path=%s", RESULTS_CSV)
    
    def _good_count() -> int:
        return sum(1 for r in results if r.error is None)
    
    def _show_live() -> None:
        good = sorted([r for r in results if r.error is None], key=lambda x: -(x.score or 0))
        if not good:
            live_container.info(f"⏳ Waiting for first results... ({_good_count()} good)")
            return
        df_live = pd.DataFrame([
            {
                "Company": r.company[:30] + "..." if len(r.company) > 30 else r.company,
                "Ticker": r.ticker,
                "Score": f"{_safe_float(r.score):.1f}/10" if _safe_float(r.score) is not None else "n/a",
                "Price": fmt_price(_safe_float(r.stock_price), r.ticker),
                "Value": fmt_price(_safe_float(r.value_price), r.ticker),
                "MOS Price": fmt_price(_safe_float(r.mos_price), r.ticker),
                "Verdict": r.verdict,
            }
            for r in good[:20]
        ])
        live_container.dataframe(
            df_live.style.apply(lambda row: [_VERDICT_COLORS.get(row["Verdict"], "")] * len(row), axis=1),
            use_container_width=True, hide_index=True, height=min(400, 25 * len(df_live) + 40),
        )


    
    processed_count = 0
    def _record(row: ScreenerRow, out: list, label: str) -> None:
        nonlocal processed_count
        processed_count += 1
        out.append(row)
        results.append(row)
        _store(row)
        
        if processed_count % 5 == 0 or processed_count == total:
            progress_bar.progress(min(1, processed_count / total))
            status_text.text(f"{label}: {processed_count}/{total} - Found {_good_count()} good stocks (Last: {row.ticker})")
        if show_live and live_container is not None and processed_count % 25 == 0:
            _show_live()

    def _run_threads(batch: list[str], workers: int, label: str, out: list) -> None:
        nonlocal processed_count
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futs = {
                executor.submit(
                    analyze_ticker, t, thresholds,
                    time_horizon=time_horizon, discount_rate=discount_rate, mos=mos,
                ): t
                for t in batch
            }
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    row = fut.result(timeout=120)
                    if row is not None:
                        _record(row, out, label)
                    else:
                        sym = safe_ticker(t)
                        if sym:
                            new_skipped[sym] = {"at": time.time(), "reason": "filtered_or_low_score"}
                        processed_count += 1
                        if processed_count % 5 == 0 or processed_count == total:
                            progress_bar.progress(min(1, processed_count / total))
                            status_text.text(f"{label}: {processed_count}/{total} - Found {_good_count()} good stocks (Skipped {t})")
                except Exception as e:
                    msg = str(e).lower()
                    is_transient = (
                        isinstance(e, TimeoutError)   or "429" in msg
                        or "too many requests" in msg or "rate limit" in msg
                        or "ratelimit" in type(e).__name__.lower())
                    debug_log.error("THREAD_TICKER_ERR ticker=%s transient=%s err_type=%s err=%r", t, is_transient, type(e).__name__, e)
                    row = _error_row(t, e, transient=is_transient)
                    _record(row, out, label)

    def _run_processes(batch: list[str], workers: int, label: str, out: list) -> None:
            nonlocal processed_count
            """Worker processes (real CPU parallelism) each running several fetch threads."""
            from concurrent.futures import ProcessPoolExecutor

            procs = max(2, min((os.cpu_count() or 4) - 2, -(-workers // THREADS_PER_PROCESS), 12))
            threads = max(2, -(-workers // procs))
            chunks = [batch[i:i + 12] for i in range(0, len(batch), 12)]
            with ProcessPoolExecutor(max_workers=procs, initializer=_worker_init, initargs=(8 / procs,)) as ex:
                futs = {
                    ex.submit(_analyze_chunk, c, thresholds, threads, time_horizon, discount_rate, mos): c
                    for c in chunks
                }
                for fut in as_completed(futs):
                    c = futs[fut]
                    try:
                        chunk_rows = fut.result(timeout=300)
                    except Exception as e:
                        is_transient = _is_transient_err(e)
                        debug_log.error("PROC_CHUNK_ERR chunk_size=%d transient=%s err=%r", len(c), is_transient, e)
                        for t in c:
                            _record(_error_row(t, e, transient=is_transient), out, label)
                        continue

                    for row in chunk_rows:
                        if row is not None:
                            _record(row, out, label)
                        else:
                            sym = safe_ticker(t)
                            if sym:
                                new_skipped[sym] = {"at": time.time(), "reason": "filtered_or_low_score"}
                            processed_count += 1
                            if processed_count % 5 == 0 or processed_count == total:
                                progress_bar.progress(min(1, processed_count / total))
                                status_text.text(f"{label}: {processed_count}/{total} - Found {_good_count()} good stocks")

    def _hydrate_missing_prices(rows: list[ScreenerRow]) -> list[ScreenerRow]:
        missing_px = [
            r.ticker for r in rows
            if r.stock_price is None and r.score is not None
        ]
        if not missing_px:
            return rows

        try:
            from data_provider import get_live_prices
            live_map = get_live_prices(missing_px)
        except Exception as e:
            debug_log.warning("HYDRATE_PRICES_ERR count=%d err=%r", len(missing_px), e)
            return rows

        for r in rows:
            if r.stock_price is None and r.ticker in live_map:
                last_px = float(live_map[r.ticker][0])
                if last_px > 0:
                    r.stock_price = last_px
                    r.transient = False
                    if r.verdict == "Retry":
                        r.verdict = _verdict_from_prices(r.stock_price, r.mos_price, r.value_price)
                        r.error = ""
        return rows


    def _run_pass(batch: list[str], workers: int, label: str) -> list[ScreenerRow]:
        out: list[ScreenerRow] = []
        if len(batch) >= PROCESS_MIN_BATCH:
            try:
                _run_processes(batch, workers, label, out)
                has_transient = any(getattr(r, "transient", False) for r in out)
                return out if has_transient else _hydrate_missing_prices(out)
            except Exception as e:  # pool could not start or broke: finish with threads
                debug_log.info("PROCESS_POOL_FALLBACK label=%s err=%s", label, e)
                st.caption(f"Process pool unavailable ({type(e).__name__}: {e}); continuing with threads.")
                out.clear()
        done = {r.ticker for r in out}
        _run_threads([t for t in batch if t not in done], workers, label, out)
        has_transient = any(getattr(r, "transient", False) for r in out)
        return out if has_transient else _hydrate_missing_prices(out)

    try:
        processed_count = 0
        chunk_size = 150
        pause_sec = 45.0
        max_429_rate = 0.15
        safe_workers = max(1, min(int(max_workers or 3), 4))

        chunks = list(iter_stratified_chunks(to_run, chunk_size=chunk_size, bands=3, stratified=True))
        first = []
        throttled_abort = False

        for c_idx, batch in chunks:
            c_label = f"Analyzing ({c_idx}/{len(chunks)})"
            c_rows = _run_pass(batch, safe_workers, c_label) or []
            first.extend(c_rows)

            c_transient = sum(1 for r in c_rows if getattr(r, "transient", False))
            _save_screener_cache(new_cache)

            debug_log.info(
                "UI_CHUNK_DONE chunk=%d/%d size=%d done=%d transient=%d",
                c_idx, len(chunks), len(batch), len(c_rows), c_transient,
            )

            if should_trip_circuit_breaker(c_transient, len(batch), max_rate=max_429_rate):
                throttled_abort = True
                debug_log.warning(
                    "UI_CIRCUIT_BREAKER chunk=%d/%d transient=%d/%d",
                    c_idx, len(chunks), c_transient, len(batch),
                )
                break

            if c_idx < len(chunks) and pause_sec > 0:
                status_text.text(f"Cooling down {int(pause_sec)}s after chunk {c_idx}/{len(chunks)}...")
                time.sleep(pause_sec)

        debug_log.info(
            "BATCH_PASS done=%d total=%d transient=%d error=%d missing_price=%d aborted=%s",
            len(first), total,
            sum(1 for r in first if r.transient),
            sum(1 for r in first if r.error and not r.transient),
            sum(1 for r in first if r.stock_price is None and not r.transient and not r.error),
            throttled_abort,
        )

        retry = [] if throttled_abort else [r.ticker for r in first if r.transient]
        if retry and len(retry) > 0.5 * len(first):
            debug_log.warning("RETRY_SKIPPED transient=%d/%d (looks like throttling)", len(retry), len(first))
            retry = []

        if retry:
            MAX_RETRY_TICKERS = 30
            retry_batch = retry[:MAX_RETRY_TICKERS]
            if len(retry) > MAX_RETRY_TICKERS:
                debug_log.info("RETRY_CAPPED total_transient=%d cap=%d", len(retry), MAX_RETRY_TICKERS)
            processed_count = _good_count()
            total = _good_count() + len(retry_batch)
            retry_out = _run_pass(retry_batch, max(2, min(4, max_workers // 5)), "Retrying")
            transient_after = sum(1 for r in retry_out if r.transient)
            debug_log.info(
                "RETRY_PASS_DONE attempted=%d still_transient=%d good_now=%d",
                len(retry_batch), transient_after, _good_count(),
            )
        if show_live and live_container is not None:
            _show_live()
    finally:
        _save_screener_cache(new_cache)      # keep progress even if the run is interrupted
        _save_skipped_cache(new_skipped)

    progress_bar.empty()
    status_text.empty()
    still = sum(1 for r in results if r.transient)
    if still:
        st.warning(f"⚠️ {still} stock(s) could not be fetched (SEC/Yahoo busy). They were not cached; run again to retry them.")
    return _finish(from_cache + results)


# ==================== DISPLAY ====================
def _safe_float(v) -> float | None:
    """Coerce a value to float, returning None if it can't be converted."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        f = float(v)
        return f if f == f else None   # reject NaN
    except (TypeError, ValueError):
        return None


def rows_to_dataframe(rows):                    # kept so older callers do not break
    return rows_to_frame(rows)


# ==================== SAVED RESULTS (CSV in the data folder) ====================
RESULTS_CSV = SCREENER_DIR / "screener_results_latest.csv"
RESULTS_META = SCREENER_DIR / "screener_results_latest.json"
RESULTS_STALE_DAYS = 7

# Session key -> default (in percent). Same keys the page has always used.
_THRESHOLD_DEFAULTS = {
    "scr_rev_min": 10, "scr_rev_max": 500,
    "scr_eps_min": 10, "scr_eps_max": 500,
    "scr_eq_min": 10, "scr_eq_max": 500,
    "scr_ocf_min": 10, "scr_ocf_max": 500,
    "scr_roic_min": 10, "scr_roic_max": 500,
    "scr_cash_conv": 80, "scr_disc_fcf": 30, "scr_disc_np": 30,
}
_BIG5_ROWS = [
    ("Revenue", "scr_rev_min", "scr_rev_max"),
    ("EPS", "scr_eps_min", "scr_eps_max"),
    ("Equity (BVPS)", "scr_eq_min", "scr_eq_max"),
    ("Operating cash flow", "scr_ocf_min", "scr_ocf_max"),
    ("ROIC", "scr_roic_min", "scr_roic_max"),
]

_FRAME_COLS = ["ticker", "company", "verdict", "score", "stock_price", "value_price", "mos_price",
               "pe_ratio", "market_cap", "sector", "industry", "exchange", "error", "growth_info", "ml_score"]

_VERDICT_BADGE = {
    "BARGAIN BUY": "💎 BARGAIN BUY", "BUY": "🟢 BUY", "WATCH": "🟡 WATCH", "AVOID": "🔴 AVOID",
    "Unknown": "⚪ Unknown", "Error": "⚠️ Error", "Retry": "🔁 Retry",
}
_MAIN_VERDICTS = ["BARGAIN BUY", "BUY", "WATCH", "AVOID", "Unknown"]

_BUY_VERDICTS = ["BARGAIN BUY", "BUY"]


def rows_to_frame(rows: list[ScreenerRow]) -> pd.DataFrame:
    """Results as a plain numeric table (this is what is saved to CSV)."""
    recs = [{
        "ticker": r.ticker, "company": r.company, "verdict": r.verdict,
        "score": _safe_float(r.score), "stock_price": _safe_float(r.stock_price),
        "value_price": _safe_float(r.value_price), "mos_price": _safe_float(r.mos_price),
        "pe_ratio": _safe_float(r.pe_ratio), "market_cap": _safe_float(r.market_cap),
        "sector": r.sector or "", "industry": r.industry or "", "exchange": r.exchange or "",
        "error": r.error or "",
        "growth_info": r.growth_info or "",
        "ml_score": r.ml_score if r.ml_score is not None else None,
    } for r in rows if safe_ticker(r.ticker)]
    return pd.DataFrame(recs, columns=_FRAME_COLS)


def frame_to_rows(df: pd.DataFrame) -> list[ScreenerRow]:
    def f(v):
        return None if v is None or (isinstance(v, float) and v != v) else float(v)

    def s(v):
        return "" if v is None or (isinstance(v, float) and v != v) else str(v)

    rows = []
    for rec in df.to_dict("records"):
        rows.append(ScreenerRow(
            company=s(rec.get("company")) or s(rec.get("ticker")),
            ticker=s(rec.get("ticker")),
            score=f(rec.get("score")), stock_price=f(rec.get("stock_price")),
            value_price=f(rec.get("value_price")), mos_price=f(rec.get("mos_price")),
            verdict=s(rec.get("verdict")) or "Unknown",
            pe_ratio=f(rec.get("pe_ratio")),
            exchange=s(rec.get("exchange")) or None, sector=s(rec.get("sector")) or None,
            industry=s(rec.get("industry")) or None, market_cap=f(rec.get("market_cap")),
            error=s(rec.get("error")) or None,
            growth_info=s(rec.get("growth_info")) or None,
            ml_score=f(rec.get("ml_score")),
        ))
    return rows


def save_results(rows: list[ScreenerRow], meta: dict) -> bool:
    """Write the results CSV and its settings file atomically. Returns False if a file is locked
    (for example open in Excel), so the caller can say so instead of failing silently."""
    try:
        RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
        tmp = RESULTS_CSV.with_suffix(f".{os.getpid()}.tmp")
        rows_to_frame(rows).to_csv(tmp, index=False, encoding="utf-8")
        tmp.replace(RESULTS_CSV)
        tmpm = RESULTS_META.with_suffix(f".{os.getpid()}.tmp")
        tmpm.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tmpm.replace(RESULTS_META)
        return True
    except OSError:
        return False


def load_saved_results() -> tuple[list[ScreenerRow], dict] | None:
    """The last saved screen as (rows, meta), or None if there is none (or it cannot be read)."""
    if not RESULTS_CSV.exists():
        return None
    try:
        df = pd.read_csv(RESULTS_CSV, keep_default_na=False, na_values=[""],
            dtype={c: str for c in ("ticker", "company", "verdict", "sector", "industry", "exchange", "error")},
        )
        rows = frame_to_rows(df)
    except Exception:
        return None
    if not rows:
        return None
    try:
        meta = json.loads(RESULTS_META.read_text(encoding="utf-8")) if RESULTS_META.exists() else {}
    except (OSError, ValueError):
        meta = {}
    if not meta.get("finished_at"):
        meta["finished_at"] = datetime.fromtimestamp(RESULTS_CSV.stat().st_mtime).isoformat(timespec="seconds")
    return rows, meta


# ==================== PAGE ====================
def _init_settings_state(meta: dict) -> None:
    """First visit in a session: put every control back to what produced the saved list."""
    ss = st.session_state
    ss.setdefault("scr_time_horizon", "10y")
    if ss.get("scr_init"):
        return
    saved = meta.get("settings") or {}
    pct = meta.get("thresholds_pct") or {}
    size = saved.get("size")
    ss.setdefault("scr_size", size if size in MARKET_CAP_RANGES else "All Sizes")
    exch = saved.get("exchange")
    ss.setdefault("scr_exchange", exch if exch in EXCHANGES else "All Exchanges")
    secs = [x for x in (saved.get("sectors") or []) if x in SECTORS]
    ss.setdefault("scr_sectors", secs)
    ss.setdefault("scr_india", bool(saved.get("include_india", False)))
    ss.setdefault("scr_workers", DEFAULT_MAX_WORKERS)
    ss.setdefault("scr_live", True)
    ss.setdefault("scr_force", False)
    ss.setdefault("scr_discount_rate", 0.15)
    ss.setdefault("scr_mos_pct", 50)
    # If the saved state has an old default (like 50), force it to update to the new default
    for key, default in _THRESHOLD_DEFAULTS.items():
        try:
            val = float(pct.get(key, default))
            # If the current session has a stale value (like 80), overwrite it if the saved file is empty
            if not pct and ss.get(key) in (50, 80) and val in (500, 10):
                ss[key] = val
            else:
                ss.setdefault(key, val)
        except (TypeError, ValueError):
            ss.setdefault(key, default)
    ss.setdefault("scr_v_verdicts", list(_BUY_VERDICTS))
    ss.setdefault("scr_v_min", MIN_SCREENER_SCORE)  # <--- NEW (Only show score MIN_SCREENER_SCORE and above)
    ss.setdefault("scr_v_search", "")
    ss["scr_init"] = True


def _thresholds_from_state() -> dict:
    ss = st.session_state
    g = lambda k: float(ss[k]) / 100
    return {
        "revenue": {"min": g("scr_rev_min"), "max": g("scr_rev_max")},
        "eps": {"min": g("scr_eps_min"), "max": g("scr_eps_max")},
        "equity": {"min": g("scr_eq_min"), "max": g("scr_eq_max")},
        "ocf": {"min": g("scr_ocf_min"), "max": g("scr_ocf_max")},
        "roic": {"min": g("scr_roic_min"), "max": g("scr_roic_max")},
        "cash_conversion": {"min": g("scr_cash_conv"), "max": 999},
        "discount_fcf": {"min": g("scr_disc_fcf"), "max": 999},
        "discount_np": {"min": g("scr_disc_np"), "max": 999},
    }


def _describe_settings(meta: dict) -> str:
    s = meta.get("settings") or {}
    parts = [s.get("size", "All Sizes"), s.get("exchange", "All Exchanges")]
    secs = s.get("sectors") or []
    parts.append(", ".join(secs) if secs else "All sectors")
    if s.get("include_india"):
        parts.append("incl. India")
    return " · ".join(parts)


def _run_screen(thresholds: dict) -> tuple[list[ScreenerRow], dict] | None:
    """Scan the stocks that match the current filters, save the result, and return (rows, meta)."""
    ss = st.session_state
    size, exchange, sectors = ss["scr_size"], ss["scr_exchange"], list(ss["scr_sectors"])
    include_india = bool(ss["scr_india"])
    min_mcap, max_mcap = MARKET_CAP_RANGES[size]
    start = time.time()

    if ss["scr_force"]:
        st.cache_data.clear()
        if SCREENER_CACHE.exists():
            SCREENER_CACHE.unlink()

    universe_df = load_stock_universe(exclude_adr=True)
    if universe_df is None or universe_df.empty:
        st.error("⚠️ The stock universe cache is empty or failed to load. Please refresh the page and try again.")
        return None
    
    if not include_india:
        universe_df = universe_df[~universe_df["ticker"].str.endswith((".NS", ".BO"), na=False)]
    else:
        try:
            india_tickers = get_indian_stock_tickers()
            india_df = pd.DataFrame({
                "ticker": india_tickers,
                "exchange": ["NSE" if t.endswith(".NS") else "BSE" for t in india_tickers],
                "sector": [""] * len(india_tickers),
                "market_cap": [0] * len(india_tickers),
            })
            universe_df = pd.concat([universe_df, india_df], ignore_index=True)
        except Exception:
            pass                                    # carry on with US only

    if sectors:
        universe_df = universe_df[universe_df["sector"].isin(sectors)]
    
    # --- Exchange filter ---
    ex_u = universe_df["exchange"].astype(str).str.upper()
    all_exchanges = (exchange == "All Exchanges")
    if not all_exchanges:
        universe_df = universe_df[ex_u == exchange.upper()]
    
    # --- Market-cap filter ---
    # "All Exchanges" + "All Sizes" => no market-cap floor at all.
    if min_mcap > 0:
        universe_df = universe_df[universe_df["market_cap"] >= min_mcap]
    elif not all_exchanges:
        if exchange.upper() in ("OTC", "PNK", "ICE"):
            universe_df = universe_df[universe_df["market_cap"] >= MIN_MARKET_CAP_OTC]
        else:
            universe_df = universe_df[universe_df["market_cap"] >= MIN_MARKET_CAP]
    # else: All Exchanges + All Sizes -> no mcap filter

    if max_mcap < float("inf"):
        universe_df = universe_df[universe_df["market_cap"] <= max_mcap]

    tickers = universe_df["ticker"].tolist()
    if not tickers:
        st.warning("No stocks match the company filters (size, exchange, sector). Loosen them and run again.")
        return None

    st.info(f"📊 Screening **{len(tickers):,}** stocks that match your company filters.")
    horizon = st.session_state.get("scr_time_horizon", "10y")
    discount_rate = float(ss.get("scr_discount_rate", 0.15))
    mos = float(ss.get("scr_mos_pct", 50)) / 100.0
    
    results = deep_analyze_batch(tickers, int(ss["scr_workers"]), bool(ss["scr_live"]), thresholds=thresholds, time_horizon=horizon,discount_rate=discount_rate,mos=mos,)

    elapsed = time.time() - start
    meta = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": round(elapsed, 1),
        "n_tickers": len(tickers),
        "settings": {"size": size, "exchange": exchange, "sectors": sectors, "include_india": include_india},
        "thresholds_pct": {k: float(ss[k]) for k in _THRESHOLD_DEFAULTS},
    }
    if save_results(results, meta):
        st.success(f"✅ Screened {len(results):,} stocks in {elapsed:f}s and saved to `{RESULTS_CSV}`.")
    else:
        st.warning(f"Screened {len(results):,} stocks, but `{RESULTS_CSV}` could not be written "
                   "(is it open in Excel?). The results are shown below but were not saved.")
    return results, meta


def _render_settings() -> None:
    """Company filters, Big 5 thresholds and quality filters, in that order."""
    
    st.markdown("""
        <style>
        div[data-baseweb="select"] > div:last-child { display: none !important; }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("##### Company filters")
    c1, c2, c3 = st.columns(3)
    c1.selectbox("Company size", options=list(MARKET_CAP_RANGES.keys()), key="scr_size")
    c2.selectbox("Exchange", options=EXCHANGES, key="scr_exchange")
    c3.multiselect("Sector", options=[s for s in SECTORS if s != "All Sectors"], key="scr_sectors", placeholder="All sectors")

    st.markdown("##### Big 5 Growth Rate Thresholds")
    
    # Create a row with the custom label on the left and the radio buttons on the right
    r_lbl, r_rad = st.columns([1.5, 4])
    
    with r_lbl:
        # Custom HTML label with a hover tooltip on the ⓘ icon
        st.markdown(
            """
            <div style="display: flex; align-items: center; height: 100%; padding-top: 10px;">
                <span style="font-weight: 600; font-size: 0.95rem; color: #FAFAFA;">Evaluation Period</span>
                <span title="10y includes the 10, 5, 3, and 1 year windows. 5y includes 5, 3, and 1 year." 
                      style="cursor: help; color: #4CAF50; margin-left: 6px; font-size: 0.9rem;">
                    &#9432;
                </span>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
    with r_rad:
        st.radio(
            "Evaluation Period", 
            options=["10y", "5y"], 
            index=0,
            horizontal=True, 
            key="scr_time_horizon",
            label_visibility="collapsed"  # Hide the default label since we drew it manually
        )

    st.caption("What is the Annual growth a company must reach (**min**) and must not exceed (**max**), in %. "
               "A company passes a metric only if every window falls inside the range.")
    
    def _render_metric_input(label, kmin, kmax, col_obj):
        with col_obj:
            l_col, a, b = st.columns([1.8, 1, 1])
            l_col.markdown(f"<div style='margin-top: 28px; font-weight: 600;'>{label}</div>", unsafe_allow_html=True)
            
            _min_display = int(st.session_state[kmin]) if float(st.session_state[kmin]).is_integer() else st.session_state[kmin]
            _max_display = int(st.session_state[kmax]) if float(st.session_state[kmax]).is_integer() else st.session_state[kmax]
            
            min_val = a.text_input("Min %", value=str(_min_display) if kmin in st.session_state else "10", key=f"txt_{kmin}")
            max_val = b.text_input("Max %", value=str(_max_display) if kmax in st.session_state else "500", key=f"txt_{kmax}")
            
            try:
                st.session_state[kmin] = float(min_val)
            except ValueError:
                st.session_state[kmin] = 0.0
            try:
                st.session_state[kmax] = float(max_val)
            except ValueError:
                st.session_state[kmax] = 500.0

    # Big 5 Rows
    c1, s1, c2, s2, c3 = st.columns([2.5, 0.2, 2.5, 0.2, 2.5])
    _render_metric_input("Revenue Growth", "scr_rev_min", "scr_rev_max", c1)
    _render_metric_input("Equity (BVPS) Growth", "scr_eq_min", "scr_eq_max", c2)
    _render_metric_input("Operating cash flow Growth", "scr_ocf_min", "scr_ocf_max", c3)

    c4, s3, c5, s4, c6 = st.columns([2.5, 0.2, 2.5, 0.2, 2.5])
    _render_metric_input("EPS Growth", "scr_eps_min", "scr_eps_max", c4)
    _render_metric_input("ROIC Growth", "scr_roic_min", "scr_roic_max", c5)

    st.markdown("##### Additional quality filters")
    st.caption("Minimums, in %. A company passes if its value is at or above the number.")
    
    def _clean_num_input(label, key, default_val, help_text=None):
        # 2 columns: Label, Input (Compact)
        l_col, i_col = st.columns([2, 1])
        l_col.markdown(f"<div style='margin-top: 28px;'>{label}</div>", unsafe_allow_html=True)
        
        curr = st.session_state.get(key, default_val)
        disp = int(curr) if float(curr).is_integer() else curr
        val = i_col.text_input("Min %", value=str(disp), key=f"txt_{key}", help=help_text, label_visibility="collapsed")
        
        try:
            st.session_state[key] = float(val)
        except ValueError:
            st.session_state[key] = float(default_val)

    # Additional Filters Row 1
    # We use [1, 1, 1, 1] to split the screen into 4 quarters
    q1, q2, q3, q4 = st.columns([1, 1, 1, 1])
    
    st.markdown("##### Valuation assumptions")
    v_disc_col, v_mos_col, _ = st.columns([1.2, 2.3, 2.5])
    with v_disc_col:
        st.selectbox(
            "Discount rate",
            options=[0.15, 0.10],
            format_func=lambda r: f"{r * 100:.0f}%",
            key="scr_discount_rate",
        )
    with v_mos_col:
        st.slider(
            "Margin of Safety (%)",
            min_value=10,
            max_value=75,
            step=5,
            key="scr_mos_pct",
        )
    with q1:
        _clean_num_input("Cash conversion at least", "scr_cash_conv", 80)
    with q2:
        _clean_num_input("Discount to FCF at least", "scr_disc_fcf", 30)
    with q3:
        # Empty space in the 3rd column
        pass
    with q4:
        # The second Run Screener Button on the far right
        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
        if st.button("▶ Run screener", type="primary", use_container_width=True, key="scr_run_alt"):
            st.session_state["scr_run_triggered"] = True

    # Additional Filters Row 2
    q5, q6, q7, q8 = st.columns([1, 1, 1, 1])
    with q5:
        _clean_num_input("Discount to NP at least", "scr_disc_np", 30)


def _render_advanced() -> None:
    """Rarely used controls and data upkeep, kept out of the way."""
    a1, a2 = st.columns(2)
    with a1:
        st.slider("Parallel workers", min_value=4, max_value=16, step=2, key="scr_workers",
                  help="How many stocks are fetched at once. More is faster until Yahoo or SEC start throttling.")
        st.checkbox("Show results live while screening", key="scr_live")
    with a2:
        st.checkbox("Include Indian stocks (NSE)", key="scr_india",
                    help="Adds about 2,000 NSE tickers. SEC EDGAR has no data for them, so long-history metrics show n/a.")
        st.checkbox("Re-analyze everything (ignore cached analysis)", key="scr_force",
                    help="Throws away the cached per-stock analysis and starts from scratch. Much slower; "
                         "normally not needed, because changing a threshold re-scores the cache instantly.")
    st.divider()
    m1, m2 = st.columns(2)
    with m1:
        from moatcheck import edgar as _edgar_mod
        zp = _edgar_mod._BULK_ZIP
        zip_ok = zp.exists() and (time.time() - zp.stat().st_mtime) < _edgar_mod._BULK_MAX_AGE
        st.markdown("**SEC bulk data**")
        if zip_ok:
            st.caption(f"Present, {(time.time() - zp.stat().st_mtime) / 86400:f} day(s) old. "
                       "Full scans need no per-stock SEC requests.")
        else:
            st.caption("⚠️ Not downloaded. Scans fall back to one SEC request per stock (much slower).")
        if st.button("Download / refresh SEC data (1.4 GB)", key="scr_btn_sec"):
            bar = st.progress(0, text="Downloading SEC companyfacts.zip…")
            try:
                _edgar_mod.refresh_bulk_facts(progress=lambda d, t: bar.progress(
                    min(1, d / t) if t else 0, text=f"Downloading… {d / 1048576:,f} MB"))
                bar.empty()
                st.success("SEC bulk data updated.")
            except Exception as e:
                bar.empty()
                st.error(f"Download failed: {e}")
    with m2:
        st.markdown("**Stock list**")
        if UNIVERSE_CACHE.exists():
            age = (time.time() - UNIVERSE_CACHE.stat().st_mtime) / 86400
            st.caption(f"Sector, exchange and size for every ticker, {age:f} day(s) old. Refreshes itself weekly.")
        else:
            st.caption("Not built yet. It is built automatically on the first run (about 10 minutes).")
        if st.button("Rebuild stock list now", key="scr_btn_universe",
                     help="Re-fetches sector, exchange and market cap for every ticker."):
            _build_universe_cache(force=True)
            st.cache_data.clear()
            st.rerun()


def _view_table(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The display table (real numbers, so sorting works) and its column formats."""
    india = df["ticker"].astype(str).str.endswith((".NS", ".BO")).any()
    px_fmt = "%.2f" if india else "$%.2f"
    view = pd.DataFrame({
        "Ticker": df["ticker"],
        "Company": df["company"],
        "Verdict": df["verdict"].map(lambda v: _VERDICT_BADGE.get(v, v)),
        "Score": df["score"],
        "ML Score": df["ml_score"],
        "Price": df["stock_price"],
        "Value Price": df["value_price"],
        "MOS Price": df["mos_price"],
        "P/E": df["pe_ratio"],
        "Market Cap (B)": df["market_cap"] / 1e9,
        "Sector": df["sector"],
        "Industry": df["industry"],
        "Exchange": df["exchange"],
        "Error": df["error"],
        "Growth": df["growth_info"],
    })
    cfg = {
        "Ticker": st.column_config.TextColumn(width="small"),
        "Company": st.column_config.TextColumn(width="medium"),
        "Verdict": st.column_config.TextColumn(width="medium"),
        "Score": st.column_config.ProgressColumn("Score (0-10)", min_value=0, max_value=10, format="%.1f"),
        "ML Score": st.column_config.NumberColumn(
                "ML Score", format="%.1f", width="small",
                help="P(beat S&P 500 over 3y) × 100. Walk-forward AUC 0.58. Ranking signal; not a buy/sell call.",
            ),
        "Price": st.column_config.NumberColumn(format=px_fmt),
        "Value Price": st.column_config.NumberColumn(format=px_fmt),
        "MOS Price": st.column_config.NumberColumn(format=px_fmt),
        "P/E": st.column_config.NumberColumn(format="%.1f"),
        "Market Cap (B)": st.column_config.NumberColumn(format="%.2f"),
        "Error": st.column_config.TextColumn(width="medium"), 
    }
    return view, cfg


def _render_results(rows: list[ScreenerRow], meta: dict, source: str) -> None:
    df = rows_to_frame(rows)
    ok = df["error"] == ""
    n_buy = int(df["verdict"].isin(["BUY", "BARGAIN BUY"]).sum())
    n_bargain = int((df["verdict"] == "BARGAIN BUY").sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Stocks screened", f"{len(df):,}")
    m2.metric("With a valuation", f"{int(df['value_price'].notna().sum()):,}")
    m3.metric("Buy candidates", f"{n_buy:,}", help="Verdict BUY or BARGAIN BUY: price at or below the MOS buy price.")
    m4.metric("Bargain buys", f"{n_bargain:,}", help="Price at or below half the MOS buy price.")

    st.markdown("#### Results")
    present = [v for v in _MAIN_VERDICTS + ["Error", "Retry"] if (df["verdict"] == v).any()]
    f1, f2, f3, f4 = st.columns([3, 3, 2, 2])
    search = f1.text_input("Search", key="scr_v_search", placeholder="Ticker or company",
                           label_visibility="collapsed")
    verdicts = f2.multiselect("Verdict", options=present, key="scr_v_verdicts", label_visibility="collapsed",
                              placeholder="Verdict")
    min_score = f3.slider("Min score", 0.0, 10.0, step=0.5, format="%.1f", key="scr_v_min", help="Hide companies scoring below this.")

    mask = df["verdict"].isin(verdicts) if verdicts else pd.Series(True, index=df.index)
    if min_score > 0:
        mask &= df["score"].fillna(-1) >= min_score
    if search.strip():
        q = search.strip().lower()
        mask &= (df["ticker"].str.lower().str.contains(q, regex=False)
                 | df["company"].str.lower().str.contains(q, regex=False))
    shown = df[mask]

    f4.download_button(
        "⬇️ Download CSV", data=shown.to_csv(index=False).encode("utf-8"),
        file_name=f"screener_{datetime.now():%Y%m%d_%H%M}.csv", mime="text/csv", width="stretch",
        help="Downloads the rows currently shown, with plain numbers.",
    )
    st.caption(f"Showing **{len(shown):,}** of {len(df):,} stocks"
               + ("" if source == "fresh" else " · loaded from the saved file"))

    with st.expander("ℹ️ How to read the ML Score", expanded=False):
        st.markdown(
        "**ML Score** — the model's estimated probability (0–100) that this stock "
        "**beats the S&P 500 over the next 3 years**, based on 5-year growth (ROIC, EPS, "
        "FCF, sales, equity), current P/E, and valuation relative to history.\n\n"
        "**Validated by walk-forward testing** across 8 annual folds (2015–2022): mean "
        "AUC 0.58, top-decile excess return +26pp over the bottom decile. This is a "
        "**ranking signal**, not a buy/sell call — combine it with the **Verdict** "
        "column. A `BUY` with a high ML Score is a stronger candidate than the same "
        "verdict with a low score.\n\n"
        "**Caveats** — accuracy varies by market regime (weaker in 2021–2022), and the "
        "model is trained on S&P 500 constituents so expect it to be optimistic for "
        "non-S&P names. **Blank** = the model declined to score (missing 5-year metrics "
        "or P/E outside 0–100)."
        )

    if shown.empty:
        st.info("No stocks match the view filters above.")
    else:
        view, cfg = _view_table(shown)
        st.dataframe(view, column_config=cfg, hide_index=True, width="stretch",
                     height=min(680, 36 * len(view) + 42))

    errs = df[~ok]
    if len(errs):
        with st.expander(f"⚠️ {len(errs):,} stocks could not be analyzed"):
            st.caption("Usually funds, trusts or foreign filers with no usable statements. "
                       "\"Retry\" means SEC or Yahoo was busy; run again to retry those.")
            
            # Download button for errors
            st.download_button(
                label="⬇️ Download all errors as CSV",
                data=errs[["ticker", "company", "verdict", "error"]].to_csv(index=False).encode("utf-8"),
                file_name=f"errors_{datetime.now():%Y%m%d_%H%M}.csv",
                mime="text/csv",
                key="download_errors",
            )
            
            # Show the full table (no .head(300))
            st.dataframe(errs[["ticker", "company", "verdict", "error"]],
                         hide_index=True, width="stretch", height=300)


def render_stock_screener() -> None:
    """Stock Screener: shows the last saved list, with settings and a single Run button."""
    ss = st.session_state
    st.header("🏦 Stock Screener")
    st.caption("Scores every US-listed stock on the Big 5 growth rates and estimates its value. "
               "Your latest results are saved and shown whenever you open this page.")

    if "screener_results" not in ss:
        loaded = load_saved_results()
        if loaded:
            ss["screener_results"], ss["screener_meta"] = loaded
            ss["screener_source"] = "saved"
    rows = ss.get("screener_results")
    meta = ss.get("screener_meta") or {}
    _init_settings_state(meta)

    status_area = st.container()                    # filled in after the settings, so it can hold the Run button

    with st.expander("⚙️ Screener settings", expanded=not rows):
        _render_settings()
    with st.expander("🔧 Advanced options & data maintenance", expanded=False):
        _render_advanced()

    with status_area:
        s_col, b_col = st.columns([5, 1])
        with s_col:
            if meta.get("finished_at"):
                try:
                    done = datetime.fromisoformat(meta["finished_at"])
                    age_d = (datetime.now() - done).total_seconds() / 86400
                    stale = f" · ⚠️ {age_d:f} days old, consider re-running" if age_d > RESULTS_STALE_DAYS else ""
                    st.markdown(f"**Last screened:** {done:%b %d, %Y %H:%M} · "
                                f"{meta.get('n_tickers', len(rows or [])):,} stocks · {_describe_settings(meta)}{stale}")
                except ValueError:
                    st.markdown("**Saved results loaded.**")
            else:
                st.markdown("**No saved results yet.** Click **Run screener**.")
        run_clicked = b_col.button("▶ Run screener", type="primary", width="stretch", key="scr_run")

    # Check if either the top button or the bottom button was clicked
    if run_clicked or st.session_state.pop("scr_run_triggered", False):
        bad = [label for label, kmin, kmax in _BIG5_ROWS if ss[kmin] > ss[kmax]]
        if bad:
            st.error("Min is higher than Max for: " + ", ".join(bad) + ". Fix the Big 5 thresholds and run again.")
        else:
            out = _run_screen(_thresholds_from_state())
            if out:
                rows, meta = out
                ss["screener_results"], ss["screener_meta"], ss["screener_source"] = rows, meta, "fresh"

    if not rows:
        st.info("Nothing to show yet. The first run builds the stock list (about 10 minutes) and analyzes each stock; "
                "after that, runs reuse the cached analysis and finish in a few minutes at most.")
        return
    _render_results(rows, meta, ss.get("screener_source", "saved"))

# --- UI_CHUNKED_RUNNER_V1 START ---
from collections import deque as _deque

def interleave_universe(tickers, bands: int = 3):
    """Round-robin across head/middle/end slices so tail tickers (e.g. Z*) are not starved."""
    clean = []
    seen = set()
    for t in tickers or []:
        sym = str(t).strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            clean.append(sym)
    if len(clean) <= bands or bands <= 1:
        return clean
    step = (len(clean) + bands - 1) // bands
    queues = [_deque(clean[i:i + step]) for i in range(0, len(clean), step)]
    ordered = []
    while any(queues):
        for q in queues:
            if q:
                ordered.append(q.popleft())
    return ordered

def iter_stratified_chunks(tickers, chunk_size: int = 300, bands: int = 3, stratified: bool = True):
    size = max(1, int(chunk_size))
    seq = interleave_universe(tickers, bands=bands) if stratified else list(tickers)
    for i in range(0, len(seq), size):
        yield (i // size) + 1, seq[i:i + size]

def should_trip_circuit_breaker(transient_count: int, chunk_len: int, max_rate: float = 0.15, floor: int = 15) -> bool:
    if chunk_len <= 0:
        return False
    return transient_count > max(floor, int(max_rate * chunk_len))

def run_ui_chunked_sweep(
    tickers,
    run_pass_fn,
    save_cache_fn,
    hydrate_fn=None,
    refresh_prices_fn=None,
    on_progress=None,
    workers: int = 3,
    chunk_size: int = 300,
    pause_sec: float = 20.0,
    max_429_rate: float = 0.15,
    stratified: bool = True,
):
    """Mimic CLI paced chunking in the UI with per-chunk persistence, circuit breaker, and gated refresh."""
    chunks = list(iter_stratified_chunks(tickers, chunk_size=chunk_size, bands=3, stratified=stratified))
    safe_workers = max(1, min(int(workers or 3), 4))
    all_rows = []
    throttled_abort = False
    total_transient = 0
    last_idx = 0

    for idx, batch in chunks:
        last_idx = idx
        label = f"Chunk {idx}/{len(chunks)}"
        rows = run_pass_fn(batch, safe_workers, label) or []
        chunk_transient = sum(
            1 for r in rows
            if getattr(r, "transient", False)
            or "throttle" in str(getattr(r, "error", "") or "").lower()
            or "429" in str(getattr(r, "error", "") or "").lower()
        )
        total_transient += chunk_transient

        if hydrate_fn is not None and chunk_transient == 0:
            rows = hydrate_fn(rows)

        all_rows.extend(rows)
        if save_cache_fn is not None:
            save_cache_fn(rows)
        if on_progress is not None:
            on_progress(idx, len(chunks), len(all_rows), chunk_transient, False)

        if should_trip_circuit_breaker(chunk_transient, len(batch), max_rate=max_429_rate):
            throttled_abort = True
            if on_progress is not None:
                on_progress(idx, len(chunks), len(all_rows), chunk_transient, True)
            break

        if idx < len(chunks) and pause_sec > 0:
            time.sleep(pause_sec)

    refreshed = False
    if refresh_prices_fn is not None and not throttled_abort and total_transient == 0:
        refresh_prices_fn(all_rows)
        refreshed = True

    return {
        "rows": all_rows,
        "chunks_completed": last_idx,
        "chunks_total": len(chunks),
        "total_transient": total_transient,
        "throttled_abort": throttled_abort,
        "refreshed_prices": refreshed,
    }
# --- UI_CHUNKED_RUNNER_V1 END ---
