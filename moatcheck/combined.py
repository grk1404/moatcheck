"""Hybrid data source: SEC EDGAR for 10+ years of history + yfinance for snapshot.

The yfinance fetcher is fast but only returns ~4 years of annual statements.
EDGAR returns 15-20 years of official 10-K XBRL data. This module glues them:
history series come from EDGAR; current price / market cap / TTM P/E / dividend
yield / analyst growth come from yfinance.

Falls back to yfinance-only if EDGAR doesn't have the ticker (foreign filers,
recent IPOs before their first 10-K, etc.).
"""
from __future__ import annotations

import threading
from dataclasses import replace
from datetime import datetime, timedelta
from unicodedata import name

from .edgar import EdgarError, EdgarTransientError, fetch_edgar
from .fetcher import Financials, FetchError, fetch as yf_fetch, _is_auth_or_throttle
import xml.etree.ElementTree as ET

from log_setup import debug_log

_ECB_CACHE: dict[str, tuple[float, datetime]] = {}

_FX_CACHE: dict[str, tuple[float, datetime]] = {}
_FX_FALLBACK = {"EUR": 1.17, "GBP": 1.27, "JPY": 0.0067, "CHF": 1.12, "CAD": 0.73}

import xml.etree.ElementTree as ET

_ECB_CACHE: dict[str, tuple[float, datetime]] = {}

_TRANSIENT_HINTS = (
    "429", "too many requests", "ratelimit", "rate limit",
    "timeout", "timed out", "connection", "502", "503", "504",
)

def _ensure_price(fin, ticker: str):
    px = getattr(fin, "current_price", None)
    if px is not None and px > 0:
        return fin

    resolved_px = None
    try:
        from data_provider import get_live_prices
        live = get_live_prices([ticker]).get(ticker.upper())
        if live and live[0] > 0:
            resolved_px = float(live[0])
            debug_log.info("COMBINED_ENSURE_PRICE ticker=%s source=live_prices px=%s", ticker, resolved_px)
    except Exception as e:
         debug_log.warning("COMBINED_ENSURE_PRICE_ERR ticker=%s err=%r", ticker, e)

    if resolved_px is None:
        try:
            from data_provider import get_live_prices
            live = get_live_prices([ticker]).get(ticker.upper())
            debug_log.info("COMBINED_SAVE LIVE_PRICE ticker=%s live=%s", ticker, live)
            if live and live[0] > 0:
                resolved_px = float(live[0])
        except Exception:
            resolved_px = None

    if resolved_px is not None:
        return replace(fin, current_price=resolved_px)
    return fin

def _is_transient_yahoo_exc(exc: BaseException) -> bool:
    cls_name = type(exc).__name__.lower()
    msg = f"{exc} {exc.__cause__ or ''}".lower()
    return isinstance(exc, (TimeoutError, ConnectionError)) or any(
        h in cls_name or h in msg for h in _TRANSIENT_HINTS
    )

def _fx_rate_to_usd(from_currency: str | None) -> float:
    """Return USD per 1 unit of `from_currency`, using ECB daily reference rates.

    ECB publishes EUR-based rates (EUR -> XXX). To get XXX -> USD, we invert:
        XXX -> USD = (EUR -> USD) / (EUR -> XXX)
    Falls back to a hardcoded approximate rate if the ECB fetch fails.
    """
    if not from_currency or from_currency.upper() == "USD":
        return 1.0
    ccy = from_currency.upper()

    now = datetime.now()
    cached = _ECB_CACHE.get("_all")
    if cached and (now - cached[1]) < timedelta(hours=12):
        rates = cached[0]
    else:
        rates = {}
        try:
            import requests
            r = requests.get(
                "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml",
                timeout=10,
                headers={"User-Agent": "moatcheck contact@moatcheck.com"},
            )
            r.raise_for_status()
            root = ET.fromstring(r.content)
            # ECB XML uses namespaced Cube elements with currency + rate attributes
            for cube in root.iter():
                c = cube.attrib.get("currency")
                r_ = cube.attrib.get("rate")
                if c and r_:
                    try:
                        rates[c] = float(r_)
                    except ValueError:
                        pass
        except Exception:
            rates = {}
        _ECB_CACHE["_all"] = (rates, now)

    eur_to_usd = rates.get("USD")           # ECB base is EUR
    eur_to_target = rates.get(ccy)

    if eur_to_usd and eur_to_target and eur_to_target > 0:
        return eur_to_usd / eur_to_target

    # Fallback
    return _FX_FALLBACK.get(ccy, 1.0)

def _edgar_reporting_currency(edgar) -> str | None:
    """Detect the reporting currency from the raw EDGAR facts.

    Looks for the first IFRS or US-GAAP concept that has a currency-coded
    unit key (EUR, GBP, JPY, etc.) and returns it.
    """
    raw = edgar.raw or {}
    facts = raw.get("facts", {}) or {}
    for taxonomy in ("ifrs-full", "us-gaap"):
        tax = facts.get(taxonomy) or {}
        for node in tax.values():
            units = (node or {}).get("units") or {}
            for key in units:
                # Look for a pure 3-letter currency code
                if len(key) == 3 and key.isalpha() and key.isupper():
                    return key
    return None

def _analyst_fields(info: dict) -> dict:
    """Analyst rating, count and price targets from a Yahoo `info` dict (all optional)."""
    key = info.get("recommendationKey")
    n = _num(info.get("numberOfAnalystOpinions"))
    return {
        "analyst_rec_key": key if isinstance(key, str) and key != "none" else None,
        "analyst_rec_mean": _num(info.get("recommendationMean")),
        "analyst_count": int(n) if n is not None else None,
        "analyst_target_mean": _num(info.get("targetMeanPrice")),
        "analyst_target_high": _num(info.get("targetHighPrice")),
        "analyst_target_low": _num(info.get("targetLowPrice")),
    }


_YAHOO_SLOTS = threading.BoundedSemaphore(10)   # max concurrent Yahoo `info` calls per process


def _num(v):
    """float(v) or None (handles None, NaN, strings)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def _info_snapshot(ticker: str) -> "Financials | None":
    """Minimal snapshot (price, cap, P/E, sector...) from one cheap Yahoo `info` call, with no
    statements. ~0.3 s, versus ~2.3 s for the full statement fetch."""
    import pandas as pd
    from data_provider import get_ticker

    try:
        with _YAHOO_SLOTS:
            info = get_ticker(ticker).info or {}
            if not info:
                debug_log.warning("COMBINED_INFO_EMPTY ticker=%s (Yahoo returned empty .info)", ticker)
            else:
                debug_log.info("COMBINED_INFO ticker=%s keys=%d price=%s", ticker, len(info), info.get("currentPrice"))
    except Exception as e:
        # Throttled or temporarily unreachable is NOT "no data": surface it as transient so the
        # row is retried later and never cached as a success with a missing price and sector.
        name, msg = type(e).__name__, str(e).lower()
        if ("401" in msg or "unauthorized" in msg or "ratelimit" in name.lower()
                or "too many" in msg or "429" in msg
                or isinstance(e, (TimeoutError, ConnectionError))
                or name in ("Timeout", "ConnectionError", "ReadTimeout", "ConnectTimeout")):
            # rotate the thread-local session to force a fresh crumb next time
            try:
                import requests
                from data_provider import _thread_local
                _thread_local.session = requests.Session()
                _thread_local.session.headers.update({
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
                })
            except Exception:
                pass
            raise EdgarTransientError(f"Yahoo auth/throttle ({name})") from e
        return None
    
    if not info:
        raise EdgarTransientError(f"Yahoo returned empty .info for {ticker}") 
    empty = pd.Series(dtype=float)
    price = _num(info.get("currentPrice")) or _num(info.get("regularMarketPrice"))
    dy = _num(info.get("dividendYield"))
    return _ensure_price(Financials(
        ticker=ticker.upper(),
        revenue=empty, net_income=empty, eps=empty, equity=empty,
        shares=empty, operating_cash_flow=empty, capex=empty,
        free_cash_flow=empty, long_term_debt=empty, tax_rate=empty,
        ebit=empty,
        current_price=price,
        market_cap=_num(info.get("marketCap")),
        pe_ratio_ttm=_num(info.get("trailingPE")),
        analyst_5yr_growth=_num(info.get("earningsGrowth")) or _num(info.get("revenueGrowth")),
        shares_outstanding=_num(info.get("sharesOutstanding")),
        dividend_yield=dy / 100.0 if dy is not None else None,
        beta=_num(info.get("beta")),
        book_value_per_share=_num(info.get("bookValue")),
        week52_high=_num(info.get("fiftyTwoWeekHigh")),
        week52_low=_num(info.get("fiftyTwoWeekLow")),
        company_name=info.get("longName") or info.get("shortName") or ticker,
        company_summary=info.get("longBusinessSummary") or "",
        company_sector=info.get("sector") or "",
        company_industry=info.get("industry") or "",
        company_country=info.get("country") or "",
        exchange=info.get("exchange", "") or info.get("fullExchangeName", ""),
        data_source="yfinance-snapshot",
        **_analyst_fields(info),
    ), ticker)


def fetch(ticker: str, light: bool = False, persist: bool = True) -> Financials:
    """Return a Financials object combining EDGAR history + yfinance snapshot.

    light=True is for bulk screening: EDGAR for history plus one Yahoo `info` call for the
    snapshot (about 3x faster). Full Yahoo statements are fetched only when EDGAR has no
    filings for the company, or when EDGAR lacks an EPS series (multi-class filers).
    persist=False keeps per-ticker EDGAR JSON off disk during a full-universe scan.

    Raises EdgarTransientError (not FetchError) when SEC is throttling or unreachable, so a
    scan can retry the ticker later instead of recording it as having no data.

    Behavior:
      - EDGAR success + yfinance success      → merged (history from EDGAR)
      - EDGAR success + yfinance fail         → EDGAR history + snapshot from .info
                                                (foreign filers: RACE, SHEL, TM, etc.)
      - EDGAR success + snapshot also fails   → EDGAR history only, no price/valuation
      - EDGAR fail    + yfinance success      → yfinance-only, ~4yr history. Warning banner.
      - EDGAR fail    + yfinance fail         → propagate FetchError.
    """
    import numpy as np
    import pandas as pd
    
    
    # ---- Snapshot: yfinance first, then a minimal .info fallback ----
    snapshot: Financials | None = None
    snapshot_err: Exception | None = None
    try:
        if light:
            snapshot = _info_snapshot(ticker)
            if snapshot is None:
                raise FetchError(f"No Yahoo quote data for {ticker}.")
        else:
            snapshot = yf_fetch(ticker)
    except FetchError as e:
        snapshot_err = e
        # Foreign filers (20-F) don't expose income_stmt via yfinance, so
        # yf_fetch raises — but quote data (price, cap, beta, analyst) is
        # still available on Yahoo. Build a minimal snapshot from .info.
        try:
            from data_provider import get_ticker

            yft = get_ticker(ticker)
            debug_log.info("COMBINED_INFO ticker=%s yft=%s", ticker, yft)
            info = yft.info or {}
            if not info:
                debug_log.warning("COMBINED_WARN Yahoo returned empty .info for ticker=%s", ticker)
                raise EdgarTransientError(f"Yahoo returned empty .info for {ticker}")
            fi = yft.fast_info

            _price = fi.get("last_price") or fi.get("lastPrice")
            if _price is None or (isinstance(_price, float) and np.isnan(_price)):
                _price = info.get("currentPrice") or info.get("regularMarketPrice")
                debug_log.info("COMBINED_INFO fetch() ticker=%s price=%s", ticker, _price)
            _cap = fi.get("market_cap") or fi.get("marketCap")
            _cap = float(_cap) if _cap is not None else None

            _dy = info.get("dividendYield")
            _dy = float(_dy) / 100.0 if _dy is not None else None

            empty = pd.Series(dtype=float)
            snapshot = _ensure_price(Financials(
                ticker=ticker.upper(),
                revenue=empty, net_income=empty, eps=empty, equity=empty,
                shares=empty, operating_cash_flow=empty, capex=empty,
                free_cash_flow=empty, long_term_debt=empty, tax_rate=empty,
                ebit=empty,
                current_price=float(_price) if _price is not None else None,
                market_cap=_cap,
                pe_ratio_ttm=info.get("trailingPE"),
                analyst_5yr_growth=(
                    info.get("earningsGrowth") or info.get("revenueGrowth")
                ),
                shares_outstanding=info.get("sharesOutstanding"),
                dividend_yield=_dy,
                beta=info.get("beta"),
                book_value_per_share=info.get("bookValue"),
                company_name=(
                    info.get("longName") or info.get("shortName") or ticker
                ),
                exchange=(
                    info.get("exchange", "") or info.get("fullExchangeName", "")
                ),
                data_source="yfinance-snapshot",
                company_sector=info.get("sector") or "",
                company_industry=info.get("industry") or "",
                company_country=info.get("country") or "",
                company_summary=info.get("longBusinessSummary") or "",
                week52_high=_num(info.get("fiftyTwoWeekHigh")),
                week52_low=_num(info.get("fiftyTwoWeekLow")),
                **_analyst_fields(info),
            ), ticker)
        except Exception as e:
             # Auth / throttle errors from yfinance should be transient, not silent no-data.            
            if _is_auth_or_throttle(e):
                raise EdgarTransientError(f"Yahoo auth/throttle during fetch for {ticker}: {e}") from e
            raise

    # ---- EDGAR history ----
    edgar = None
    edgar_err: Exception | None = None
    try:
        edgar = fetch_edgar(ticker, persist=persist)        
    except EdgarError as e:
        edgar_err = e
    
    debug_log.info("COMBINED_EDGAR ticker=%s edgar_ok=%s err=%r", ticker, edgar is not None, edgar_err)
    # EdgarTransientError is intentionally not caught: SEC being down must not be reported
    # as "no filings" (that would send us to the 4-year Yahoo fallback and cache a wrong score).

    # Light mode: EDGAR has no filings (foreign filer, fund, new IPO). Pull Yahoo's statements once
    # and continue to the Yahoo-only branch below, without repeating the EDGAR lookup.
    if light and edgar is None:
        try:
            snapshot = yf_fetch(ticker)
        except FetchError as e:
            if _is_transient_yahoo_exc(e) or (e.__cause__ and _is_transient_yahoo_exc(e.__cause__)):
                raise EdgarTransientError(
                    f"Yahoo temporarily unavailable while fetching {ticker} ({edgar_err or e})"
                ) from e
            raise FetchError(
                f"No SEC EDGAR filings and no Yahoo statements for {ticker} ({edgar_err or e})"
            ) from e

    # ---- Both sources failed ----
    if snapshot is None and edgar is None:
        # If we have a rate limit error, raise Transient so it's retried
        err_str = str(edgar_err) if edgar_err else ""
        if "YFRateLimitError" in str(snapshot_err) or "YFRateLimitError" in err_str:
            raise EdgarTransientError(f"Yahoo rate limit hit for {ticker}")
        
        # Otherwise, return a minimal snapshot so the stock doesn't hard-crash the screener
        try:
            from data_provider import get_ticker
            info = get_ticker(ticker).info or {}
            debug_log.info("COMBINED_INFO ticker=%s info=%s", ticker, info)
            empty = pd.Series(dtype=float)
            return _ensure_price(Financials(
                ticker=ticker.upper(),
                revenue=empty, net_income=empty, eps=empty, equity=empty,
                shares=empty, operating_cash_flow=empty, capex=empty,
                free_cash_flow=empty, long_term_debt=empty, tax_rate=empty,
                ebit=empty,
                current_price=info.get("currentPrice"),
                market_cap=info.get("marketCap"),
                pe_ratio_ttm=info.get("trailingPE"),
                company_name=info.get("longName") or ticker,
                company_sector=info.get("sector") or "",
                company_industry=info.get("industry") or "",
                company_country=info.get("country") or "",
                exchange=info.get("exchange") or "",
                data_source="fallback_info",
                data_source_note=f"No SEC filings or Yahoo statements. ({edgar_err})",
            ), ticker)
        except Exception:
            raise FetchError(str(snapshot_err) if snapshot_err else str(edgar_err))

    # ---- Merge: EDGAR history + yfinance snapshot ----
    if edgar is not None and snapshot is not None:
        # ---- FX: convert EDGAR series into USD ----
        # For US-listed names this keeps EPS, BVPS, and P/E consistent with
        # the USD price from yfinance. Non-USD filers (RACE in EUR, TM in JPY,
        # SHEL in GBP, etc.) are normalized at this step.
        rate = _fx_rate_to_usd(getattr(edgar, "currency", "USD"))

        def _conv(s: pd.Series) -> pd.Series:
            return s * rate if not s.empty else s

        rev    = _conv(edgar.revenue)
        ni     = _conv(edgar.net_income)
        eps_s  = _conv(edgar.eps)
        eq     = _conv(edgar.equity)
        ocf_s  = _conv(edgar.ocf)
        cpx    = _conv(edgar.capex)
        fcf_s  = _conv(edgar.fcf)
        debt   = _conv(edgar.long_term_debt)
        ebit_s = _conv(edgar.ebit)
        # tax_rate is a unit-less ratio — no conversion.

        # ---- EPS gap: multi-class filers (V, BRK-B, GOOGL...) tag EPS per class,
        # so EDGAR's companyfacts has none or only old years. Use Yahoo's EPS
        # (contiguous, ~4 yrs) when EDGAR's doesn't reach the latest filed year.
        _eps_note = ""
        _latest = max((int(s.index.max()) for s in (rev, ni) if not s.empty), default=None)
        _yf_eps = snapshot.eps if snapshot is not None else pd.Series(dtype=float)
        if light and _yf_eps.empty and _latest is not None and (
            eps_s.empty or int(eps_s.index.max()) < _latest - 1
        ):
            try:
                _yf_eps = yf_fetch(ticker).eps       # full Yahoo statements, only for this gap
            except FetchError:
                _yf_eps = pd.Series(dtype=float)
        if _latest is not None and not _yf_eps.empty and (
            eps_s.empty or int(eps_s.index.max()) < _latest - 1
        ):
            eps_s = _yf_eps
            _eps_note = "EPS from Yahoo Finance (not available in EDGAR for this filer)"

        # ---- Shares: override for IFRS filers ----
        # Foreign private issuers (IFRS taxonomy) often report total shares
        # across all classes — e.g. Ferrari reports 243M covering both the
        # NYSE-listed RACE shares and Exor's special voting shares. That's
        # not the count that matches the traded price or market cap. For
        # IFRS filers we substitute yfinance's sharesOutstanding so per-share
        # math and valuations stay consistent with the rest of the page.
        shares_series = edgar.shares
        if getattr(edgar, "taxonomy", "us-gaap") == "ifrs-full":
            shares_out = getattr(snapshot, "shares_outstanding", None)
            if shares_out and shares_out > 0:
                # Use whichever index is longest among the series we care about
                idx = set()
                for s in (edgar.revenue, edgar.net_income, edgar.equity, edgar.eps):
                    if not s.empty:
                        idx.update(s.index.tolist())
                if idx:
                    shares_series = pd.Series(
                        float(shares_out),
                        index=sorted(idx),
                        dtype=float,
                    )

        # ---- Data-source note ----
        note_parts = [
            f"Data: SEC EDGAR {getattr(edgar, 'taxonomy', 'us-gaap').upper()} "
            f"({edgar.years_available} yrs)"
        ]
        if rate != 1.0 and getattr(edgar, "currency", None):
            note_parts.append(
                f"converted from {edgar.currency} to USD at {rate:.4f}"
            )
        if getattr(edgar, "taxonomy", "us-gaap") == "ifrs-full" and \
           shares_series is not edgar.shares:
            note_parts.append("shares count from Yahoo Finance")
        if _eps_note:
            note_parts.append(_eps_note)
        if getattr(edgar, "split_note", ""):
            note_parts.append(edgar.split_note)
        note_parts.append(
            "Yahoo Finance (price, market cap, P/E, dividend yield, analyst est.)"
        )
        note = " + ".join(note_parts)
        if snapshot.data_source_note:
            note = f"{snapshot.data_source_note} {note}"

        return _ensure_price(replace(
            snapshot,
            revenue=rev,
            net_income=ni,
            eps=eps_s,
            equity=eq,
            shares=shares_series,
            operating_cash_flow=ocf_s,
            capex=cpx,
            free_cash_flow=fcf_s,
            long_term_debt=debt,
            tax_rate=edgar.tax_rate,
            ebit=ebit_s,
            data_source="edgar+yfinance",
            data_source_note=note,
        ), ticker)

    # ---- EDGAR-only (yfinance snapshot genuinely unavailable) ----
    if edgar is not None and snapshot is None:
        # Snapshot failed (likely a foreign filer with no US-GAAP income
        # statements on Yahoo). yf_fetch raised, but we can still pull the
        # basic info dict — sector, industry, country, summary, and even
        # price/market cap — directly from yfinance.
        _info: dict = {}
        try:
            from data_provider import get_ticker
            _info = get_ticker(ticker).info or {}
            debug_log.info("COMBINED_INFO ticker=%s info=%s", ticker, _info)
        except Exception:
            _info = {}

        _price = None
        try:
            _p = _info.get("currentPrice") or _info.get("regularMarketPrice")
            if _p is not None:
                _price = float(_p)
        except Exception:
            pass

        _cap = None
        try:
            _c = _info.get("marketCap")
            if _c is not None:
                _cap = float(_c)
        except Exception:
            pass

        _pe = None
        try:
            _p_ = _info.get("trailingPE")
            if _p_ is not None:
                _pe = float(_p_)
        except Exception:
            pass

        return _ensure_price(Financials(
            ticker=edgar.ticker,
            revenue=edgar.revenue,
            net_income=edgar.net_income,
            eps=edgar.eps,
            equity=edgar.equity,
            shares=edgar.shares,
            operating_cash_flow=edgar.ocf,
            capex=edgar.capex,
            free_cash_flow=edgar.fcf,
            long_term_debt=edgar.long_term_debt,
            tax_rate=edgar.tax_rate,
            ebit=edgar.ebit,
            current_price=_price,
            market_cap=_cap,
            pe_ratio_ttm=_pe,
            analyst_5yr_growth=None,
            week52_high=(
                float(_info["fiftyTwoWeekHigh"])
                if _info.get("fiftyTwoWeekHigh") is not None else None
            ),
            week52_low=(
                float(_info["fiftyTwoWeekLow"])
                if _info.get("fiftyTwoWeekLow") is not None else None
            ),
            company_name=(
                _info.get("longName") or _info.get("shortName") or edgar.entity_name
            ),
            company_summary=_info.get("longBusinessSummary") or "",
            company_sector=_info.get("sector") or "",
            company_industry=_info.get("industry") or "",
            company_country=_info.get("country") or "",
            exchange=_info.get("exchange") or _info.get("fullExchangeName") or "",
            data_source="edgar",
            data_source_note=(
                f"Data: SEC EDGAR only ({edgar.years_available} yrs) "
                f"+ Yahoo Finance metadata (sector, summary, price)."
            ),
        ), ticker)

    # ---- yfinance-only (EDGAR unavailable: recent IPO, non-SEC filer, etc.) ----
    reason = str(edgar_err) if edgar_err else "unknown"
    note = (
        f"Data: Yahoo Finance only ({snapshot.years_available} yrs of history). "
        f"SEC EDGAR unavailable — {reason}. "
        f"10-year Big 5 windows may show 'n/a' where history is short."
    )
    if snapshot.data_source_note:
        note = f"{snapshot.data_source_note} {note}"
    return _ensure_price(replace(snapshot, data_source="yfinance", data_source_note=note), ticker)
