# data_provider.py — shared yfinance / yfinance_cache helpers
import logging
import inspect
import yfinance as yf
import time
import pandas as pd

try:
    import yfinance_cache as yfc
except ImportError:  # pragma: no cover
    yfc = None

logger = logging.getLogger(__name__)

import requests



import threading

_AUTH_RESET_LOCK = threading.Lock()

def reset_yfinance_auth_state() -> None:
    """Clear yfinance singleton YfData cookie/crumb/session so next call re-authenticates."""
    try:
        from yfinance.data import YfData
        yd = YfData()
        yd._crumb = None
        yd._cookie = None
        try:
            from yfinance import utils
            yd._session = utils.new_session()
        except Exception:
            import requests
            yd._session = requests.Session()
    except Exception:
        pass


def get_info_with_retry(symbol: str, attempts: int = 3) -> dict:
    """Fetch .info with 401 auth-reset-and-retry. Use instead of .info in concurrent code."""
    import time, requests
    for i in range(attempts):
        try:
            return get_ticker(symbol, prefer_cache=False).info or {}
        except requests.exceptions.HTTPError as e:
            resp = getattr(e, "response", None)
            if resp is not None and resp.status_code == 401 and i < attempts - 1:
                reset_yfinance_auth_state()
                time.sleep(1 + i)
                continue
            raise
    return {}

def _get_session():
    """Per-thread requests.Session (requests.Session is not thread-safe)."""
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        s.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
        })
        _thread_local.session = s
    return _thread_local.session

import threading
_thread_local = threading.local()
_FORCE_PLAIN_YF = False


def disable_yfinance_cache() -> None:
    """Call in worker processes so child workers never contend on yfinance_cache."""
    global _FORCE_PLAIN_YF
    _FORCE_PLAIN_YF = True

def _build_yf_ticker(symbol: str, session=None):    
    return yf.Ticker(symbol)

def get_ticker(symbol: str, session=None, prefer_cache: bool = True):
    """
    Return a ticker client using yfinance_cache when healthy,
    falling back to yfinance.Ticker if yfinance_cache hits a compatibility error.
    """
    active_session = session if session is not None else _get_session()

    if prefer_cache and not _FORCE_PLAIN_YF and yfc is not None:
        try:
            return yfc.Ticker(symbol)
        except TypeError:
            pass # pandas 3.x incompatibility — fall through to plain yfinance
        except Exception:
             pass   # any other yfc failure — fall through

    return yf.Ticker(symbol)



def get_live_quote(sym: str, retries: int = 2, allow_info: bool = False) -> tuple[float | None, float | None]:
    """(last_price, previous_close) using chart history first; .info is opt-in."""
    sym = (sym or "").strip().upper()
    if not sym:
        return None, None

    try:
        h = _build_yf_ticker(sym).history(period="5d", auto_adjust=False)
        if h is not None and not h.empty and "Close" in h:
            col = h["Close"].dropna()
            if len(col) >= 2:
                last, prev = float(col.iloc[-1]), float(col.iloc[-2])
                if last > 0 and prev > 0:
                    return last, prev
            elif len(col) == 1 and float(col.iloc[-1]) > 0:
                return float(col.iloc[-1]), None
    except Exception as e:
        logger.debug("LIVE_QUOTE_HIST_ERR sym=%s err=%r", sym, e)

    if not allow_info:
        return None, None

    for attempt in range(retries):
        try:
            info = _build_yf_ticker(sym).info or {}
            last = info.get("currentPrice") or info.get("regularMarketPrice")
            prev = info.get("previousClose") or info.get("regularMarketPreviousClose")
            if last is not None and float(last) > 0:
                prev_f = float(prev) if prev is not None and float(prev) > 0 else None
                return float(last), prev_f
            if info:
                break
        except Exception as e:
            err_l = f"{type(e).__name__} {e}".lower()
            if ("ratelimit" in err_l or "too many" in err_l or "429" in err_l) and attempt < retries - 1:
                time.sleep(2 ** attempt + 1)
                continue
            logger.debug("LIVE_QUOTE_INFO_ERR sym=%s err=%r", sym, e)
            break

    return None, None


def get_live_prices(symbols, fallback_single: bool = False) -> dict[str, tuple[float, float, str]]:
    """{symbol: (last, prev, date)} — batch yf.download first, per-ticker fallback."""
    import yfinance as yf
    import pandas as pd

    syms = [str(s).strip().upper() for s in symbols if s and str(s).strip()]
    out: dict[str, tuple[float, float, str]] = {}
    if not syms:
        return out

    for i in range(0, len(syms), 200):
        part = syms[i:i + 200]
        try:
            d = yf.download(part, period="10d", progress=False, threads=min(4, len(part)),
                            session=_get_session(), auto_adjust=False)
            if d is None or d.empty:
                continue
            close = (d["Close"] if isinstance(d.columns, pd.MultiIndex)
                     else d[["Close"]].rename(columns={"Close": part[0]}))
        except Exception:
            continue
        for sym in part:
            if sym not in close.columns:
                continue
            col = close[sym].dropna()
            if len(col) < 2:
                continue
            last, prev = float(col.iloc[-1]), float(col.iloc[-2])
            if last > 0 and prev > 0:
                out[sym] = (last, prev, pd.Timestamp(col.index[-1]).strftime("%Y-%m-%d"))

    # fallback to per-ticker only when explicitly requested (avoids 429 storms in bulk runs)
    for sym in ([s for s in syms if s not in out] if fallback_single else []):
        last, prev = get_live_quote(sym)
        if last is not None and last > 0:
            prev_val = float(prev) if prev is not None else float(last)
            out[sym] = (float(last), prev_val, pd.Timestamp.now().strftime("%Y-%m-%d"))

    return out