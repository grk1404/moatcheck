import logging
import inspect
import yfinance as yf

try:
    import yfinance_cache as yfc
except ImportError:  # pragma: no cover
    yfc = None

logger = logging.getLogger(__name__)

# Keep your existing _shared_session setup above or below as needed.
# _shared_session = ...


def _build_yf_ticker(symbol: str, session=None):
    """Instantiate yfinance.Ticker safely across yfinance versions."""
    if session is not None:
        sig = inspect.signature(yf.Ticker.__init__)
        if "session" in sig.parameters:
            try:
                return yf.Ticker(symbol, session=session)
            except TypeError:
                logger.debug("yf.Ticker rejected custom session; using default.")
    return yf.Ticker(symbol)


def get_ticker(symbol: str, session=None, prefer_cache: bool = True):
    """
    Return a ticker client using yfinance_cache when healthy,
    falling back to yfinance.Ticker if yfinance_cache hits a compatibility error.
    """
    active_session = session if session is not None else globals().get("_shared_session")

    if prefer_cache and yfc is not None:
        try:
            if active_session is not None:
                return yfc.Ticker(symbol, session=active_session)
            return yfc.Ticker(symbol)
        except TypeError as exc:
            # Catches pandas 3.x / Python 3.14 tz_localize and isinstance errors in yfc
            logger.warning(
                "yfinance_cache failed for %s (%s); falling back to yfinance.Ticker.",
                symbol,
                exc,
            )
        except Exception as exc:
            logger.warning(
                "Unexpected yfinance_cache error for %s (%s); falling back to yfinance.Ticker.",
                symbol,
                exc,
            )

    return _build_yf_ticker(symbol, session=active_session)