from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from data_provider import get_ticker


@dataclass
class CrossSignal:
    symbol: str
    cross_type: str  # "golden_cross" | "death_cross" | "none" | "insufficient_data"
    is_fresh: bool = False
    is_above_200: bool | None = None
    last_price: float | None = None
    sma50: float | None = None
    sma200: float | None = None
    spread_pct: float | None = None
    days_since_cross: int | None = None
    crossed_on: str | None = None


def _normalize_yf_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace(".", "-")


def _prepare_sma_series(closes: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series] | None:
    """Clean close prices and return (cleaned_closes, sma50, sma200) or None if insufficient."""
    if closes is None or closes.empty:
        return None

    s = closes.dropna().copy()
    if isinstance(s.index, pd.DatetimeIndex) and s.index.tz is not None:
        s.index = s.index.tz_localize(None)

    if len(s) < 201:
        return None

    return s, s.rolling(50).mean(), s.rolling(200).mean()


def _find_recent_cross(
    s: pd.Series,
    sma50: pd.Series,
    sma200: pd.Series,
    direction: str,
    lookback_days: int,
) -> tuple[int, str | None] | None:
    """Find the most recent crossover in `direction` ('up' or 'down') within `lookback_days`."""
    n = len(s)
    start_idx = max(1, n - max(1, lookback_days))

    for idx in range(n - 1, start_idx - 1, -1):
        prev_50, prev_200 = float(sma50.iloc[idx - 1]), float(sma200.iloc[idx - 1])
        now_50, now_200 = float(sma50.iloc[idx]), float(sma200.iloc[idx])
        if not (
            prev_50 == prev_50
            and prev_200 == prev_200
            and now_50 == now_50
            and now_200 == now_200
        ):
            continue

        matched = (
            (prev_50 <= prev_200 and now_50 > now_200)
            if direction == "up"
            else (prev_50 >= prev_200 and now_50 < now_200)
        )
        if matched:
            days_ago = (n - 1) - idx
            dt_str = (
                pd.Timestamp(s.index[idx]).strftime("%Y-%m-%d")
                if isinstance(s.index, pd.DatetimeIndex)
                else None
            )
            return days_ago, dt_str

    return None


def _build_signal(
    closes: pd.Series,
    symbol: str,
    direction: str,
    cross_name: str,
    lookback_days: int,
) -> CrossSignal:
    sym = symbol.strip().upper()
    prepared = _prepare_sma_series(closes)
    if prepared is None:
        return CrossSignal(symbol=sym, cross_type="insufficient_data")

    s, sma50, sma200 = prepared
    last_price = float(s.iloc[-1])
    cur_50 = float(sma50.iloc[-1])
    cur_200 = float(sma200.iloc[-1])
    if cur_200 <= 0 or cur_50 != cur_50 or cur_200 != cur_200:
        return CrossSignal(symbol=sym, cross_type="insufficient_data", last_price=last_price)

    spread_pct = ((cur_50 - cur_200) / cur_200) * 100.0
    is_above_200 = cur_50 > cur_200
    hit = _find_recent_cross(s, sma50, sma200, direction=direction, lookback_days=lookback_days)

    if hit is not None:
        days_ago, dt_str = hit
        return CrossSignal(
            symbol=sym,
            cross_type=cross_name,
            is_fresh=True,
            is_above_200=is_above_200,
            last_price=last_price,
            sma50=cur_50,
            sma200=cur_200,
            spread_pct=spread_pct,
            days_since_cross=days_ago,
            crossed_on=dt_str,
        )

    return CrossSignal(
        symbol=sym,
        cross_type="none",
        is_fresh=False,
        is_above_200=is_above_200,
        last_price=last_price,
        sma50=cur_50,
        sma200=cur_200,
        spread_pct=spread_pct,
    )


def detect_golden_cross(
    closes: pd.Series,
    symbol: str = "",
    lookback_days: int = 10,
) -> CrossSignal:
    """Detect a 50-day SMA crossing above a 200-day SMA."""
    return _build_signal(
        closes=closes,
        symbol=symbol,
        direction="up",
        cross_name="golden_cross",
        lookback_days=lookback_days,
    )


def detect_death_cross(
    closes: pd.Series,
    symbol: str = "",
    lookback_days: int = 10,
) -> CrossSignal:
    """Detect a 50-day SMA crossing below a 200-day SMA."""
    return _build_signal(
        closes=closes,
        symbol=symbol,
        direction="down",
        cross_name="death_cross",
        lookback_days=lookback_days,
    )


def scan_crosses(
    symbols: Iterable[str],
    lookback_days: int = 10,
    history_period: str = "2y",
) -> dict[str, dict[str, CrossSignal]]:
    """Scan symbols once and return {'golden': {sym: CrossSignal}, 'death': {sym: CrossSignal}}."""
    golden_map: dict[str, CrossSignal] = {}
    death_map: dict[str, CrossSignal] = {}
    unique_syms = sorted({str(s).strip().upper() for s in symbols if s and str(s).strip()})

    for sym in unique_syms:
        yf_sym = _normalize_yf_symbol(sym)
        try:
            hist = get_ticker(yf_sym).history(period=history_period)
        except Exception:
            golden_map[sym] = CrossSignal(symbol=sym, cross_type="insufficient_data")
            death_map[sym] = CrossSignal(symbol=sym, cross_type="insufficient_data")
            continue

        if hist is None or hist.empty or "Close" not in hist.columns:
            golden_map[sym] = CrossSignal(symbol=sym, cross_type="insufficient_data")
            death_map[sym] = CrossSignal(symbol=sym, cross_type="insufficient_data")
            continue

        closes = hist["Close"]
        golden_map[sym] = detect_golden_cross(closes, symbol=sym, lookback_days=lookback_days)
        death_map[sym] = detect_death_cross(closes, symbol=sym, lookback_days=lookback_days)

    return {"golden": golden_map, "death": death_map}