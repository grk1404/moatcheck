# ml_features.py
"""Compute the 14 ML features for live inference, matching build_training_dataset.py."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ML_FEATURES_14: list[str] = [
    "roic_5y",
    "roic_10y",
    "roic_10y_min",
    "eps_5y",
    "sales_5y",
    "fcf_5y",
    "equity_5y",
    "pe",
    "pe_vs_hist_median",
    "pe_vs_10y_median",
    "pe_pct_rank",
    "roic_trend",
    "eps_growth_accel",
    "sales_growth_accel",
]

def ml_score_band(prob_0_100: float | None) -> tuple[str, str]:
    """Return (short label, one-line plain-English meaning) for a 0-100 ML Score."""
    if prob_0_100 is None or prob_0_100 != prob_0_100:  # None or NaN
        return "n/a", "Not enough data to score."
    p = float(prob_0_100)
    if p >= 70:
        return "Strong", "Model ranks this near the top of the universe — historically similar profiles beat the S&P 500 most of the time."
    if p >= 55:
        return "Favorable", "Above the S&P 500 base rate — historically similar profiles beat the index more often than not."
    if p >= 45:
        return "Neutral", "About average — roughly as likely as the typical S&P 500 stock to beat the index over 3 years."
    if p >= 30:
        return "Below average", "Historically similar profiles lagged the S&P 500 more often than not over 3 years."
    return "Weak", "Model ranks this near the bottom — historically similar profiles underperformed the S&P 500 over 3 years."

def _cagr(series: pd.Series | None, years: int) -> float | None:
    if series is None or len(series) < years + 1:
        return None
    s = series.sort_index()
    start, end = s.iloc[-(years + 1)], s.iloc[-1]
    if pd.isna(start) or pd.isna(end) or start <= 0 or end <= 0:
        return None
    return float((end / start) ** (1.0 / years) - 1.0)


def _accel(series: pd.Series | None, base: float | None, short: int = 3) -> float:
    if base is None or pd.isna(base):
        return np.nan
    s = _cagr(series, short)
    if s is None or pd.isna(s):
        return np.nan
    d = s - base
    return float(d) if abs(d) <= 3.0 else np.nan


def _normalize_price_series(series: Any) -> pd.Series | None:
    if not isinstance(series, pd.Series) or series.empty:
        return None
    s = series.dropna().sort_index()
    if s.empty:
        return None
    if isinstance(s.index, pd.DatetimeIndex) and s.index.tz is not None:
        s.index = s.index.tz_localize(None)
    return s


def _price_series(fin: Any, price_history: pd.Series | None = None) -> pd.Series | None:
    """Best-effort historical price series from explicit argument or `fin` attributes."""
    explicit = _normalize_price_series(price_history)
    if explicit is not None:
        return explicit

    if fin is None:
        return None
    for attr in ("price_history", "history", "prices", "close", "price"):
        s = _normalize_price_series(getattr(fin, attr, None))
        if s is not None:
            return s
    return None


def _big5_5y_value(big5: Any, attr: str) -> float:
    if big5 is None:
        return np.nan
    metric = getattr(big5, attr, None)
    vals = getattr(metric, "values", None) if metric is not None else None
    if not isinstance(vals, dict):
        return np.nan
    raw = vals.get(5, vals.get("5"))
    if raw is None or pd.isna(raw):
        return np.nan
    return float(raw)


def compute_ml_features(fin: Any, big5: Any, pe_ttm: float | None, price_history: pd.Series | None = None,) -> dict[str, float]:
    """Build the 14-feature dict for one ticker.

    Returns NaN for features that cannot be computed — the Pipeline's SimpleImputer
    fills them with the training median during inference.
    """
    out: dict[str, float] = {k: np.nan for k in ML_FEATURES_14}

    # --- 5y growth / moat metrics from big5 ---
    for k, attr in (
        ("roic_5y", "roic"),
        ("eps_5y", "eps"),
        ("sales_5y", "sales"),
        ("fcf_5y", "fcf"),
        ("equity_5y", "equity"),
    ):
        out[k] = _big5_5y_value(big5, attr)

    # FCF: derive from OCF - |capex| like build_training_dataset.py,
    # falling back to big5.fcf if aligned 5y CAGR isn't available.
    try:
        _ocf = getattr(fin, "operating_cash_flow", None)
        _capex = getattr(fin, "capex", None)
        if (
            isinstance(_ocf, pd.Series)
            and isinstance(_capex, pd.Series)
            and not _ocf.empty
            and not _capex.empty
        ):
            _ocf_s = _ocf.dropna()
            _cap_s = _capex.dropna()
            if isinstance(_ocf_s.index, pd.DatetimeIndex):
                _ocf_s = _ocf_s.copy()
                _ocf_s.index = _ocf_s.index.year
            if isinstance(_cap_s.index, pd.DatetimeIndex):
                _cap_s = _cap_s.copy()
                _cap_s.index = _cap_s.index.year

            _aligned = pd.concat(
                [_ocf_s.rename("ocf"), _cap_s.rename("capex")],
                axis=1,
            ).dropna()

            if not _aligned.empty:
                _fcf_series = (
                    (_aligned["ocf"] - _aligned["capex"].abs())
                    .dropna()
                    .sort_index()
                )
                _fcf_5y = _cagr(_fcf_series, 5)
                if _fcf_5y is not None and not pd.isna(_fcf_5y):
                    out["fcf_5y"] = float(_fcf_5y)
    except Exception:
        pass

    if pd.isna(out["fcf_5y"]):
        out["fcf_5y"] = _big5_5y_value(big5, "fcf")
    
    # --- Current P/E (GAAP, matching training: price / last positive GAAP EPS) ---
    _gaap_pe: float | None = None
    if getattr(fin, "current_price", None) and fin is not None and not fin.eps.empty:
        _eps_last = fin.eps.dropna().iloc[-1] if not fin.eps.dropna().empty else None
        if _eps_last is not None and pd.notna(_eps_last) and _eps_last > 0:
            _gaap_pe = float(fin.current_price) / float(_eps_last)
    if _gaap_pe is not None and 0 < _gaap_pe <= 100:
        out["pe"] = _gaap_pe
    elif pe_ttm is not None and pd.notna(pe_ttm) and 0 < float(pe_ttm) <= 100:
        out["pe"] = float(pe_ttm)

    # --- ROIC series features (10y mean, 10y min, 3y trend) ---
    roic_series = getattr(big5, "roic_by_year", None) if big5 is not None else None
    if isinstance(roic_series, pd.Series) and not roic_series.empty:
        rs = roic_series.dropna().sort_index()
        if len(rs) >= 10:
            tail10 = rs.tail(10)
            m10 = float(tail10.mean())
            out["roic_10y"] = m10 if abs(m10) <= 1.0 else np.nan
            mn = float(tail10.min())
            out["roic_10y_min"] = mn if abs(mn) <= 1.5 else np.nan
        if len(rs) >= 6:
            trend = float(rs.tail(3).mean() - rs.iloc[-6:-3].mean())
            out["roic_trend"] = float(np.clip(trend, -1.0, 1.0))

    # --- EPS / sales acceleration (3y CAGR - 5y CAGR) ---
    eps = fin.eps.dropna().sort_index() if (fin is not None and getattr(fin, "eps", None) is not None and not fin.eps.empty) else None
    rev = fin.revenue.dropna().sort_index() if (fin is not None and getattr(fin, "revenue", None) is not None and not fin.revenue.empty) else None

    if eps is not None and not pd.isna(out["eps_5y"]):
        out["eps_growth_accel"] = _accel(eps, out["eps_5y"], short=3)
    if rev is not None and not pd.isna(out["sales_5y"]):
        out["sales_growth_accel"] = _accel(rev, out["sales_5y"], short=3)

    # --- P/E vs historical / 10y median / percentile rank ---
    price_close = _price_series(fin, price_history)
    if (
        eps is not None
        and price_close is not None
        and isinstance(price_close.index, pd.DatetimeIndex)
        and len(eps) >= 3
        and not pd.isna(out["pe"])
    ):
        pes: list[float] = []
        for y, eps_val in eps.items():
            if pd.isna(eps_val) or eps_val <= 0:
                continue
            dt = pd.Timestamp(f"{int(y)}-12-31")
            pos = int(price_close.index.get_indexer([dt], method="pad")[0])
            if pos == -1:
                continue
            px = price_close.iloc[pos]
            if pd.notna(px) and px > 0:
                pev = float(px / eps_val)
                if 0 < pev <= 150:
                    pes.append(pev)

        if pes:
            pes_s = pd.Series(pes, dtype=float)
            if len(pes_s) >= 3 and pes_s.median() > 0:
                out["pe_vs_hist_median"] = float(np.clip(out["pe"] / pes_s.median(), 0.1, 10.0))
            tail10_pe = pes_s.tail(10)
            if len(tail10_pe) >= 5 and tail10_pe.median() > 0:
                out["pe_vs_10y_median"] = float(np.clip(out["pe"] / tail10_pe.median(), 0.1, 10.0))
            if len(pes_s) >= 5:
                out["pe_pct_rank"] = float((pes_s <= out["pe"]).mean())

    return out


def predict_beat_sp500_prob(
    feature_dict: dict[str, Any],
    model_path: str | Path = "data/moat_ml_model.pkl",
) -> float:
    """Score a single ticker's 14-feature dict using the saved pipeline."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved ML model not found at: {path}")

    artifact = joblib.load(path)
    if isinstance(artifact, dict):
        pipeline = artifact.get("pipeline") or artifact.get("model")
        cols = list(artifact.get("features") or ML_FEATURES_14)
    else:
        pipeline = artifact
        cols = list(getattr(pipeline, "feature_names_in_", ML_FEATURES_14))

    row = pd.DataFrame([{c: feature_dict.get(c, np.nan) for c in cols}], columns=cols)
    X = row.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return float(pipeline.predict_proba(X)[0, 1])