# test_screener.py
"""Standalone Screener tester — mimics screener batch/thread runs with Yahoo telemetry."""
from __future__ import annotations

import os

import argparse
import inspect
import io
import json
import logging
import sys
import threading
import time
import traceback
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
import pandas as pd

os.environ["PYTHONWARNINGS"] = "ignore"
os.environ.setdefault("STREAMLIT_SERVER_HEADLESS", "true")
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")


warnings.filterwarnings("ignore")
for _name in (
    "streamlit",
    "streamlit.runtime",
    "streamlit.runtime.caching",
    "streamlit.runtime.caching.cache_data_api",
    "streamlit.runtime.scriptrunner_utils",
    "streamlit.logger",
    "yfinance",
    "urllib3",
    "yfinance_cache",
):
    _lg = logging.getLogger(_name)
    _lg.handlers = []
    _lg.propagate = False
    _lg.setLevel(logging.CRITICAL)

_stderr = sys.stderr
sys.stderr = io.StringIO()
try:
    import yfinance as yf
    import screener as sc
    import data_provider as dp
    from screener import MIN_SCREENER_SCORE, analyze_ticker
finally:
    sys.stderr = _stderr

from moatcheck.ml_features import ML_FEATURES_14, compute_ml_features, predict_beat_sp500_prob

class _DropScriptRunContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "missing ScriptRunContext" not in record.getMessage()


def install_streamlit_noise_filter() -> None:
    flt = _DropScriptRunContextFilter()
    for name in ("", "streamlit"):
        lg = logging.getLogger(name)
        lg.addFilter(flt)
        for h in lg.handlers:
            h.addFilter(flt)

TEST_TICKERS = [
    "MSFT", "NVDA", "AAPL", "KO", "HRMY", "MU", "AGNC", "AIFU", "AVEX",
    "AMZN", "GOOGL", "META", "JPM", "BAC", "GS", "V", "MA", "UNH", "JNJ", "LLY",
    "ABBV", "MRK", "PG", "COST", "WMT", "HD", "LOW", "MCD", "NKE", "DIS",
    "CAT", "DE", "HON", "GE", "RTX", "XOM", "CVX", "COP", "SLB", "NEE",
    "SO", "AMT", "PLD", "CRM", "ADBE", "NOW", "INTC", "AMD", "QCOM", "TXN",
]

_MODEL_NOTE_PATTERNS = (
    "intrinsic value >",
    "no eps history",
    "fallback",
    "etf / fund",
    "negative eps",
    "no models applicable",
)


@contextmanager
def _quiet_streamlit_and_stdout(quiet_stdout: bool):
    """Silence Streamlit bare-mode warnings and optionally moatcheck's stdout chatter."""
    import streamlit as st
    install_streamlit_noise_filter()

    orig_warning = st.warning
    orig_info = st.info
    orig_success = st.success
    orig_caption = st.caption
    orig_write = st.write

    st.warning = lambda *a, **kw: None
    st.info = lambda *a, **kw: None
    st.success = lambda *a, **kw: None
    st.caption = lambda *a, **kw: None
    st.write = lambda *a, **kw: None

    real_stdout = sys.stdout
    buf = io.StringIO()
    if quiet_stdout:
        sys.stdout = buf
    try:
        yield
    finally:
        sys.stdout = real_stdout
        st.warning = orig_warning
        st.info = orig_info
        st.success = orig_success
        st.caption = orig_caption
        st.write = orig_write



class _BareModeNoiseFilter(logging.Filter):
    _DROP = (
        "missing ScriptRunContext",
        "Thread 'MainThread': missing ScriptRunContext",
        "to view this Streamlit app on a browser",
        "streamlit run ",
    )
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not any(tok in msg for tok in self._DROP)


def silence_streamlit_logs() -> None:
    flt = _BareModeNoiseFilter()
    for name in ("", "streamlit"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.ERROR)
        lg.addFilter(flt)
        for h in lg.handlers:
            h.setLevel(logging.ERROR)
            h.addFilter(flt)
    for name, lg in list(logging.Logger.manager.loggerDict.items()):
        if isinstance(lg, logging.Logger) and "streamlit" in name:
            lg.setLevel(logging.ERROR)
            lg.addFilter(flt)
            for h in lg.handlers:
                h.setLevel(logging.ERROR)
                h.addFilter(flt)


class _FilteredStderr:
    _DROP = (
        "missing ScriptRunContext",
        "to view this Streamlit app on a browser",
        "streamlit run ",
        "Warning: to view this Streamlit app",
        "  command:",
    )

    def __init__(self, inner):
        self._inner = inner
        self._buf = ""

    def write(self, s):
        if not s:
            return 0
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if not any(tok in line for tok in self._DROP):
                self._inner.write(line + "\n")
        return len(s)

    def flush(self):
        s = self._buf.strip()
        if s and not any(tok in self._buf for tok in self._DROP) and not s.endswith("command:"):
            self._inner.write(self._buf)
        self._buf = ""
        self._inner.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self._inner, name)

def _append_jsonl(path: Path | None, record: dict) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record) + "\n"
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o666)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except Exception:
        pass


class YahooTelemetry:
    """Thread-safe telemetry + optional JSONL worker log + fault injection."""

    def __init__(
        self,
        info_drop_after: int = -1,
        ratelimit_after: int = -1,
        ratelimit_prob: float = 0.0,
        bucket_sec: int = 5,
        jsonl_path: Path | None = None,
    ) -> None:
        self.lock = threading.Lock()
        self.info_drop_after = info_drop_after
        self.ratelimit_after = ratelimit_after
        self.ratelimit_prob = max(0.0, min(1.0, ratelimit_prob))
        self.bucket_sec = max(1, bucket_sec)
        self.jsonl_path = jsonl_path

        self.calls = Counter()
        self.errors = Counter()
        self.buckets: dict[int, Counter] = defaultdict(Counter)
        self.latencies_ms: list[float] = []
        self.blackout_hits = 0
        self.injected_429s = 0
        self.sample_errors: list[str] = []
        self.t0 = time.monotonic()
        self._installed = False
        self._origs: dict[str, object] = {}

    def _bucket(self) -> int:
        return int((time.monotonic() - self.t0) // self.bucket_sec) * self.bucket_sec

    @staticmethod
    def classify_error(err: BaseException | str, *, is_retry: bool = False) -> str:
        msg = (f"{type(err).__name__}: {err}" if isinstance(err, BaseException) else str(err)).lower()
        if not msg.strip():
            return "ok"
        if any(p in msg for p in _MODEL_NOTE_PATTERNS):
            return "model_note"
        if "ratelimit" in msg or "429" in msg or "too many requests" in msg or "rate limit" in msg:
            return "rate_limit"
        if "crumb" in msg or "unauthorized" in msg or "401" in msg or "403" in msg:
            return "auth_crumb"
        if "timeout" in msg or "timed out" in msg:
            return "timeout"
        if "empty" in msg or "no data" in msg or "delisted" in msg:
            return "empty"
        if is_retry:
            return "retry_other"
        return "other"

    def _record_call(self, kind: str, symbol: str, latency_ms: float, err_kind: str = "ok") -> None:
        b = self._bucket()
        with self.lock:
            self.calls[kind] += 1
            self.buckets[b][kind] += 1
            self.latencies_ms.append(latency_ms)
        _append_jsonl(
            self.jsonl_path,
            {
                "pid": os.getpid(),
                "t_bucket": b,
                "call": kind,
                "symbol": symbol,
                "latency_ms": round(latency_ms, 1),
                "err_kind": err_kind,
            },
        )

    def _record_error(self, kind: str, detail: str) -> None:
        b = self._bucket()
        with self.lock:
            self.errors[kind] += 1
            self.buckets[b][f"err_{kind}"] += 1
            if len(self.sample_errors) < 12:
                self.sample_errors.append(f"t+{b}s [{kind}] {detail[:140]}")

    def _should_inject_429(self, total_calls: int) -> bool:
        if self.ratelimit_after >= 0 and total_calls > self.ratelimit_after:
            return True
        if self.ratelimit_prob > 0.0:
            return ((total_calls * 2654435761) & 0xFFFF) / 65536.0 < self.ratelimit_prob
        return False

    def install(self) -> None:
        if self._installed:
            return
        self._origs["dp_get_ticker"] = dp.get_ticker
        self._origs["dp_get_live_prices"] = dp.get_live_prices
        self._origs["yf_ticker"] = yf.Ticker

        telemetry = self
        orig_get_ticker = dp.get_ticker
        orig_get_live_prices = dp.get_live_prices
        orig_yf_ticker = yf.Ticker

        def wrapped_get_ticker(symbol: str, session=None, prefer_cache: bool = True):
            start = time.monotonic()
            with telemetry.lock:
                telemetry.calls["get_ticker"] += 1
                n = telemetry.calls["get_ticker"]
                telemetry.buckets[telemetry._bucket()]["get_ticker"] += 1
                drop_info = telemetry.info_drop_after >= 0 and n > telemetry.info_drop_after
                inject_429 = telemetry._should_inject_429(n)

            if inject_429:
                with telemetry.lock:
                    telemetry.injected_429s += 1
                err = RuntimeError("YFRateLimitError: Too Many Requests. Rate limited (simulated)")
                telemetry._record_error("rate_limit", f"get_ticker({symbol}): {err}")
                _append_jsonl(telemetry.jsonl_path, {"pid": os.getpid(), "call": "get_ticker", "symbol": symbol, "err_kind": "rate_limit"})
                raise err

            try:
                t = orig_get_ticker(symbol, session=session, prefer_cache=prefer_cache)
            except Exception as e:
                ek = telemetry.classify_error(e)
                telemetry._record_error(ek, f"get_ticker({symbol}): {e}")
                _append_jsonl(telemetry.jsonl_path, {"pid": os.getpid(), "call": "get_ticker", "symbol": symbol, "err_kind": ek})
                raise
            finally:
                lat = (time.monotonic() - start) * 1000.0
                with telemetry.lock:
                    telemetry.latencies_ms.append(lat)

            if drop_info:
                class _EmptyInfoProxy:
                    def __getattr__(self, name: str):
                        if name == "info":
                            with telemetry.lock:
                                telemetry.blackout_hits += 1
                                hit = telemetry.blackout_hits
                            if hit <= 5:
                                print(f"[SIM] info blackout hit #{hit} (sym={symbol}, call={n})")
                            return {}
                        return getattr(t, name)
                return _EmptyInfoProxy()
            return t

        def wrapped_get_live_prices(symbols):
            start = time.monotonic()
            with telemetry.lock:
                telemetry.calls["get_live_prices"] += 1
                n = telemetry.calls["get_live_prices"]
                telemetry.buckets[telemetry._bucket()]["get_live_prices"] += 1
                inject_429 = telemetry._should_inject_429(n)
            if inject_429:
                with telemetry.lock:
                    telemetry.injected_429s += 1
                err = RuntimeError("YFRateLimitError: 429 get_live_prices (simulated)")
                telemetry._record_error("rate_limit", f"get_live_prices({len(symbols)}): {err}")
                raise err
            try:
                res = orig_get_live_prices(symbols)
                if not res:
                    telemetry._record_error("empty", f"get_live_prices({len(symbols)}) returned empty")
                return res
            except Exception as e:
                telemetry._record_error(telemetry.classify_error(e), f"get_live_prices: {e}")
                raise
            finally:
                with telemetry.lock:
                    telemetry.latencies_ms.append((time.monotonic() - start) * 1000.0)

        def wrapped_yf_ticker(symbol: str, *args, **kwargs):
            ticker_obj = orig_yf_ticker(symbol, *args, **kwargs)
            orig_history = ticker_obj.history

            def wrapped_history(*h_args, **h_kwargs):
                start = time.monotonic()
                with telemetry.lock:
                    telemetry.calls["yf_history"] += 1
                    telemetry.buckets[telemetry._bucket()]["yf_history"] += 1
                try:
                    df = orig_history(*h_args, **h_kwargs)
                    if df is None or getattr(df, "empty", True):
                        telemetry._record_error("empty", f"yf.history({symbol}) empty")
                    return df
                except Exception as e:
                    telemetry._record_error(telemetry.classify_error(e), f"yf.history({symbol}): {e}")
                    raise
                finally:
                    with telemetry.lock:
                        telemetry.latencies_ms.append((time.monotonic() - start) * 1000.0)

            ticker_obj.history = wrapped_history
            return ticker_obj

        dp.get_ticker = wrapped_get_ticker
        dp.get_live_prices = wrapped_get_live_prices
        yf.Ticker = wrapped_yf_ticker
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        dp.get_ticker = self._origs["dp_get_ticker"]  # type: ignore[assignment]
        dp.get_live_prices = self._origs["dp_get_live_prices"]  # type: ignore[assignment]
        yf.Ticker = self._origs["yf_ticker"]  # type: ignore[assignment]
        self._installed = False

    def print_report(self) -> None:
        lats = sorted(self.latencies_ms)
        p50 = lats[len(lats) // 2] if lats else 0.0
        p95 = lats[int(len(lats) * 0.95)] if lats else 0.0
        max_ms = lats[-1] if lats else 0.0

        print("\n[TELEMETRY] Yahoo Call & Error Summary (parent process)")
        print(
            f"  calls={dict(self.calls)} | injected_429s={self.injected_429s} | "
            f"blackout_hits={self.blackout_hits}"
        )
        print(f"  errors={dict(self.errors)}")
        print(f"  latency_ms: p50={p50:.0f}ms | p95={p95:.0f}ms | max={max_ms:.0f}ms")

        if self.buckets:
            print("  timeline (throttle onset check):")
            for sec in sorted(self.buckets):
                print(f"    t+{sec:>3}s: {dict(self.buckets[sec])}")

        if self.sample_errors:
            print("  sample errors:")
            for line in self.sample_errors[:8]:
                print(f"    - {line}")

        if self.jsonl_path and self.jsonl_path.exists():
            by_call = Counter()
            by_err = Counter()
            pids = set()
            for raw in self.jsonl_path.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                rec = json.loads(raw)
                by_call[rec.get("call", "?")] += 1
                if rec.get("err_kind") not in (None, "ok"):
                    by_err[rec["err_kind"]] += 1
                if "pid" in rec:
                    pids.add(rec["pid"])
            print(f"  jsonl_summary ({self.jsonl_path}): pids={len(pids)} calls={dict(by_call)} errs={dict(by_err)}")


def _load_universe(csv_path: str, limit: int | None, tickers_arg: str) -> list[str]:
    if tickers_arg.strip():
        syms = [t.strip().upper() for t in tickers_arg.split(",") if t.strip()]
    else:
        p = Path(csv_path)
        syms = []
        if csv_path and p.exists():
            try:
                df = pd.read_csv(p)
                col = next((c for c in ("ticker", "symbol", "Ticker", "Symbol") if c in df.columns), None)
                if col:
                    syms = [str(s).strip().upper() for s in df[col].dropna() if str(s).strip()]
            except Exception:
                syms = []
        if not syms:
            syms = list(TEST_TICKERS)

    if limit is not None:
        limit = max(0, limit)
        if limit > len(syms) and not tickers_arg.strip():
            syms = (syms * ((limit // len(syms)) + 1))[:limit]
        else:
            syms = syms[:limit]
    return syms


def _install_cache_sandbox(sandbox_path: Path):
    orig_load = sc._load_screener_cache
    orig_save = sc._save_screener_cache

    def _sandbox_load() -> dict:
        if not sandbox_path.exists():
            return {}
        try:
            return json.loads(sandbox_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _sandbox_save(cache: dict) -> None:
        sandbox_path.parent.mkdir(parents=True, exist_ok=True)
        sandbox_path.write_text(json.dumps(cache), encoding="utf-8")

    sc._load_screener_cache = _sandbox_load
    sc._save_screener_cache = _sandbox_save
    return orig_load, orig_save


def _run_sim_pass(args: argparse.Namespace, batch: list[str], telemetry: YahooTelemetry) -> int:
    orig_min_batch = getattr(sc, "PROCESS_MIN_BATCH", None)
    orig_cache_hooks = None
    sandbox_file = Path("data/screener/.test_screener_cache.json")

    if args.force_threads and orig_min_batch is not None:
        sc.PROCESS_MIN_BATCH = len(batch) + 1
        print(f"[SIM] Forcing threads (PROCESS_MIN_BATCH={sc.PROCESS_MIN_BATCH})")

    if args.no_cache:
        orig_cache_hooks = _install_cache_sandbox(sandbox_file)
        if sandbox_file.exists():
            sandbox_file.unlink()
        print(f"[SIM] Cache sandboxed -> {sandbox_file}")

    sig = inspect.signature(sc.deep_analyze_batch)
    kwargs: dict[str, object] = {}
    if "max_workers" in sig.parameters:
        kwargs["max_workers"] = args.sim_workers
    elif "workers" in sig.parameters:
        kwargs["workers"] = args.sim_workers
    if "show_live" in sig.parameters:
        kwargs["show_live"] = False

    t0 = time.time()
    orig_stderr = sys.stderr
    if args.quiet_moatcheck:
        sys.stderr = _FilteredStderr(orig_stderr)
    try:
        try:
            with _quiet_streamlit_and_stdout(args.quiet_moatcheck):
                res = sc.deep_analyze_batch(batch, **kwargs)
        finally:
            if args.quiet_moatcheck:
                sys.stderr.flush()
                sys.stderr = orig_stderr
    finally:
        if args.force_threads and orig_min_batch is not None:
            sc.PROCESS_MIN_BATCH = orig_min_batch
        if orig_cache_hooks is not None:
            sc._load_screener_cache, sc._save_screener_cache = orig_cache_hooks

    dt = time.time() - t0
    rows = list(res.values()) if isinstance(res, dict) else (list(res) if res else [])
    total = len(rows)
    scored = sum(1 for r in rows if getattr(r, "score", None) is not None)
    no_px = sum(1 for r in rows if getattr(r, "stock_price", None) is None)
    blank_ex = sum(1 for r in rows if not (getattr(r, "exchange", None) or "").strip())
    retries = sum(1 for r in rows if getattr(r, "verdict", "") == "Retry")
    err_buckets = Counter(
        telemetry.classify_error(getattr(r, "error", "") or "", is_retry=(getattr(r, "verdict", "") == "Retry"))
        for r in rows
        if getattr(r, "error", None) or getattr(r, "verdict", "") == "Retry"
    )

    print(
        f"DONE in {dt:.1f}s | rows={total}/{len(batch)} | scored={scored} | "
        f"missing_price={no_px} | blank_exchange={blank_ex} | verdict_retry={retries} | "
        f"row_err_buckets={dict(err_buckets)}"
    )
    telemetry.print_report()
    return 1 if (no_px or blank_ex or retries > 0) else 0


def _run_one(ticker: str, telemetry: YahooTelemetry) -> dict:
    t0 = time.time()
    try:
        with _quiet_streamlit_and_stdout(True):
            row = analyze_ticker(ticker, thresholds=None, time_horizon="10y", discount_rate=0.15, mos=0.5)
        elapsed = time.time() - t0
        if row is None:
            return {"ticker": ticker, "transient": False, "missing_px": True, "blank_exch": True, "err_kind": "dropped", "line": f"{ticker:<8} | DROPPED"}
        exch = (getattr(row, "exchange", None) or "").strip()
        is_trans = bool(getattr(row, "transient", False))
        missing_px = getattr(row, "stock_price", None) is None
        blank_exch = exch == ""
        err_txt = (row.error or "")[:80]
        err_kind = telemetry.classify_error(err_txt, is_retry=(row.verdict == "Retry"))
        score = f"{row.score:.1f}" if row.score is not None else "n/a"
        price = f"${row.stock_price:.2f}" if not missing_px else "NONE"
        ml_s = f"{row.ml_score:.1f}" if getattr(row, "ml_score", None) is not None else "n/a"
        return {
            "ticker": row.ticker,
            "transient": is_trans,
            "missing_px": missing_px,
            "blank_exch": blank_exch,
            "err_kind": err_kind,
            "line": f"{row.ticker:<8} | {exch:<6} | {'T' if is_trans else '-':<1} | {score:<6} | {row.verdict:<12} | {price:<10} | {ml_s:<8} | {elapsed:4.1f}s | {err_kind}",
        }
    except Exception as e:
        elapsed = time.time() - t0
        traceback.print_exc()
        return {"ticker": ticker, "transient": True, "missing_px": True, "blank_exch": True, "err_kind": telemetry.classify_error(e, is_retry=True), "line": f"{ticker:<8} | CRASH"}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone Screener tester.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=45)
    parser.add_argument("--tickers", type=str, default="")
    parser.add_argument("--csv", default="data/screener/screener_results_latest.csv")
    parser.add_argument("--sim-pass", action="store_true")
    parser.add_argument("--sim-workers", type=int, default=10)
    parser.add_argument("--force-threads", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--quiet-moatcheck", action="store_true")
    parser.add_argument("--telemetry-log", type=str, default="")
    parser.add_argument("--simulate-info-drop-after", type=int, default=-1)
    parser.add_argument("--simulate-ratelimit-after", type=int, default=-1)
    parser.add_argument("--ratelimit-prob", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    batch = _load_universe(args.csv, args.limit, args.tickers)
    jsonl_path = Path(args.telemetry_log) if args.telemetry_log else None
    if jsonl_path and jsonl_path.exists():
        jsonl_path.unlink()

    telemetry = YahooTelemetry(
        info_drop_after=args.simulate_info_drop_after,
        ratelimit_after=args.simulate_ratelimit_after,
        ratelimit_prob=args.ratelimit_prob,
        jsonl_path=jsonl_path,
    )
    telemetry.install()
    orig_stderr = sys.stderr
    if args.quiet_moatcheck:
        sys.stderr = _FilteredStderr(orig_stderr)
    try:
        if args.sim_pass:
            sys.exit(_run_sim_pass(args, batch, telemetry))

        workers = max(1, args.workers)
        t0 = time.time()
        results: list[dict] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_one, t, telemetry): t for t in batch}
            for fut in as_completed(futures):
                rec = fut.result()
                results.append(rec)
                print(rec["line"])

        err_buckets = Counter(r["err_kind"] for r in results if r["err_kind"] not in ("ok", "model_note"))
        print(
            f"DONE in {time.time() - t0:.1f}s | "
            f"missing_price={sum(r['missing_px'] for r in results)}/{len(results)} | "
            f"transient={sum(r['transient'] for r in results)}/{len(results)} | buckets={dict(err_buckets)}"
        )
        telemetry.print_report()
    finally:
        telemetry.uninstall()
        if args.quiet_moatcheck:
            sys.stderr.flush()
            sys.stderr = orig_stderr


if __name__ == "__main__":
    main()
