# cache_utils.py
from pathlib import Path
import os
import shutil


def clear_yfinance_cache(ticker: str | None = None) -> bool:
    """Clear cached yfinance data. If `ticker` is given, only that ticker's cache."""
    potential_dirs = [
        Path(os.path.expanduser("~")) / "AppData" / "Local" / "py-yfinance-cache",
        Path(os.path.expanduser("~")) / ".cache" / "py-yfinance-cache",
        Path("py-yfinance-cache"),
    ]
    cleared = False
    for base_dir in potential_dirs:
        if not base_dir.exists():
            continue
        if ticker:
            ticker_dir = base_dir / ticker.upper()
            if ticker_dir.exists():
                shutil.rmtree(ticker_dir)
                cleared = True
        else:
            shutil.rmtree(base_dir)
            cleared = True
    return cleared