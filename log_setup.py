import logging
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = LOG_DIR / "screener_debug.log"

debug_log = logging.getLogger("moatcheck.screener.debug")
debug_log.setLevel(logging.DEBUG)
debug_log.propagate = False

if not any(
    isinstance(h, logging.FileHandler) and Path(h.baseFilename) == LOG_PATH
    for h in debug_log.handlers
):
    _fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    debug_log.addHandler(_fh)