"""Logging chuẩn cho DeepStream + Smart VMS:
- RotatingFileHandler (logs/app.log) + console stdout
- MaskCredentials che user:pass trong URL RTSP ở mọi dòng log
- tlog() tương thích format [FPS] và [CAM_ERROR] cho tools/check_fps.py
"""
import logging
import os
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "app.log"
FORMAT = "%(asctime)s | %(levelname)-7s | %(threadName)-16s | %(name)-14s | %(message)s"
MAX_BYTES = 5 * 1024 * 1024
BACKUP_COUNT = 3

RESET = "\033[0m"
COLORS = {
    "capture": "\033[31m",
    "tracking": "\033[32m",
    "person": "\033[33m",
    "crowd": "\033[33m",
    "event": "\033[35m",
    "token": "\033[36m",
    "fps": "\033[96m",
    "cam_error": "\033[91m",
}

_LOGGING_CONFIGURED = False


class MaskCredentials(logging.Filter):
    """Che user:pass trong URL (rtsp://user:pass@...) ở MỌI dòng log."""
    _pat = re.compile(r"(\w+://)[^@/\s]+@")

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = self._pat.sub(r"\1***:***@", record.getMessage())
        record.args = None
        return True


def setup_logging(level: str = "INFO") -> None:
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return
    os.makedirs(LOG_DIR, exist_ok=True)
    log_level = (level or "INFO").strip().upper()
    formatter = logging.Formatter(FORMAT)

    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(MaskCredentials())

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(log_level)
    console.setFormatter(formatter)
    console.addFilter(MaskCredentials())

    root = logging.getLogger()
    root.setLevel(log_level)
    root.handlers.clear()
    root.addHandler(file_handler)
    root.addHandler(console)
    _LOGGING_CONFIGURED = True


def tlog(channel: str, *args) -> None:
    color = COLORS.get(channel, "")
    prefix = f"[{channel.upper()}]"
    message = " ".join(str(a) for a in args)
    if color:
        print(f"{color}{prefix} {message}{RESET}")
    else:
        print(f"{prefix} {message}")
    sys.stdout.flush()
