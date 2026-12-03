"""Logging: rotating file + in-memory ring buffer that the UI can copy or export."""
from __future__ import annotations

import collections
import logging
import logging.handlers
import threading
from pathlib import Path

from . import __version__
from .config import paths

_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


class RingBufferHandler(logging.Handler):
    def __init__(self, capacity: int = 5000) -> None:
        super().__init__()
        self._lines: collections.deque[str] = collections.deque(maxlen=capacity)
        self._lock_buf = threading.Lock()
        self.setFormatter(logging.Formatter(_FORMAT))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record)
        except Exception:
            return
        with self._lock_buf:
            self._lines.append(line)

    def text(self) -> str:
        with self._lock_buf:
            return "\n".join(self._lines)


ring = RingBufferHandler()
_configured = False


def setup(level: int = logging.INFO) -> logging.Logger:
    global _configured
    root = logging.getLogger("nyxora")
    if _configured:
        return root
    root.setLevel(level)
    root.addHandler(ring)
    try:
        paths.logs.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            paths.logs / "nyxora.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        fh.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(fh)
    except OSError:
        pass
    _configured = True
    return root


def report() -> str:
    """Full diagnostic report: version, hardware and recent log lines."""
    from .hardware import detect

    hw = detect()
    head = [
        f"Nyxora engine {__version__}",
        f"OS: {hw.os} | CPU: {hw.cpu} ({hw.cpu_threads} threads)",
        f"Torch: {'yes' if hw.torch_available else 'no'} | Best device: {hw.best.kind} {hw.best.name}",
        "-" * 60,
    ]
    return "\n".join(head) + "\n" + ring.text()


def export(target: Path) -> Path:
    target.write_text(report(), encoding="utf-8")
    return target


def get(name: str) -> logging.Logger:
    return logging.getLogger(f"nyxora.{name}")
