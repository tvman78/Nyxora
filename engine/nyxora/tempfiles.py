"""Per-job temporary workspaces that always clean up (success, cancel or error)."""
from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path

from .config import paths
from .logs import get

log = get("temp")


class TempWorkspace:
    def __init__(self, label: str = "job", root: Path | None = None) -> None:
        self.root = root or paths.temp
        self.dir = self.root / f"{label}-{uuid.uuid4().hex[:10]}"

    def __enter__(self) -> "TempWorkspace":
        self.dir.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(self, *exc) -> None:
        self.cleanup()

    def file(self, name: str) -> Path:
        return self.dir / name

    def cleanup(self) -> None:
        if self.dir.exists():
            shutil.rmtree(self.dir, ignore_errors=True)
            log.debug("temp cleaned: %s", self.dir.name)


def sweep_stale(max_age_hours: float = 12.0, root: Path | None = None) -> int:
    """Remove workspaces left behind by a crash or forced quit."""
    root = root or paths.temp
    if not root.exists():
        return 0
    cutoff = time.time() - max_age_hours * 3600
    removed = 0
    for child in root.iterdir():
        try:
            if child.stat().st_mtime < cutoff:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue
    if removed:
        log.info("removed %d stale temp item(s)", removed)
    return removed
