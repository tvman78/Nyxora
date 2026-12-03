"""Application directories and engine-wide settings."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import APP_NAME


def _base_data_dir() -> Path:
    override = os.environ.get("NYXORA_HOME")
    if override:
        return Path(override)
    if sys.platform == "win32":
        root = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(root) / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP_NAME.lower()


@dataclass
class Paths:
    root: Path = field(default_factory=_base_data_dir)

    @property
    def temp(self) -> Path:
        return self.root / "temp"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def models(self) -> Path:
        return Path(os.environ.get("NYXORA_MODELS", self.root / "models"))

    @property
    def qp(self) -> Path:
        """Quality Pack prefix (PyTorch + model libraries); survives app updates."""
        return self.root / "qp"

    @property
    def qp_site(self) -> Path:
        if sys.platform == "win32":
            return self.qp / "Lib" / "site-packages"
        return self.qp / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"

    @property
    def inbox(self) -> Path:
        """Files uploaded through the UI (browser drag and drop)."""
        return self.root / "inbox"

    @property
    def output(self) -> Path:
        return Path(os.environ.get("NYXORA_OUTPUT", Path.home() / "Music" / APP_NAME))

    def ensure(self) -> "Paths":
        for p in (self.root, self.temp, self.logs, self.models, self.inbox):
            p.mkdir(parents=True, exist_ok=True)
        return self


paths = Paths()
