"""Output file-name templates, e.g. "{name}_{stem}_{mode}"."""
from __future__ import annotations

import re
import string
from datetime import datetime
from pathlib import Path

DEFAULT_TEMPLATE = "{name}_{stem}"
VARIABLES = ("name", "stem", "mode", "preset", "workflow", "format", "sr", "bits", "date", "time", "index")
_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def validate(template: str) -> list[str]:
    """Return unknown variable names (empty list = valid)."""
    names = [f for _, f, _, _ in string.Formatter().parse(template) if f]
    return [n for n in names if n not in VARIABLES]


def sanitize(name: str) -> str:
    name = _BAD.sub("_", name).strip().strip(".")
    if name.upper() in _RESERVED:
        name = f"_{name}"
    return name[:180] or "output"


def render(template: str, **values) -> str:
    now = datetime.now()
    values.setdefault("date", now.strftime("%Y-%m-%d"))
    values.setdefault("time", now.strftime("%H-%M-%S"))
    try:
        text = (template or DEFAULT_TEMPLATE).format_map(_SafeDict({k: str(v) for k, v in values.items()}))
    except (ValueError, IndexError):
        text = DEFAULT_TEMPLATE.format_map(_SafeDict({k: str(v) for k, v in values.items()}))
    return sanitize(text)


def unique_path(path: Path) -> Path:
    """Never overwrite: name.wav -> name (2).wav -> name (3).wav ..."""
    if not path.exists():
        return path
    i = 2
    while True:
        cand = path.with_name(f"{path.stem} ({i}){path.suffix}")
        if not cand.exists():
            return cand
        i += 1
