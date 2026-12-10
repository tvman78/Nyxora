"""Non-destructive audio editor.

A project is a list of clips (a stretch of a source file with its own gain) played one after another,
plus fades at the start and end of the whole timeline and an optional peak normalize:

    {"clips": [{"source": "C:/song.flac", "start": 0.0, "end": 31.5, "gain_db": 0.0}, ...],
     "fade_in": 0.0, "fade_out": 2.0, "normalize": false}

Cut, keep, volume and join are edits of that list (done by the UI), so nothing is lost until the result
is saved, and every step can be undone. Preview and save both go through render(): what you hear is
exactly what is written. Clip edges get a 3 ms micro-fade so cuts never click; the result is kept from
clipping with the same look-ahead limiter as the rest of the app.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .audio import Audio, load, resample
from .dsp import level
from .logs import get

log = get("editor")

MAX_CLIPS = 500
EDGE_S = 0.003          # micro-fade at clip edges against clicks
PEAK_TARGET = -1.0      # normalize target (dBFS peak)


class EditError(ValueError):
    """A project that cannot be rendered (shown to the user as is)."""


# ------------------------------------------------------------------ sources
class _Sources:
    """The last few decoded sources, so each edit does not decode the files again."""

    def __init__(self, size: int = 4) -> None:
        self._items: "OrderedDict[tuple, Audio]" = OrderedDict()
        self._lock = threading.Lock()
        self.size = size

    def get(self, path: str, temp_dir: Path | None = None) -> Audio:
        p = Path(path)
        try:
            key = (str(p.resolve()), p.stat().st_mtime_ns)
        except OSError:
            raise EditError(f"The file no longer exists: {p.name}") from None
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        try:
            audio = load(p, temp_dir)
        except Exception as exc:
            raise EditError(f"The file could not be read (damaged or unsupported format): {p.name}") from exc
        with self._lock:
            self._items[key] = audio
            while len(self._items) > self.size:
                self._items.popitem(last=False)
        return audio


sources = _Sources()


# ------------------------------------------------------------------ project
def validate(project: dict) -> dict:
    """Clean up a project from the UI: numbers in range, empty clips dropped."""
    if not isinstance(project, dict):
        raise EditError("invalid project")
    clips = []
    for c in (project.get("clips") or [])[:MAX_CLIPS]:
        try:
            start, end = max(0.0, float(c["start"])), float(c["end"])
            gain = min(max(float(c.get("gain_db", 0.0)), -60.0), 24.0)
            src = str(c["source"])
        except (KeyError, TypeError, ValueError):
            raise EditError("invalid clip") from None
        if end - start > 1e-4:
            clips.append({"source": src, "start": start, "end": end, "gain_db": gain})
    if not clips:
        raise EditError("Nothing left to edit: the timeline is empty.")
    num = lambda k, hi: min(max(float(project.get(k) or 0.0), 0.0), hi)  # noqa: E731
    return {"clips": clips, "fade_in": num("fade_in", 600.0), "fade_out": num("fade_out", 600.0),
            "normalize": bool(project.get("normalize"))}


def _curve(n: int) -> np.ndarray:
    """Smooth 0 -> 1 ramp (raised cosine): no audible corner at either end."""
    return (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n, dtype=np.float64))).astype(np.float32)


def _match_channels(data: np.ndarray, ch: int) -> np.ndarray:
    if data.shape[1] == ch:
        return data
    if data.shape[1] == 1:
        return np.repeat(data, ch, axis=1)
    if ch == 1:
        return data.mean(axis=1, keepdims=True)
    return data[:, :ch]


def render(project: dict, temp_dir: Path | None = None, ceiling_db: float = -0.1) -> Audio:
    """The edited timeline as one Audio at the first clip's sample rate and bit depth."""
    project = validate(project)
    clips = project["clips"]
    loaded = [sources.get(c["source"], temp_dir) for c in clips]
    first = loaded[0]
    sr = first.sr
    ch = max(a.channels for a in loaded)  # a mono file joined to a stereo one becomes centred stereo
    parts = []
    for i, (c, a) in enumerate(zip(clips, loaded)):
        if a.sr != sr:
            a = resample(a, sr)
        s0 = min(int(round(c["start"] * sr)), a.frames)
        s1 = min(int(round(c["end"] * sr)), a.frames)
        if s1 <= s0:
            continue
        seg = _match_channels(a.data[s0:s1], ch).astype(np.float32, copy=True)
        if c["gain_db"]:
            seg *= np.float32(level.undb(c["gain_db"]))
        n = min(int(EDGE_S * sr), seg.shape[0] // 2)
        if n > 1:
            # Only where the audio was cut or joined; the real start and end of a file stay untouched.
            if i > 0 or s0 > 0:
                seg[:n] *= _curve(n)[:, None]
            if i < len(clips) - 1 or s1 < a.frames:
                seg[-n:] *= _curve(n)[::-1, None]
        parts.append(seg)
    if not parts:
        raise EditError("Nothing left to edit: the timeline is empty.")
    out = np.concatenate(parts, axis=0)
    total = out.shape[0]
    for key, rising in (("fade_in", True), ("fade_out", False)):
        n = min(int(project[key] * sr), total)
        if n > 1:
            ramp = _curve(n)[:, None]
            if rising:
                out[:n] *= ramp
            else:
                out[-n:] *= ramp[::-1]
    if project["normalize"]:
        out = level.normalize(out, sr, "peak", min(PEAK_TARGET, ceiling_db), ceiling_db)
    out = level.safe_peak(out, sr, ceiling_db)
    return Audio(np.ascontiguousarray(out, dtype=np.float32), sr, first.subtype, first.source)


def peaks(data: np.ndarray, buckets: int = 2000) -> list[list[float]]:
    """Waveform outline: per bucket the min and max of the loudest channel, rounded for a small reply."""
    if data.size == 0:
        return []
    mono = data[:, 0] if data.shape[1] == 1 else data[np.arange(data.shape[0]), np.abs(data).argmax(axis=1)]
    n = mono.shape[0]
    buckets = max(1, min(buckets, n))
    edges = np.linspace(0, n, buckets + 1).astype(np.int64)
    lo = np.minimum.reduceat(mono, edges[:-1])
    hi = np.maximum.reduceat(mono, edges[:-1])
    return [[round(float(a), 3) for a in lo], [round(float(b), 3) for b in hi]]
