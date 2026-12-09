"""Separator interface, progress/cancel plumbing and VRAM-safe chunked processing."""
from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Callable

import numpy as np


class Cancelled(Exception):
    pass


class CancelToken:
    """Cancel and pause signal for a running job.

    check() is called between processing steps (chunks, passes, stems): it raises Cancelled after
    cancel(), and while the token is paused it waits there, so a running job can be held and
    resumed without losing the work already done.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._running = threading.Event()
        self._running.set()

    def cancel(self) -> None:
        self._event.set()
        self._running.set()  # a paused job must wake up to see the cancel

    def pause(self) -> None:
        self._running.clear()

    def resume(self) -> None:
        self._running.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def paused(self) -> bool:
        return not self._running.is_set()

    def check(self) -> None:
        while not self._running.wait(0.25):
            pass
        if self._event.is_set():
            raise Cancelled()


Progress = Callable[[float, str], None]  # fraction 0..1, message


def scaled(progress: Progress | None, start: float, end: float) -> Progress:
    """Map a sub-step's 0..1 progress into [start, end] of the parent."""
    def cb(frac: float, msg: str = "") -> None:
        if progress:
            progress(start + (end - start) * min(max(frac, 0.0), 1.0), msg)
    return cb


class Separator(ABC):
    name: str = "base"
    stems: tuple[str, ...] = ("vocals", "instrumental")
    quality: str = "standard"

    @classmethod
    def available(cls) -> bool:
        return True

    @abstractmethod
    def separate(self, data: np.ndarray, sr: int, progress: Progress | None = None,
                 cancel: CancelToken | None = None) -> dict[str, np.ndarray]:
        ...


def process_chunked(data: np.ndarray, sr: int, fn: Callable[[np.ndarray], dict[str, np.ndarray]],
                    chunk_s: float = 10.0, overlap_s: float = 1.0, progress: Progress | None = None,
                    cancel: CancelToken | None = None) -> dict[str, np.ndarray]:
    """Run fn over overlapping chunks and recombine with equal-power crossfades.

    Keeps memory/VRAM bounded for arbitrarily long files.
    """
    n = data.shape[0]
    chunk = max(int(chunk_s * sr), 1)
    overlap = min(int(overlap_s * sr), chunk // 2)
    if n <= chunk:
        if cancel:
            cancel.check()
        out = fn(data)
        if progress:
            progress(1.0, "chunk 1/1")
        return out
    hop = chunk - overlap
    starts = list(range(0, max(n - overlap, 1), hop))
    result: dict[str, np.ndarray] = {}
    weight = np.zeros(n, dtype=np.float32)
    fade_in = np.sin(np.linspace(0, np.pi / 2, overlap, dtype=np.float32)) ** 2 if overlap else None
    for i, s in enumerate(starts):
        if cancel:
            cancel.check()
        e = min(s + chunk, n)
        piece = fn(data[s:e])
        w = np.ones(e - s, dtype=np.float32)
        if overlap and i > 0:
            k = min(overlap, e - s)
            w[:k] = fade_in[:k]
        if overlap and e < n:  # every non-final chunk is full length, so it fits a whole fade
            w[-overlap:] = np.minimum(w[-overlap:], fade_in[::-1])
        for name, arr in piece.items():
            if name not in result:
                result[name] = np.zeros((n, arr.shape[1]), dtype=np.float32)
            m = min(arr.shape[0], e - s)
            result[name][s:s + m] += arr[:m] * w[:m, None]
        weight[s:e] += w
        if progress:
            progress((i + 1) / len(starts), f"chunk {i + 1}/{len(starts)}")
    weight = np.maximum(weight, 1e-6)[:, None]
    return {k: v / weight for k, v in result.items()}
