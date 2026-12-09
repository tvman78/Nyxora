"""Compute device choice, GPU out-of-memory fallback and a small cache of loaded models.

* The GPU is used when torch sees one with enough memory; otherwise everything runs on the CPU at the
  same quality (only slower).
* A GPU out-of-memory error is caught by the pipeline, which frees the GPU and repeats the step on the
  CPU (see :func:`cpu_only`), so a job never fails because the card is too small.
* Loaded models stay in memory between passes and jobs (refine pass, ensembles, A/B previews), which
  removes a model load of several seconds per pass.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Callable

from ..hardware import detect
from ..logs import get

log = get("runtime")

MIN_GPU_MB = 1800  # below this the GPU is not worth the risk of running out of memory
_local = threading.local()


def gpu_usable() -> bool:
    info = detect()
    d = info.best
    if not info.torch_available or d.kind == "cpu":
        return False
    return d.kind == "mps" or d.memory_mb is None or d.memory_mb >= MIN_GPU_MB


def device() -> str:
    """The device separation runs on right now: 'cuda', 'mps' or 'cpu'."""
    if getattr(_local, "force_cpu", False) or not gpu_usable():
        return "cpu"
    return detect().best.kind


@contextmanager
def cpu_only():
    """Run the enclosed separation on the CPU (used after a GPU out-of-memory error)."""
    old = getattr(_local, "force_cpu", False)
    _local.force_cpu = True
    try:
        yield
    finally:
        _local.force_cpu = old


def is_oom(exc: BaseException) -> bool:
    """True for GPU memory exhaustion from torch or onnxruntime."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(s in text for s in ("out of memory", "outofmemory", "cuda error: 2", "cudaerrormemoryallocation",
                                   "failed to allocate memory", "bfcarena", "cublas_status_alloc_failed",
                                   "mps backend out of memory"))


def free_gpu() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


@contextmanager
def interruptible(owner: Any, attr: str, cancel):
    """Make a library model honour cancel/pause between its own inference steps.

    The models process audio in short windows internally; a check before every forward call (a torch
    forward pre-hook on the network and its top-level layers, or a thin wrapper around a plain
    callable such as an ONNX session) makes cancel act within about one window and lets pause hold
    there, without changing a single output sample.
    """
    if cancel is None or owner is None or not hasattr(owner, attr):
        yield
        return
    target = getattr(owner, attr)
    handles: list = []
    wrapped = False
    try:
        import torch

        if isinstance(target, torch.nn.Module):
            # Every layer that does work, not only the top: one forward call can cover a long stretch of
            # audio, so a check only there would let a pause slip by several seconds.
            def hook(*_):
                cancel.check()
                return None  # a pre-hook that returns something would replace the layer's input

            handles = [m.register_forward_pre_hook(hook) for m in target.modules()
                       if not isinstance(m, (torch.nn.ModuleList, torch.nn.ModuleDict))]
    except ImportError:
        pass
    if not handles and callable(target):
        def checked(*a, **k):
            cancel.check()
            return target(*a, **k)

        setattr(owner, attr, checked)
        wrapped = True
    try:
        yield
    finally:
        for h in handles:
            h.remove()
        if wrapped:
            setattr(owner, attr, target)


class ModelCache:
    """Keeps the most recently used models loaded (key: model + device)."""

    def __init__(self, size: int = 2) -> None:
        self.size = size
        self._items: "OrderedDict[tuple, Any]" = OrderedDict()
        self._lock = threading.RLock()

    def get(self, key: tuple, load: Callable[[], Any]) -> Any:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        obj = load()
        with self._lock:
            self._items[key] = obj
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                old_key, _ = self._items.popitem(last=False)
                log.info("unloading model %s", old_key[0])
            free_gpu()
        return obj

    def drop_device(self, dev: str) -> None:
        """Forget every model loaded on a device (after it ran out of memory)."""
        with self._lock:
            for k in [k for k in self._items if k[1] == dev]:
                del self._items[k]
        free_gpu()

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
        free_gpu()


models = ModelCache()
