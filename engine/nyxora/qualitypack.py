"""In-app installer for the Quality Pack (PyTorch + Demucs + audio-separator).

Installed with `pip --prefix` into %LOCALAPPDATA%\\Nyxora\\qp so it survives app updates and needs no admin
rights. GPU builds are picked automatically: CUDA 12.6 for NVIDIA (also supports GTX 10xx), CPU otherwise.
"""
from __future__ import annotations

import importlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time

from .config import paths
from .logs import get

log = get("qualitypack")
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PACKAGES = ["demucs>=4.0.1", "audio-separator[gpu]>=0.30", "audioread>=3.0"]
# Intel Macs top out at PyTorch 2.2, while audio-separator (RoFormer/MDX/VR) needs 2.3+: Demucs only there.
# Demucs 4.1 needs sphn>=0.1.12, which has no Intel Mac wheel (it would need a Rust compiler), so use 4.0.1:
# same models, same apply/pretrained API.
PACKAGES_DEMUCS_ONLY = ["demucs==4.0.1", "torchaudio", "numpy<2", "audioread>=3.0"]


def demucs_only() -> bool:
    import platform

    return sys.platform == "darwin" and platform.machine() == "x86_64"


def packages() -> list[str]:
    if demucs_only():
        return PACKAGES_DEMUCS_ONLY
    if sys.platform == "darwin":
        # [cpu] pulls in onnxruntime (MDX/VR models); the [gpu] extra is CUDA-only. PyTorch still uses MPS.
        return ["demucs>=4.0.1", "audio-separator[cpu]>=0.30", "audioread>=3.0"]
    return PACKAGES
_PROGRESS = re.compile(r"Progress (\d+) of (\d+)")
_COLLECT = re.compile(r"(?:Downloading|Collecting|Using cached) ([A-Za-z0-9_.\-]+)")


class _State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.data = {"state": "idle", "step": "", "percent": 0.0, "detail": "", "error": None}
        self.proc: subprocess.Popen | None = None

    def set(self, **kw) -> None:
        with self.lock:
            self.data.update(kw)

    def get(self) -> dict:
        with self.lock:
            return dict(self.data)


state = _State()


def installed() -> bool:
    importlib.invalidate_caches()
    from .separation.neural import DemucsSeparator, UVRSeparator

    return DemucsSeparator.available() and (demucs_only() or UVRSeparator.available())


def torch_index() -> tuple[str, str]:
    if sys.platform == "darwin":
        return "https://pypi.org/simple", "mps" if os.uname().machine == "arm64" else "cpu"
    if shutil.which("nvidia-smi"):
        return "https://download.pytorch.org/whl/cu126", "cuda"
    return "https://download.pytorch.org/whl/cpu", "cpu"


def status() -> dict:
    s = state.get()
    s["installed"] = installed()
    s["target"] = torch_index()[1]
    s["location"] = str(paths.qp)
    s["scope"] = "demucs" if demucs_only() else "full"
    return s


# The embedded interpreter has a ._pth file, which makes Python ignore PYTHONPATH. pip therefore runs through
# this bootstrap that adds the Quality Pack site dir itself, so packages installed in step 1 are seen in step 2.
_BOOTSTRAP = ("import runpy, site, sys; site.addsitedir(sys.argv.pop(1)); sys.argv[0] = 'pip'; "
              "runpy.run_module('pip', run_name='__main__', alter_sys=True)")


def pip_command(*args: str) -> list[str]:
    return [sys.executable, "-c", _BOOTSTRAP, str(paths.qp_site), *args]


def _pip(args: list[str], step: str, weight: tuple[float, float]) -> None:
    env = dict(os.environ, PYTHONNOUSERSITE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    # --no-compile: byte-compiling torch's thousands of files took ~10 minutes; Python compiles lazily instead.
    cmd = pip_command("install", "--prefix", str(paths.qp), "--no-warn-script-location", "--no-compile",
                      "--progress-bar", "raw", "--resume-retries", "20", "--timeout", "60", *args)
    log.info("quality pack: %s", " ".join(cmd))
    state.set(step=step)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                            creationflags=CREATE_NO_WINDOW, bufsize=1)
    state.proc = proc
    lo, hi = weight
    tail: list[str] = []
    for line in proc.stdout:  # type: ignore[union-attr]
        line = line.strip()
        if not line:
            continue
        m = _PROGRESS.search(line)
        if m:
            done, total = int(m.group(1)), max(int(m.group(2)), 1)
            # Big wheels (torch) dominate; per-file progress maps onto this step's range.
            state.set(percent=round(lo + (hi - lo) * done / total, 1),
                      detail=f"{done / 2**20:,.0f} / {total / 2**20:,.0f} MB")
            continue
        if line.startswith("Installing collected packages"):
            state.set(percent=round(lo + (hi - lo) * 0.9, 1), detail="installing")
            continue
        c = _COLLECT.search(line)
        if c:
            state.set(detail=c.group(1))
        tail = (tail + [line])[-15:]
        log.debug("pip: %s", line)
    code = proc.wait()
    state.proc = None
    if code != 0:
        log.error("pip failed (%s):\n%s", code, "\n".join(tail))
        raise RuntimeError(tail[-1] if tail else f"pip exited with {code}")


def _install() -> None:
    t0 = time.time()
    try:
        index, target = torch_index()
        state.set(state="running", percent=0.0, error=None, detail="")
        paths.qp_site.mkdir(parents=True, exist_ok=True)
        torch_pkgs = ["torch", "torchaudio"]
        _pip([*torch_pkgs, "--index-url", index], f"PyTorch ({target})", (0.0, 75.0))
        # Pin the torch just installed so the model packages cannot swap it for another build.
        pins = paths.qp / "torch-pin.txt"
        frozen = subprocess.run(pip_command("freeze", "--path", str(paths.qp_site)),
                                capture_output=True, text=True, creationflags=CREATE_NO_WINDOW).stdout
        pins.write_text("\n".join(l for l in frozen.splitlines() if l.lower().startswith(("torch==", "torchaudio=="))))
        extra = [] if index == "https://pypi.org/simple" else ["--extra-index-url", index]
        _pip([*packages(), "-c", str(pins), *extra], "Separation models", (75.0, 100.0))
        importlib.invalidate_caches()
        from .hardware import detect

        detect.cache_clear()
        state.set(state="done", step="", percent=100.0, detail="")
        log.info("quality pack installed in %.0fs", time.time() - t0)
    except Exception as exc:
        state.set(state="failed", error=str(exc))
        log.exception("quality pack install failed")


def install() -> dict:
    if state.get()["state"] == "running":
        return status()
    threading.Thread(target=_install, name="nyxora-qp", daemon=True).start()
    time.sleep(0.1)
    return status()


def cancel() -> bool:
    proc = state.proc
    if proc and proc.poll() is None:
        proc.terminate()
        state.set(state="failed", error="cancelled")
        return True
    return False
