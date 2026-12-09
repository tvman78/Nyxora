"""Neural separators (optional "Quality Pack": torch + demucs + audio-separator).

Both backends import their heavy dependencies lazily so the engine starts without them.
"""
from __future__ import annotations

import importlib.util
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from ..config import paths
from ..hardware import detect
from ..logs import get
from . import runtime
from .base import CancelToken, Progress, Separator, process_chunked, scaled

log = get("separation")

UVR_RATE = 44100      # the UVR/RoFormer models are trained at 44.1 kHz; audio is handed over at this rate


def _resample(data: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return data
    from ..audio import Audio, resample

    return resample(Audio(data, src), dst).data


class DemucsSeparator(Separator):
    """Hybrid Transformer Demucs: 4 stems (htdemucs/_ft) or 6 stems (htdemucs_6s)."""

    name = "demucs"
    quality = "high"

    def __init__(self, model: str = "htdemucs_ft", shifts: int = 1, overlap: float = 0.25) -> None:
        self.model_name = model
        self.shifts = shifts
        self.overlap = overlap
        self.stems = ("vocals", "drums", "bass", "guitar", "piano", "other") if model.endswith("6s") \
            else ("vocals", "drums", "bass", "other")

    @classmethod
    def available(cls) -> bool:
        return importlib.util.find_spec("demucs") is not None and importlib.util.find_spec("torch") is not None

    def separate(self, data, sr, progress: Progress | None = None, cancel: CancelToken | None = None):
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        device = runtime.device()

        def load():
            m = get_model(self.model_name)
            m.to(device).eval()
            return m

        model = runtime.models.get(("demucs:" + self.model_name, device), load)
        msr = model.samplerate
        t_start = time.time()
        x = _resample(data, sr, msr)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)

        ref = x.mean(axis=1)  # whole-track normalisation, as demucs does, so chunks stay level-matched
        mean, std = float(ref.mean()), float(ref.std()) + 1e-8

        def run(piece: np.ndarray) -> dict[str, np.ndarray]:
            t = torch.from_numpy(piece.T.copy()).float()
            with torch.inference_mode():
                out = apply_model(model, ((t - mean) / std)[None].to(device), shifts=self.shifts,
                                  split=True, overlap=self.overlap, progress=False, device=device)[0]
            out = (out * std + mean).cpu().numpy()
            if device == "cuda":
                torch.cuda.empty_cache()
            return {name: out[i].T for i, name in enumerate(model.sources)}

        chunk_s = detect().chunk_seconds() * 4 if device != "cpu" else 40.0
        from types import SimpleNamespace

        with runtime.interruptible(SimpleNamespace(model=model), "model", cancel):
            res = process_chunked(x, msr, run, chunk_s=chunk_s, overlap_s=2.0, progress=progress, cancel=cancel)
        _record_speed(self.model_name, device, (time.time() - t_start) / max(data.shape[0] / sr, 1e-3))
        res = {k: _resample(v, msr, sr)[: data.shape[0]] for k, v in res.items()}
        if data.shape[1] == 1:
            res = {k: v.mean(axis=1, keepdims=True) for k, v in res.items()}
        res["instrumental"] = sum(v for k, v in res.items() if k != "vocals")
        return {k: v.astype(np.float32) for k, v in res.items()}


_SPEED_FILE = "speed_factors.json"


_speed_lock = threading.Lock()


def measured_speeds() -> dict[str, float]:
    """Seconds of processing per second of audio measured on this machine, keyed 'model@device'."""
    try:
        return json.loads((paths.models / _SPEED_FILE).read_text())
    except Exception:
        return {}


def _speed_factor(model: str, device: str) -> float:
    from ..estimate import speed_factor

    return speed_factor(model, device)


def _record_speed(model: str, device: str, factor: float) -> None:
    f = paths.models / _SPEED_FILE
    key = f"{model}@{device}"
    with _speed_lock:
        try:
            data = json.loads(f.read_text()) if f.exists() else {}
            old = data.get(key)
            data[key] = round(factor if old is None else 0.6 * old + 0.4 * factor, 4)
            f.write_text(json.dumps(data, indent=1))
        except Exception:
            pass


class _Ticker:
    """Advances progress while a library call that reports nothing is running."""

    def __init__(self, progress: Progress | None, start: float, end: float, expected_s: float,
                 cancel: CancelToken | None = None) -> None:
        self._stop = threading.Event()
        if not progress:
            return

        def run() -> None:
            t0 = time.time()
            while not self._stop.wait(0.5):
                if cancel is not None and cancel.paused:
                    t0 += 0.5  # paused time does not count: the bar holds still
                    continue
                x = (time.time() - t0) / max(expected_s, 1.0)
                # Linear up to 90 % of the expected time, then creeps so it never claims to be done.
                frac = 0.9 * x if x < 1 else 0.9 + 0.1 * (1 - math.exp(-(x - 1) * 3))
                progress(start + (end - start) * min(frac, 0.99), "separating")

        threading.Thread(target=run, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()


# Output-file stem labels written by audio-separator, mapped to Nyxora stem names.
_UVR_LABELS = {
    "vocals": "vocals", "instrumental": "instrumental", "no vocals": "instrumental",
    "no reverb": "dry", "reverb": "reverb", "noreverb": "dry", "no echo": "dry", "echo": "echo",
    "drums": "drums", "bass": "bass", "other": "other", "guitar": "guitar", "piano": "piano",
    "dry": "dry", "no noise": "dry", "noise": "noise", "speech": "vocals", "music": "instrumental",
}


class UVRSeparator(Separator):
    """Any model supported by python-audio-separator: BS/MelBand RoFormer, MDX-Net, MDX23C, VR."""

    name = "uvr"
    quality = "high"

    def __init__(self, model_file: str, stems: tuple[str, ...] = ("vocals", "instrumental")) -> None:
        self.model_file = model_file
        self.stems = stems

    @classmethod
    def available(cls) -> bool:
        return importlib.util.find_spec("audio_separator") is not None

    def _engine(self, device: str):
        """The loaded model for this device, shared between passes and jobs (see runtime.models)."""
        def load():
            from audio_separator.separator import Separator as AS

            from ..audio import ensure_ffmpeg_on_path

            ensure_ffmpeg_on_path()
            work = paths.temp / f"uvr-{self.model_file.rsplit('.', 1)[0][:40]}-{device}"
            work.mkdir(parents=True, exist_ok=True)
            # use_soundfile keeps the hand-off in 32-bit float (the default pydub path writes 16-bit).
            sep = AS(output_dir=str(work), model_file_dir=str(paths.models), output_format="WAV",
                     sample_rate=UVR_RATE, normalization_threshold=1.0, amplification_threshold=0.0,
                     use_soundfile=True, log_level=30)
            if device == "cpu":
                # The library picks the GPU on its own; pin it to the CPU when asked to.
                sep.torch_device = sep.torch_device_cpu
                sep.onnx_execution_provider = ["CPUExecutionProvider"]
            sep.load_model(model_filename=self.model_file)
            return {"sep": sep, "dir": work, "lock": threading.Lock()}

        return runtime.models.get(("uvr:" + self.model_file, device), load)

    def _run_piece(self, eng: dict, piece: np.ndarray, progress: Progress | None, expected_s: float,
                   cancel: CancelToken | None = None) -> dict[str, np.ndarray]:
        work: Path = eng["dir"]
        src = work / f"in-{time.time_ns()}.wav"
        # 32-bit float hand-off scaled to a peak of exactly 1.0: the library's peak normaliser
        # (threshold 1.0) then never fires, and its MDX path, which multiplies the separated stem
        # by the input peak (source = demix(mix) * peak), multiplies by 1. With the old 0.5 headroom
        # MDX vocals came out at half level and half the vocals stayed in the instrumental.
        # The exact inverse gain is applied to every stem afterwards (lossless in float).
        peak = float(np.max(np.abs(piece))) if piece.size else 0.0
        gain = 1.0 / peak if peak > 0 else 1.0
        sf.write(str(src), piece * gain, UVR_RATE, subtype="FLOAT")
        files: list = []
        ticker = _Ticker(progress, 0.0, 1.0, expected_s, cancel)
        try:
            with eng["lock"], runtime.interruptible(eng["sep"].model_instance, "model_run", cancel):
                files = eng["sep"].separate(str(src))
            out: dict[str, np.ndarray] = {}
            n = piece.shape[0]
            for f in files:
                p = Path(f)
                p = p if p.is_absolute() else work / p
                label = p.stem.split("_(")[-1].split(")")[0].lower() if "_(" in p.stem else p.stem.lower()
                arr, osr = sf.read(str(p), dtype="float32", always_2d=True)
                arr = _resample(arr / gain, osr, UVR_RATE)
                arr = arr[:n] if arr.shape[0] >= n else np.pad(arr, ((0, n - arr.shape[0]), (0, 0)))
                if arr.shape[1] != piece.shape[1]:
                    arr = arr.mean(axis=1, keepdims=True) if piece.shape[1] == 1 else np.repeat(arr, piece.shape[1], 1)
                out[_UVR_LABELS.get(label, label)] = arr
            return out
        finally:
            ticker.stop()
            for f in [src, *files]:
                p = Path(f)
                (p if p.is_absolute() else work / p).unlink(missing_ok=True)

    def separate(self, data, sr, progress: Progress | None = None, cancel: CancelToken | None = None):
        device = runtime.device()
        if progress:
            progress(0.0, f"loading {self.model_file}")
        eng = self._engine(device)
        if cancel:
            cancel.check()
        x = _resample(data, sr, UVR_RATE)
        duration = x.shape[0] / UVR_RATE
        t0 = time.time()
        # The whole file in one call, as the library intends (splitting it was measured to change the
        # result and to be slower); cancel and pause act inside the call through runtime.interruptible.
        res = self._run_piece(eng, x, scaled(progress, 0.05, 0.98), duration * _speed_factor(self.model_file, device), cancel)
        _record_speed(self.model_file, device, (time.time() - t0) / max(duration, 1e-3))
        n = data.shape[0]
        out = {}
        for k, v in res.items():
            v = _resample(v, UVR_RATE, sr)
            out[k] = (v[:n] if v.shape[0] >= n else np.pad(v, ((0, n - v.shape[0]), (0, 0)))).astype(np.float32)
        if progress:
            progress(1.0, "done")
        return out
