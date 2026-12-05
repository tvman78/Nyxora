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
from ..hardware import detect, torch_device
from ..logs import get
from .base import CancelToken, Progress, Separator, process_chunked

log = get("separation")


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

        device = torch_device()
        model = get_model(self.model_name)
        model.to(device).eval()
        msr = model.samplerate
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

        res = process_chunked(x, msr, run, chunk_s=detect().chunk_seconds() * 4, overlap_s=2.0,
                              progress=progress, cancel=cancel)
        res = {k: _resample(v, msr, sr)[: data.shape[0]] for k, v in res.items()}
        if data.shape[1] == 1:
            res = {k: v.mean(axis=1, keepdims=True) for k, v in res.items()}
        res["instrumental"] = sum(v for k, v in res.items() if k != "vocals")
        return {k: v.astype(np.float32) for k, v in res.items()}


_SPEED_FILE = "speed_factors.json"


def _speed_factor(model: str) -> float:
    """Seconds of processing per second of audio measured on this machine (default: a cautious guess)."""
    try:
        return float(json.loads((paths.models / _SPEED_FILE).read_text())[model])
    except Exception:
        return 4.0 if detect().best.kind != "cpu" else 20.0


def _record_speed(model: str, factor: float) -> None:
    f = paths.models / _SPEED_FILE
    try:
        data = json.loads(f.read_text()) if f.exists() else {}
        old = data.get(model)
        data[model] = round(factor if old is None else 0.6 * old + 0.4 * factor, 3)
        f.write_text(json.dumps(data, indent=1))
    except Exception:
        pass


class _Ticker:
    """Advances progress while a library call that reports nothing is running."""

    def __init__(self, progress: Progress | None, start: float, end: float, expected_s: float) -> None:
        self._stop = threading.Event()
        if not progress:
            return

        def run() -> None:
            t0 = time.time()
            while not self._stop.wait(0.5):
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

    def separate(self, data, sr, progress: Progress | None = None, cancel: CancelToken | None = None):
        from audio_separator.separator import Separator as AS

        from ..audio import ensure_ffmpeg_on_path
        from ..tempfiles import TempWorkspace

        ensure_ffmpeg_on_path()

        with TempWorkspace("uvr") as ws:
            src = ws.file("input.wav")
            # 32-bit float hand-off scaled to a peak of exactly 1.0: the library's peak normaliser
            # (threshold 1.0) then never fires, and its MDX path, which multiplies the separated stem
            # by the input peak (source = demix(mix) * peak), multiplies by 1. With the old 0.5 headroom
            # MDX vocals came out at half level and half the vocals stayed in the instrumental.
            # The exact inverse gain is applied to every stem afterwards (lossless in float).
            peak = float(np.max(np.abs(data))) if data.size else 0.0
            gain = 1.0 / peak if peak > 0 else 1.0
            sf.write(str(src), data * gain, sr, subtype="FLOAT")
            if cancel:
                cancel.check()
            if progress:
                progress(0.05, f"loading {self.model_file}")
            # use_soundfile keeps the input's 32-bit float (the default pydub path writes 16-bit).
            sep = AS(output_dir=str(ws.dir), model_file_dir=str(paths.models), output_format="WAV",
                     sample_rate=sr, normalization_threshold=1.0, amplification_threshold=0.0,
                     use_soundfile=True, log_level=30)
            sep.load_model(model_filename=self.model_file)
            if progress:
                progress(0.15, "separating")
            duration = data.shape[0] / sr
            t0 = time.time()
            ticker = _Ticker(progress, 0.15, 0.95, duration * _speed_factor(self.model_file))
            try:
                files = sep.separate(str(src))
            finally:
                ticker.stop()
            _record_speed(self.model_file, (time.time() - t0) / max(duration, 1e-3))
            if cancel:
                cancel.check()
            out: dict[str, np.ndarray] = {}
            for f in files:
                p = Path(f)
                p = p if p.is_absolute() else ws.dir / p
                label = p.stem.split("_(")[-1].split(")")[0].lower() if "_(" in p.stem else p.stem.lower()
                stem = _UVR_LABELS.get(label, label)
                arr, osr = sf.read(str(p), dtype="float32", always_2d=True)
                arr = arr / gain
                arr = _resample(arr, osr, sr)
                n = data.shape[0]
                arr = arr[:n] if arr.shape[0] >= n else np.pad(arr, ((0, n - arr.shape[0]), (0, 0)))
                if arr.shape[1] != data.shape[1]:
                    arr = arr.mean(axis=1, keepdims=True) if data.shape[1] == 1 else np.repeat(arr, data.shape[1], 1)
                out[stem] = arr
            if progress:
                progress(1.0, "done")
            return out
