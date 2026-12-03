"""Neural separators (optional "Quality Pack": torch + demucs + audio-separator).

Both backends import their heavy dependencies lazily so the engine starts without them.
"""
from __future__ import annotations

import importlib.util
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

        from ..tempfiles import TempWorkspace

        with TempWorkspace("uvr") as ws:
            src = ws.file("input.wav")
            sf.write(str(src), data, sr, subtype="FLOAT")  # lossless hand-off
            if cancel:
                cancel.check()
            if progress:
                progress(0.05, f"loading {self.model_file}")
            sep = AS(output_dir=str(ws.dir), model_file_dir=str(paths.models), output_format="WAV",
                     sample_rate=sr, normalization_threshold=0.99, log_level=30)
            sep.load_model(model_filename=self.model_file)
            if progress:
                progress(0.15, "separating")
            files = sep.separate(str(src))
            if cancel:
                cancel.check()
            out: dict[str, np.ndarray] = {}
            for f in files:
                p = Path(f)
                p = p if p.is_absolute() else ws.dir / p
                label = p.stem.split("_(")[-1].split(")")[0].lower() if "_(" in p.stem else p.stem.lower()
                stem = _UVR_LABELS.get(label, label)
                arr, osr = sf.read(str(p), dtype="float32", always_2d=True)
                arr = _resample(arr, osr, sr)
                n = data.shape[0]
                arr = arr[:n] if arr.shape[0] >= n else np.pad(arr, ((0, n - arr.shape[0]), (0, 0)))
                if arr.shape[1] != data.shape[1]:
                    arr = arr.mean(axis=1, keepdims=True) if data.shape[1] == 1 else np.repeat(arr, data.shape[1], 1)
                out[stem] = arr
            if progress:
                progress(1.0, "done")
            return out
