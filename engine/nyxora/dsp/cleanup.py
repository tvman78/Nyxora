"""Cleanup tools: silence trimming/removal, spectral noise reduction, silent-stem analysis."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .level import rms_db


def _frame_db(data: np.ndarray, sr: int, frame_ms: float = 20.0) -> tuple[np.ndarray, int]:
    hop = max(1, int(sr * frame_ms / 1000))
    mono = np.mean(np.abs(data), axis=1) if data.ndim == 2 else np.abs(data)
    n = mono.size // hop
    if n == 0:
        return np.array([-120.0]), hop
    frames = np.square(data[: n * hop].reshape(n, hop, -1), dtype=np.float64).mean(axis=(1, 2))
    return 10 * np.log10(np.maximum(frames, 1e-12)), hop


def trim_silence(data: np.ndarray, sr: int, threshold_db: float = -55.0, pad_ms: float = 80.0) -> np.ndarray:
    """Remove leading/trailing silence, keeping a short natural pad."""
    levels, hop = _frame_db(data, sr)
    loud = np.nonzero(levels > threshold_db)[0]
    if loud.size == 0:
        return data[:0]
    pad = int(sr * pad_ms / 1000)
    a = max(0, loud[0] * hop - pad)
    b = min(data.shape[0], (loud[-1] + 1) * hop + pad)
    return data[a:b]


def remove_silence(data: np.ndarray, sr: int, threshold_db: float = -50.0, min_gap_s: float = 0.6,
                   keep_s: float = 0.25, fade_ms: float = 10.0) -> np.ndarray:
    """Shorten internal gaps longer than min_gap_s to keep_s, with click-free crossfades."""
    levels, hop = _frame_db(data, sr)
    quiet = levels <= threshold_db
    segments, start = [], None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        elif not q and start is not None:
            segments.append((start, i))
            start = None
    if start is not None:
        segments.append((start, len(quiet)))
    min_frames = int(min_gap_s * sr / hop)
    cuts = [(s * hop, e * hop) for s, e in segments if e - s >= min_frames]
    if not cuts:
        return data
    keep = int(keep_s * sr)
    fade = max(1, int(sr * fade_ms / 1000))
    pieces, pos = [], 0
    for a, b in cuts:
        left_end = min(b, a + keep // 2)
        right_start = max(left_end, b - keep // 2)
        pieces.append(data[pos:left_end])
        pos = right_start
    pieces.append(data[pos:])
    out = pieces[0]
    for p in pieces[1:]:
        f = min(fade, out.shape[0], p.shape[0])
        if f > 1:
            ramp = np.linspace(0, 1, f, dtype=np.float32)[:, None]
            joined = out[-f:] * (1 - ramp) + p[:f] * ramp
            out = np.concatenate([out[:-f], joined, p[f:]])
        else:
            out = np.concatenate([out, p])
    return out.astype(np.float32)


def denoise(data: np.ndarray, sr: int, strength: float = 0.7, noise_percentile: float = 10.0,
            nperseg: int = 4096) -> np.ndarray:
    """Spectral gating: estimates a noise floor from the quietest frames and attenuates below it.

    Smoothed soft mask keeps it free of "musical noise"; strength 0..1.
    """
    from scipy.ndimage import uniform_filter
    from scipy.signal import istft, stft

    if data.shape[0] < nperseg:
        return data
    out = np.empty_like(data)
    for c in range(data.shape[1]):
        f, t, Z = stft(data[:, c], fs=sr, nperseg=nperseg, noverlap=nperseg * 3 // 4)
        mag = np.abs(Z)
        frame_energy = mag.mean(axis=0)
        quiet = frame_energy <= np.percentile(frame_energy, noise_percentile)
        noise = mag[:, quiet].mean(axis=1, keepdims=True) if quiet.any() else mag.min(axis=1, keepdims=True)
        thresh = noise * (1.0 + 2.5 * strength)
        mask = np.clip((mag - thresh) / (mag + 1e-9), 0.0, 1.0)
        floor = 10 ** (-(6 + 24 * strength) / 20)
        mask = floor + (1 - floor) * mask
        # Temporal + spectral smoothing of the mask.

        mask = uniform_filter(mask, size=(3, 5), mode="nearest")
        _, x = istft(Z * mask, fs=sr, nperseg=nperseg, noverlap=nperseg * 3 // 4)
        out[:, c] = x[: data.shape[0]] if x.size >= data.shape[0] else np.pad(x, (0, data.shape[0] - x.size))
    return out.astype(np.float32)


@dataclass
class StemCheck:
    rms_db: float
    relative_db: float
    active_ratio: float
    empty: bool

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def check_stem(stem: np.ndarray, reference: np.ndarray, sr: int, abs_floor_db: float = -60.0,
               rel_floor_db: float = -40.0, min_active: float = 0.01) -> StemCheck:
    """Detect a stem with no meaningful signal (silent, or only faint separation residue)."""
    s_db = rms_db(stem)
    rel = s_db - rms_db(reference)
    levels, _ = _frame_db(stem, sr, 50.0)
    active = float(np.mean(levels > max(abs_floor_db, -50.0))) if levels.size else 0.0
    empty = s_db < abs_floor_db or rel < rel_floor_db or active < min_active
    return StemCheck(round(s_db, 2), round(rel, 2), round(active, 4), bool(empty))
