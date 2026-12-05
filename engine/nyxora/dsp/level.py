"""Level tools: ITU-R BS.1770 loudness, true-peak, look-ahead limiter, normalisation."""
from __future__ import annotations

import numpy as np

from .filters import high_shelf, highpass


def db(x: float) -> float:
    return 20 * np.log10(max(float(x), 1e-12))


def undb(d: float) -> float:
    return 10 ** (d / 20)


def sample_peak(data: np.ndarray) -> float:
    return float(np.max(np.abs(data))) if data.size else 0.0


def true_peak(data: np.ndarray, oversample: int = 4) -> float:
    """Inter-sample peak estimate (BS.1770-4 style 4x oversampling)."""
    if data.size == 0:
        return 0.0
    from scipy.signal import resample_poly

    up = resample_poly(data, oversample, 1, axis=0)
    return max(float(np.max(np.abs(up))), sample_peak(data))


def rms_db(data: np.ndarray) -> float:
    if data.size == 0:
        return -120.0
    return db(np.sqrt(np.mean(np.square(data, dtype=np.float64))))


def integrated_lufs(data: np.ndarray, sr: int) -> float:
    """Integrated loudness with absolute (-70 LUFS) and relative (-10 LU) gating."""
    if data.shape[0] < int(0.4 * sr):
        return rms_db(data) - 0.691
    sos = np.vstack([high_shelf(sr, 1681.97, 4.0, 1.0), highpass(sr, 38.13, 0.5)])
    from scipy.signal import sosfilt

    k = sosfilt(sos, data.astype(np.float64), axis=0)
    block, hop = int(0.4 * sr), int(0.1 * sr)
    sq = np.square(k)
    csum = np.concatenate([np.zeros((1, sq.shape[1])), np.cumsum(sq, axis=0)])
    starts = np.arange(0, sq.shape[0] - block + 1, hop)
    ms = (csum[starts + block] - csum[starts]) / block  # (blocks, channels)
    weights = np.ones(ms.shape[1])
    if ms.shape[1] == 6:  # surround weighting
        weights = np.array([1.0, 1.0, 1.0, 0.0, 1.41, 1.41])
    z = ms @ weights
    loud = -0.691 + 10 * np.log10(np.maximum(z, 1e-12))
    z = z[loud > -70]
    if z.size == 0:
        return -70.0
    rel = -0.691 + 10 * np.log10(np.mean(z)) - 10
    z2 = z[(-0.691 + 10 * np.log10(np.maximum(z, 1e-12))) > rel]
    if z2.size == 0:
        return float(rel + 10)
    return float(-0.691 + 10 * np.log10(np.mean(z2)))


def limiter(data: np.ndarray, sr: int, ceiling_db: float = -1.0, lookahead_ms: float = 5.0,
            release_ms: float = 80.0) -> np.ndarray:
    """Transparent look-ahead brickwall limiter; output never exceeds the ceiling."""
    ceiling = undb(ceiling_db)
    peak = np.max(np.abs(data), axis=1) if data.ndim == 2 else np.abs(data)
    if peak.size == 0 or peak.max() <= ceiling:
        return data
    need = np.minimum(1.0, ceiling / np.maximum(peak, 1e-12))
    la = max(1, int(sr * lookahead_ms / 1000))
    # Hold the minimum over the look-ahead window, then smooth so gain ramps down before the peak.
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    held = minimum_filter1d(need, size=2 * la + 1, mode="nearest")
    # Release: keep the reduction for the release time (trailing window), then ramp back smoothly.
    rel = max(1, int(sr * release_ms / 1000))
    if rel > 1:
        held = minimum_filter1d(held, size=rel, origin=(rel - 1) // 2, mode="nearest")
        held = uniform_filter1d(held, size=max(1, rel // 2), origin=(max(1, rel // 2) - 1) // 2,
                                mode="nearest")
    smooth = uniform_filter1d(held, size=la, mode="nearest")
    gain = np.minimum(smooth, need)
    result = data * gain[:, None].astype(np.float32)
    return np.clip(result, -ceiling, ceiling).astype(np.float32)


def normalize(data: np.ndarray, sr: int, mode: str = "lufs", target: float = -14.0,
              ceiling_db: float = -1.0) -> np.ndarray:
    """Normalise to a peak or loudness target, then guarantee no clipping."""
    if data.size == 0:
        return data
    if mode == "peak":
        gain = undb(target) / max(sample_peak(data), 1e-12)
    else:
        gain = undb(target - integrated_lufs(data, sr))
    out = (data * gain).astype(np.float32)
    return safe_peak(out, sr, ceiling_db)


def safe_peak(data: np.ndarray, sr: int, ceiling_db: float = -1.0) -> np.ndarray:
    """Silent clipping guard used after every gain-changing step."""
    if sample_peak(data) <= undb(ceiling_db):
        return data.astype(np.float32, copy=False)
    return limiter(data, sr, ceiling_db)
