"""RBJ biquad designs (Audio EQ Cookbook) applied with zero-latency sosfilt."""
from __future__ import annotations

import numpy as np


def _sos(b0, b1, b2, a0, a1, a2) -> np.ndarray:
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def low_shelf(sr: int, freq: float, gain_db: float, slope: float = 1.0) -> np.ndarray:
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / 2 * np.sqrt((A + 1 / A) * (1 / slope - 1) + 2)
    sa = 2 * np.sqrt(A) * alpha
    return _sos(
        A * ((A + 1) - (A - 1) * cw + sa), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sa),
        (A + 1) + (A - 1) * cw + sa, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sa,
    )


def high_shelf(sr: int, freq: float, gain_db: float, slope: float = 1.0) -> np.ndarray:
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / 2 * np.sqrt((A + 1 / A) * (1 / slope - 1) + 2)
    sa = 2 * np.sqrt(A) * alpha
    return _sos(
        A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sa),
        (A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sa,
    )


def peaking(sr: int, freq: float, gain_db: float, q: float = 0.9) -> np.ndarray:
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / (2 * q)
    cw = np.cos(w0)
    return _sos(1 + alpha * A, -2 * cw, 1 - alpha * A, 1 + alpha / A, -2 * cw, 1 - alpha / A)


def highpass(sr: int, freq: float, q: float = 0.7071) -> np.ndarray:
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / (2 * q)
    cw = np.cos(w0)
    return _sos((1 + cw) / 2, -(1 + cw), (1 + cw) / 2, 1 + alpha, -2 * cw, 1 - alpha)


def lowpass(sr: int, freq: float, q: float = 0.7071) -> np.ndarray:
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / (2 * q)
    cw = np.cos(w0)
    return _sos((1 - cw) / 2, 1 - cw, (1 - cw) / 2, 1 + alpha, -2 * cw, 1 - alpha)


def apply(sos: np.ndarray, data: np.ndarray) -> np.ndarray:
    from scipy.signal import sosfilt

    return sosfilt(sos, data.astype(np.float64), axis=0).astype(np.float32)
