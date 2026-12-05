"""Creative effects: bass boost, slowed / speed-up, reverb."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import filters
from .level import safe_peak


def bass_boost(data: np.ndarray, sr: int, gain_db: float = 6.0, freq: float = 90.0,
               sub_db: float = 0.0, tighten: bool = True) -> np.ndarray:
    """Musical low-end lift: low shelf + optional sub peak, with a rumble filter so it stays clean."""
    out = filters.apply(filters.low_shelf(sr, freq, gain_db, slope=0.8), data)
    if sub_db:
        out = filters.apply(filters.peaking(sr, 50.0, sub_db, q=1.1), out)
    if tighten:
        out = filters.apply(filters.highpass(sr, 22.0, 0.6), out)  # remove inaudible rumble that eats headroom
    return safe_peak(out, sr, -0.1)


def _ratio(rate: float, precision: int = 1000) -> tuple[int, int]:
    from fractions import Fraction

    f = Fraction(rate).limit_denominator(precision)
    return f.numerator, f.denominator


def change_speed(data: np.ndarray, sr: int, rate: float, keep_pitch: bool = False) -> np.ndarray:
    """rate < 1 slows down (e.g. 0.85 for "slowed"), rate > 1 speeds up (nightcore).

    keep_pitch=False is the classic tape/vinyl style: pure high-quality resampling, no artefacts.
    keep_pitch=True time-stretches with ffmpeg's atempo (WSOLA).
    """
    if abs(rate - 1.0) < 1e-6:
        return data
    if not keep_pitch:
        up, down = _ratio(rate)
        # New length = old length / rate, so upsample by the denominator and downsample by the numerator.
        from scipy.signal import resample_poly

        out = resample_poly(data, down, up, axis=0, window=("kaiser", 12.0))
        return out.astype(np.float32)
    return _atempo(data, sr, rate)


def _atempo(data: np.ndarray, sr: int, rate: float) -> np.ndarray:
    from ..audio import _run_ffmpeg

    chain = []
    r = rate
    while r < 0.5:
        chain.append("atempo=0.5")
        r /= 0.5
    while r > 2.0:
        chain.append("atempo=2.0")
        r /= 2.0
    chain.append(f"atempo={r:.6f}")
    with tempfile.TemporaryDirectory(prefix="nyx-tempo-") as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        sf.write(str(src), data, sr, subtype="FLOAT")
        _run_ffmpeg(["-i", str(src), "-af", ",".join(chain), "-c:a", "pcm_f32le", str(dst)])
        out, _ = sf.read(str(dst), dtype="float32", always_2d=True)
    return out


def make_ir(sr: int, decay_s: float = 2.4, predelay_ms: float = 20.0, damping: float = 0.5,
            channels: int = 2, seed: int = 7) -> np.ndarray:
    """Synthetic stereo hall impulse: decorrelated noise, exponential decay, frequency damping."""
    rng = np.random.default_rng(seed)
    n = int(sr * decay_s)
    t = np.arange(n) / sr
    env = np.exp(-6.9078 * t / decay_s)  # -60 dB at decay_s
    ir = rng.standard_normal((n, channels)) * env[:, None]
    # Darken the tail progressively: blend with a low-passed copy weighted by time.
    cutoff = 12000 - 9000 * damping
    dark = filters.apply(filters.lowpass(sr, min(cutoff, sr * 0.45)), ir.astype(np.float32))
    w = np.clip(t / decay_s * (0.5 + damping), 0, 1)[:, None]
    ir = (1 - w) * ir + w * dark
    # Short build-up to avoid a hard transient at the start of the tail.
    ramp = min(n, int(0.008 * sr))
    ir[:ramp] *= np.linspace(0, 1, ramp)[:, None]
    pre = np.zeros((int(sr * predelay_ms / 1000), channels))
    ir = np.vstack([pre, ir])
    ir /= np.sqrt(np.sum(ir ** 2, axis=0, keepdims=True)) + 1e-12
    return ir.astype(np.float32)


def reverb(data: np.ndarray, sr: int, mix: float = 0.25, decay_s: float = 2.4,
           predelay_ms: float = 20.0, damping: float = 0.5, width: float = 1.0) -> np.ndarray:
    """Convolution reverb; output keeps the input length plus the natural tail."""
    ch = data.shape[1]
    ir = make_ir(sr, decay_s, predelay_ms, damping, channels=max(2, ch))
    src = data if ch >= 2 else np.repeat(data, 2, axis=1)
    from scipy.signal import fftconvolve

    wet = np.stack([fftconvolve(src[:, c], ir[:, c]) for c in range(src.shape[1])], axis=1)
    if width != 1.0 and wet.shape[1] == 2:
        mid = (wet[:, 0] + wet[:, 1]) / 2
        side = (wet[:, 0] - wet[:, 1]) / 2 * width
        wet = np.stack([mid + side, mid - side], axis=1)
    # Match wet energy to dry so "mix" behaves predictably.
    dry_rms = np.sqrt(np.mean(src ** 2)) + 1e-12
    wet *= dry_rms / (np.sqrt(np.mean(wet[: src.shape[0]] ** 2)) + 1e-12)
    out = wet * mix
    out[: src.shape[0]] += src * (1 - mix * 0.5)
    if ch == 1:
        out = out.mean(axis=1, keepdims=True)
    # Trim the inaudible end of the tail.
    level = np.max(np.abs(out), axis=1)
    above = np.nonzero(level > 1e-4)[0]
    if above.size:
        out = out[: max(above[-1] + 1, data.shape[0])]
    return safe_peak(out.astype(np.float32), sr, -0.1)
