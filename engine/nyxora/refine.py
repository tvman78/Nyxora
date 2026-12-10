"""Vocal / instrumental refinement layers, applied after the separation model.

All three work in the STFT domain on the mixture's own analysis frames, so nothing is shifted in time
or phase relative to the original recording. Long files are processed in 30 s blocks with crossfades,
so memory stays bounded.

* deep_refine       targeted second-pass cleanup. A second model of a different architecture looks for
                    vocal leftovers in the instrumental; they are only moved where the first pass heard a
                    voice (or right around it, for breaths), and the result always sums back to the
                    original mix exactly (vocals + instrumental == mix).
* vocal_character   one control from "natural" (the vocal as separated, with its room and air) to
                    "dry studio" (late reverberation and the room tone between phrases removed). Uses the
                    neural de-reverb model when it is installed, a spectral late-reverb suppressor otherwise.
* protect_texture   keeps the instrumental's body where the vocal was taken out: deep sub-bass the model
                    put in the vocal goes back to the instrumental, small spectral holes in places where
                    no voice was are filled from the mix, and tone and stereo width lost by the model
                    (measured where nobody sings) are restored, within +3 dB and +-20 % width.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .separation.base import CancelToken, process_chunked

EPS = 1e-10
BLOCK_S, BLOCK_OVERLAP_S = 30.0, 1.0


# ---------------------------------------------------------------- helpers
def _nfft(sr: int) -> int:
    return 2048 if sr <= 48000 else 4096


def _stft(x: np.ndarray, sr: int) -> np.ndarray:
    """(frames, ch) -> complex64 (ch, freq, time)."""
    from scipy.signal import stft

    n = _nfft(sr)
    return np.stack([stft(x[:, c], fs=sr, nperseg=n, noverlap=n * 3 // 4, boundary="even", padded=True)[2]
                     for c in range(x.shape[1])]).astype(np.complex64)


def _istft(z: np.ndarray, sr: int, length: int) -> np.ndarray:
    from scipy.signal import istft

    n = _nfft(sr)
    chans = []
    for c in range(z.shape[0]):
        y = istft(z[c], fs=sr, nperseg=n, noverlap=n * 3 // 4, boundary=True)[1]
        chans.append(y[:length] if y.shape[0] >= length else np.pad(y, (0, length - y.shape[0])))
    return np.stack(chans, axis=1).astype(np.float32)


def _freqs(sr: int) -> np.ndarray:
    return np.fft.rfftfreq(_nfft(sr), 1.0 / sr)


def _fps(sr: int) -> float:
    return sr / (_nfft(sr) // 4)


def _power(z: np.ndarray) -> np.ndarray:
    """Power summed over channels: (freq, time)."""
    return np.sum(np.abs(z) ** 2, axis=0)


def _odd(x: float) -> int:
    return max(3, int(x) | 1)


def _consistent(mix: np.ndarray, voc: np.ndarray, inst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share any difference to the mix equally, so vocals + instrumental reproduce it sample for sample."""
    err = (mix - voc - inst) * 0.5
    return (voc + err).astype(np.float32), (inst + err).astype(np.float32)


def _blocks(arrays: list[np.ndarray], sr: int, fn: Callable[..., list[np.ndarray]],
            cancel: CancelToken | None = None) -> list[np.ndarray]:
    """Run fn(*pieces) -> list of arrays over 30 s blocks of equally long arrays, crossfaded."""
    widths = [a.shape[1] for a in arrays]
    stacked = np.concatenate(arrays, axis=1)

    def run(piece: np.ndarray) -> dict[str, np.ndarray]:
        parts, at = [], 0
        for w in widths:
            parts.append(piece[:, at:at + w])
            at += w
        return {str(k): v for k, v in enumerate(fn(*parts))}

    out = process_chunked(stacked, sr, run, chunk_s=BLOCK_S, overlap_s=BLOCK_OVERLAP_S, cancel=cancel)
    return [out[str(k)] for k in range(len(out))]


# ---------------------------------------------------------------- deep refine
def vocal_presence(pv: np.ndarray, pi: np.ndarray, sr: int) -> np.ndarray:
    """0..1 per bin: where (and shortly around where) the first pass heard a voice."""
    from scipy.ndimage import maximum_filter, uniform_filter

    fps = _fps(sr)
    dom = uniform_filter(pv / (pv + pi + EPS), size=(3, 5), mode="nearest")
    dom = maximum_filter(dom, size=(5, _odd(0.15 * fps)), mode="nearest")
    per_bin = np.clip((dom - 0.05) / 0.25, 0.0, 1.0)
    # Breaths and consonants sit just before/after phrases, in 0.5-12 kHz: open that band around
    # every frame where the vocal is clearly present.
    frame_db = 10 * np.log10(pv.sum(axis=0) + EPS) - 10 * np.log10((pv + pi).sum(axis=0) + EPS)
    active = maximum_filter((frame_db > -20.0).astype(np.float32), size=_odd(0.4 * fps), mode="nearest")
    f = _freqs(sr)
    breath = (np.clip((f - 500) / 300, 0, 1) * np.clip((12000 - f) / 2000, 0, 1))[:, None]
    return np.maximum(per_bin, 0.8 * breath * active[None, :])


def _refine_block(mix, voc, inst, residue, sr: int, strength: float) -> list[np.ndarray]:
    n = mix.shape[0]
    zv, zi = _stft(voc, sr), _stft(inst, sr)
    # Move only the part of the second pass that lies where a voice was: instrument parts the second
    # model mistook for voice elsewhere (synth leads, guitars) stay in the instrumental.
    # (A mixture re-masking step was tried here as well and measured: it lowered the SDR of both stems
    # by up to 2 dB on RoFormer output, so it is not used.)
    gate = vocal_presence(_power(zv), _power(zi), sr)
    zr = _stft(residue, sr) * (gate[None] * strength)
    return list(_consistent(mix, _istft(zv + zr, sr, n), _istft(zi - zr, sr, n)))


def deep_refine(mix: np.ndarray, voc: np.ndarray, inst: np.ndarray, sr: int, residue: np.ndarray | None,
                strength: float = 1.0, cancel: CancelToken | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Returns refined (vocals, instrumental).

    residue: vocals that a second pass (ideally a different model architecture) found in the instrumental.
    Without one the stems are only made exactly consistent with the mix.
    """
    if residue is None:
        return _consistent(mix, voc, inst)
    v, i = _blocks([mix, voc, inst, residue], sr, lambda m, a, b, r: _refine_block(m, a, b, r, sr, strength), cancel)
    return _consistent(mix, v, i)  # exact again after the block crossfades


# ---------------------------------------------------------------- vocal character
def _loud_ref_db(x: np.ndarray, sr: int) -> float:
    from scipy.ndimage import uniform_filter1d

    env = uniform_filter1d((x.astype(np.float32) ** 2).mean(axis=1), size=max(1, int(0.02 * sr)), mode="nearest")
    return float(np.percentile(10 * np.log10(env[:: max(1, sr // 200)] + EPS), 95)) if env.size else 0.0


def _dry_block(voc: np.ndarray, sr: int, ref_db: float, t60: float, strength: float) -> np.ndarray:
    from scipy.ndimage import uniform_filter1d

    n = voc.shape[0]
    z = _stft(voc, sr)
    hop = _nfft(sr) // 4
    # Smoothed power (and across the two channels): a reverb tail is noise-like, so single-frame
    # power swings by several dB and would make the late-reverb estimate unreliable.
    p = uniform_filter1d(np.abs(z) ** 2, size=5, axis=-1, mode="nearest")
    p = np.broadcast_to(p.mean(axis=0, keepdims=True), p.shape)
    delay = max(1, int(round(0.05 * sr / hop)))            # late reverb starts ~50 ms after the direct sound
    decay = float(np.exp(-2 * (3 * np.log(10) / t60) * delay * hop / sr))
    late = np.zeros_like(p)
    late[..., delay:] = decay * p[..., :-delay]
    for t in range(2 * delay, p.shape[-1]):                 # tail of earlier reflections
        late[..., t] = np.maximum(late[..., t], decay * late[..., t - delay])
    gain = np.clip(1.0 - 1.5 * strength * late / (p + EPS), 10 ** (-20 / 20), 1.0)
    gain = uniform_filter1d(gain, size=3, axis=-1, mode="nearest")
    y = _istft(z * gain, sr, n)
    # Room tone between phrases: up to 14 dB lower where the vocal is 40 dB under its loud parts.
    env = uniform_filter1d((y ** 2).mean(axis=1), size=max(1, int(0.02 * sr)), mode="nearest")
    env_db = 10 * np.log10(env + EPS)
    g_db = -14.0 * strength * np.clip((ref_db - 40.0 - env_db) / 10.0, 0.0, 1.0)
    g = uniform_filter1d(10 ** (g_db / 20), size=max(1, int(0.03 * sr)), mode="nearest")
    return (y * g[:, None]).astype(np.float32)


def estimate_t60(x: np.ndarray, sr: int, default: float = 0.8) -> float:
    """Blind reverberation time: the slow end of the free decays after notes stop (0.3-2.5 s).
    default is returned when no free decay could be measured."""
    from scipy.ndimage import uniform_filter1d

    hop = max(1, int(0.01 * sr))                               # 10 ms envelope
    e = (x.astype(np.float32) ** 2).mean(axis=1)
    n = e.shape[0] // hop
    if n < 50:
        return default
    env = 10 * np.log10(uniform_filter1d(e[: n * hop].reshape(n, hop).mean(axis=1), size=5, mode="nearest") + EPS)
    top = np.percentile(env, 95)
    rates = []
    k = 1
    while k < n - 1:
        # A note ends: the envelope falls through (loud level - 10 dB). Time how long the following
        # free decay needs from -5 dB to -25 dB below that point (a Schroeder-style T20 measurement).
        if env[k - 1] >= top - 10 > env[k]:
            start = env[k]
            a = b = None
            for j in range(k, min(n, k + 300)):                # look up to 3 s ahead
                if env[j] > start + 3:                         # a new note began: no clean decay here
                    break
                if a is None and env[j] <= start - 5:
                    a = j
                if a is not None and env[j] <= start - 25:
                    b = j
                    break
            if a is not None and b is not None and b > a:
                rates.append(20.0 / ((b - a) * 0.01))         # dB per second
            k = (b or a or k) + 1
        else:
            k += 1
    if not rates:
        return default
    rate = float(np.percentile(rates, 25))                     # the slowest decays are the room's
    return float(np.clip(60.0 / max(rate, 1e-3), 0.3, 2.5))


def dry_dsp(voc: np.ndarray, sr: int, t60: float | None = None, strength: float = 1.0,
            cancel: CancelToken | None = None) -> np.ndarray:
    """Spectral late-reverb suppression plus a gentle expander on the room tone between phrases."""
    ref = _loud_ref_db(voc, sr)
    t60 = t60 or estimate_t60(voc, sr)
    return _blocks([voc], sr, lambda v: [_dry_block(v, sr, ref, t60, strength)], cancel)[0]


def vocal_character(voc: np.ndarray, sr: int, amount: float, dry: np.ndarray | None = None,
                    cancel: CancelToken | None = None) -> np.ndarray:
    """amount 0 = natural (unchanged), 1 = dry studio. dry: neural de-reverb output, if available."""
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0:
        return voc
    if dry is None:
        dry = dry_dsp(voc, sr, cancel=cancel)
    return ((1 - amount) * voc + amount * dry).astype(np.float32)


# ---------------------------------------------------------------- instrumental texture
def _texture_block(mix, voc, inst, sr: int, amount: float) -> list[np.ndarray]:
    from scipy.ndimage import median_filter

    n = mix.shape[0]
    zx, zv, zi = _stft(mix, sr), _stft(voc, sr), _stft(inst, sr)
    f = _freqs(sr)
    # 1) Deep sub-bass belongs to the instrumental. Only below 30-60 Hz: real voices (low male
    #    fundamentals, chest resonance) do reach down to ~70 Hz, and moving more was measured to hurt them.
    move = zv * (np.clip((60.0 - f) / 30.0, 0.0, 1.0)[None, :, None] * amount)
    zv, zi = zv - move, zi + move
    # 2) Fill isolated holes in the instrumental, only where there was practically no voice (< 5 %):
    #    a looser limit was measured to bring vocal bleed back from the mix.
    pv, pi = _power(zv), _power(zi)
    ax = np.sqrt(_power(zx)) + EPS
    g = np.clip(np.sqrt(pi) / ax, 0.0, 1.0)
    typical = median_filter(g, size=(5, 9), mode="nearest")
    voice = pv / (pv + pi + EPS)
    lift = np.clip(typical - g, 0.0, None) * np.clip(1.0 - voice / 0.05, 0.0, 1.0) * amount
    mag = np.abs(zi)
    unit = np.where(mag > EPS, zi / (mag + EPS), zx / ax[None])
    add = (lift * ax)[None] * unit
    zv, zi = zv - add, zi + add
    return list(_consistent(mix, _istft(zv, sr, n), _istft(zi, sr, n)))


def _tone_stats(mix: np.ndarray, voc: np.ndarray, inst: np.ndarray, sr: int, edges: list[float]) -> dict:
    """Band energy and mid/side energy of mix and instrumental in frames where nobody sings."""
    zx, zv, zi = _stft(mix, sr), _stft(voc, sr), _stft(inst, sr)
    px, pv, pi = _power(zx), _power(zv), _power(zi)
    quiet = (10 * np.log10(pv.sum(axis=0) + EPS) - 10 * np.log10(px.sum(axis=0) + EPS)) < -30.0
    f = _freqs(sr)
    s = {"frames": int(quiet.sum()), "mix": [], "inst": [], "ms": [0.0, 0.0, 0.0, 0.0]}
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = (f >= lo) & (f < hi)
        s["mix"].append(float(px[band][:, quiet].sum()))
        s["inst"].append(float(pi[band][:, quiet].sum()))
    if zx.shape[0] == 2 and quiet.any():
        for k, z in enumerate((zx, zi)):
            mid, side = (z[0] + z[1]) / 2, (z[0] - z[1]) / 2
            s["ms"][2 * k] += float((np.abs(mid[:, quiet]) ** 2).sum())
            s["ms"][2 * k + 1] += float((np.abs(side[:, quiet]) ** 2).sum())
    return s


def protect_texture(mix: np.ndarray, voc: np.ndarray, inst: np.ndarray, sr: int, amount: float,
                    cancel: CancelToken | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Returns (vocals, instrumental) with the instrumental's body, tone and width kept."""
    from scipy.ndimage import uniform_filter1d

    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0:
        return voc, inst
    v, i = _blocks([mix, voc, inst], sr, lambda m, a, b: _texture_block(m, a, b, sr, amount), cancel)
    v, i = _consistent(mix, v, i)

    # 3) Tone and width the model lost, measured only where nobody sings (there the instrumental should
    #    equal the mix). Applied as one fixed EQ + width setting for the whole file.
    edges = [0, 120, 250, 500, 1000, 2000, 4000, 8000, 16000, sr / 2 + 1]
    totals = {"frames": 0, "mix": np.zeros(len(edges) - 1), "inst": np.zeros(len(edges) - 1), "ms": np.zeros(4)}
    step = int(BLOCK_S * sr)
    for s0 in range(0, mix.shape[0], step):
        if cancel:
            cancel.check()
        st = _tone_stats(mix[s0:s0 + step], v[s0:s0 + step], i[s0:s0 + step], sr, edges)
        totals["frames"] += st["frames"]
        totals["mix"] += st["mix"]
        totals["inst"] += st["inst"]
        totals["ms"] += st["ms"]
    if totals["frames"] / _fps(sr) < 2.0:  # not enough vocal-free music to measure reliably
        return v, i
    f = _freqs(sr)
    gain = np.ones_like(f)
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        band = (f >= lo) & (f < hi)
        r = np.sqrt((totals["mix"][b] + EPS) / (totals["inst"][b] + EPS))
        gain[band] = np.clip(r, 1.0, 10 ** (3 / 20)) ** amount
    gain = uniform_filter1d(gain, size=9, mode="nearest").astype(np.float32)  # smooth band edges
    mx, sx, mi, si = totals["ms"]
    k = 1.0
    if i.shape[1] == 2 and mi > EPS and si > EPS and mx > EPS:
        k = float(np.clip(np.sqrt((sx / mx) / (si / mi)), 0.8, 1.2)) ** amount

    def apply(piece: np.ndarray) -> list[np.ndarray]:
        z = _stft(piece, sr) * gain[None, :, None]
        if z.shape[0] == 2 and k != 1.0:
            mid, side = (z[0] + z[1]) / 2, (z[0] - z[1]) / 2
            z = np.stack([mid + k * side, mid - k * side])
        return [_istft(z, sr, piece.shape[0])]

    i = _blocks([i], sr, apply, cancel)[0]
    return v.astype(np.float32), i.astype(np.float32)
