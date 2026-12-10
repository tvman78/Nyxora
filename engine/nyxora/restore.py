"""Audio restoration: repair damaged or low-quality recordings.

Every step first measures whether its problem is really there and only then acts, so a clean file
passes through practically unchanged. Two controls:

* strength  0..1  how hard the problems that were found are repaired
* natural   0..1  how much of the original character is protected (higher = gentler noise floor,
                  less brightening, less echo removal, fewer rebuilt highs)

Steps (in this order):
  declip      flat-topped peaks are redrawn with a smooth curve through their neighbours
  declick     short isolated spikes (vinyl crackle, digital clicks) are interpolated over
  dehum       mains hum (50 or 60 Hz and its harmonics) is notched out with zero-phase filters
  denoise     stationary hiss / background noise, per-frequency noise profile, smoothed soft mask
  dereverb    late room reverberation (only when the room is clearly audible)
  tone        a muffled recording gets its presence back with a gentle high shelf; rumble is removed
  air         highs cut off by low-bitrate encoding are rebuilt from the octave below
The Quality Pack models (neural de-noise / de-reverb) are used in Maximum quality when installed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dsp import filters
from .logs import get
from .separation.base import CancelToken, Progress, process_chunked

log = get("restore")
EPS = 1e-12


@dataclass
class Report:
    """What was found and repaired; turned into notes for the user."""
    clipped: int = 0
    clicks: int = 0
    hum: int = 0                 # 50 / 60, 0 = none
    noise_db: float = 0.0        # how far the noise floor was lowered
    room: bool = False
    brightened_db: float = 0.0
    air_hz: int = 0              # rebuilt highs above this frequency
    neural: list[str] = field(default_factory=list)

    def notes(self) -> list[str]:
        n = []
        if self.clipped:
            n.append(f"Restore: {self.clipped} clipped spots repaired.")
        if self.clicks:
            n.append(f"Restore: {self.clicks} clicks removed.")
        if self.hum:
            n.append(f"Restore: mains hum removed ({self.hum} Hz).")
        if self.noise_db >= 1.0:
            n.append(f"Restore: background noise lowered by {round(self.noise_db)} dB.")
        if self.room:
            n.append("Restore: room echo reduced.")
        if self.brightened_db >= 0.5:
            n.append(f"Restore: muffled sound opened up (+{self.brightened_db:.1f} dB presence).")
        if self.air_hz:
            n.append(f"Restore: missing highs rebuilt above {self.air_hz / 1000:.1f} kHz.")
        if not n:
            n.append("Restore: no damage found; the sound was left as it was.")
        return n


# ---------------------------------------------------------------- helpers
def _mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


def _hermite_fill(y: np.ndarray, a: int, b: int) -> None:
    """Redraw y[a:b] (exclusive) with a cubic Hermite curve matching values and slopes at both ends."""
    n = y.shape[0]
    l, r = a - 1, b
    if l < 1 or r > n - 2:
        return
    p0, p1 = y[l], y[r]
    m0, m1 = (y[l] - y[l - 1]), (y[r + 1] - y[r])
    span = r - l
    t = np.arange(1, span, dtype=np.float64) / span
    h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
    h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
    y[a:b] = h00 * p0 + h10 * span * m0 + h01 * p1 + h11 * span * m1


def _runs(mask: np.ndarray) -> np.ndarray:
    """Start/end (exclusive) index pairs of True runs."""
    d = np.diff(np.concatenate([[0], mask.view(np.int8), [0]]))
    return np.stack([np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]], axis=1)


# ---------------------------------------------------------------- declip
def declip(x: np.ndarray, strength: float) -> tuple[np.ndarray, int]:
    """Clipping leaves runs of samples stuck at the same peak level. Redraw them as a smooth curve."""
    if strength <= 0:
        return x, 0
    out = x.astype(np.float64, copy=True)
    fixed = 0
    for c in range(out.shape[1]):
        y = out[:, c]
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak < 0.02:  # (a clipped recording may have been turned down afterwards)
            continue
        stuck = np.abs(y) >= peak * 0.998
        runs = _runs(stuck)
        runs = runs[(runs[:, 1] - runs[:, 0] >= 3) & (runs[:, 1] - runs[:, 0] <= 400)]
        # Real clipping repeats: a handful of flat tops is just the loudest note of the song.
        if len(runs) < 4 or runs[:, 1].sum() - runs[:, 0].sum() < 20:
            continue
        for a, b in runs:
            _hermite_fill(y, int(a), int(b))
        fixed += len(runs)
    if not fixed:
        return x, 0
    # Blend: strength 1 = fully redrawn tops.
    return (x + strength * (out.astype(np.float32) - x)).astype(np.float32), fixed


# ---------------------------------------------------------------- declick
def declick(x: np.ndarray, sr: int, strength: float) -> tuple[np.ndarray, int]:
    """A click is a spike in the second difference that is short (< 1.5 ms) and much larger than
    the local level of that difference. Drum hits are not: their high-frequency energy lasts."""
    if strength <= 0:
        return x, 0
    from scipy.ndimage import median_filter

    out = x.copy()
    k = 16.0 - 8.0 * strength                      # threshold over the local level
    max_len = max(2, int(0.0015 * sr))
    guard = max(8, int(0.002 * sr))                # the 2 ms around a click must be calm
    total = 0
    for c in range(x.shape[1]):
        y = x[:, c].astype(np.float64)
        d = np.zeros_like(y)
        d[1:-1] = np.abs(y[1:-1] - 0.5 * (y[:-2] + y[2:]))
        # Robust local level: median of the decimated |d| over ~20 ms (one spike does not lift it).
        step = max(1, sr // 4000)
        coarse = median_filter(d[::step], size=max(5, int(0.02 * sr / step)) | 1, mode="nearest")
        local = np.repeat(coarse, step)[: d.shape[0]] + 1e-6
        hit = d > k * local
        if not hit.any():
            continue
        # Merge spike samples that belong to one click.
        runs = _runs(np.convolve(hit, np.ones(5), mode="same") > 0)
        z = out[:, c].astype(np.float64)
        n = 0
        for a, b in runs:
            a, b = int(a), int(b)
            if b - a > max_len or a < guard or b > len(y) - guard:
                continue
            peak = d[a:b].max()
            # A click stands alone: right before and after it the signal is smooth again.
            # A drum hit or a consonant keeps its rough high-frequency energy for many milliseconds.
            if max(d[a - guard:a - 2].max(), d[b + 2:b + guard].max()) > 0.35 * peak:
                continue
            _hermite_fill(z, max(2, a - 2), min(len(y) - 2, b + 2))
            n += 1
        out[:, c] = z.astype(np.float32)
        total = max(total, n)
    if not total:
        return x, 0
    return out, total


# ---------------------------------------------------------------- hum
def detect_hum(x: np.ndarray, sr: int) -> tuple[int, list[int]]:
    """Mains hum: a narrow peak at 50 or 60 Hz and its harmonics, well above the spectrum around it."""
    from scipy.signal import welch

    m = _mono(x)
    if m.shape[0] < sr * 2:
        return 0, []
    f, p = welch(m[: sr * 60], fs=sr, nperseg=int(sr * 2))   # 0.5 Hz resolution, first minute
    db = 10 * np.log10(p + EPS)

    def prominence(freq: float) -> float:
        i = int(round(freq / (f[1] - f[0])))
        if i + 25 >= db.size:
            return 0.0
        peak = db[max(0, i - 1): i + 2].max()
        ring = np.concatenate([db[max(0, i - 25): max(0, i - 4)], db[i + 5: i + 26]])
        return float(peak - np.median(ring)) if ring.size else 0.0

    best, harmonics = 0, []
    best_score = 0.0
    for base in (50, 60):
        proms = [prominence(base * k) for k in range(1, 9)]
        score = float(np.mean(sorted(proms, reverse=True)[:3]))
        if score > best_score:
            best_score, best = score, base
            harmonics = [base * k for k, pr in zip(range(1, 9), proms) if pr > 6.0]
    if best_score < 10.0 or not harmonics:
        return 0, []
    return best, harmonics


def dehum(x: np.ndarray, sr: int, harmonics: list[int], strength: float) -> np.ndarray:
    from scipy.signal import iirnotch, sosfiltfilt, tf2sos

    if not harmonics or strength <= 0:
        return x
    y = x.astype(np.float64)
    for h in harmonics:
        b, a = iirnotch(h, Q=h / 2.0, fs=sr)       # ~2 Hz wide at every harmonic
        y = sosfiltfilt(tf2sos(b, a), y, axis=0)
    return (x + strength * (y.astype(np.float32) - x)).astype(np.float32)


# ---------------------------------------------------------------- denoise
NFFT = 2048


def _stft(x: np.ndarray, sr: int, n: int = NFFT) -> np.ndarray:
    from scipy.signal import stft

    return np.stack([stft(x[:, c], fs=sr, nperseg=n, noverlap=n * 3 // 4, boundary="even", padded=True)[2]
                     for c in range(x.shape[1])]).astype(np.complex64)


def _istft(z: np.ndarray, sr: int, length: int, n: int = NFFT) -> np.ndarray:
    from scipy.signal import istft

    chans = []
    for c in range(z.shape[0]):
        y = istft(z[c], fs=sr, nperseg=n, noverlap=n * 3 // 4, boundary=True)[1]
        chans.append(y[:length] if y.shape[0] >= length else np.pad(y, (0, length - y.shape[0])))
    return np.stack(chans, axis=1).astype(np.float32)


def noise_profile(x: np.ndarray, sr: int) -> tuple[np.ndarray, bool, float]:
    """Find a steady broadband noise floor (hiss, fan, tape, room tone).

    The quietest 10 % of the moments are where noise shows itself. It counts as noise when that
    spectrum is broadband and even (hiss), not a few peaks (quiet music), and it is within 65 dB of
    the loud parts. Returns the per-frequency noise power, whether noise was found, and its level
    relative to the loud parts in dB.
    """
    from scipy.ndimage import median_filter, uniform_filter1d

    m = _mono(x)
    # Up to four 15 s windows spread over the file keep this fast for long recordings.
    win = int(15 * sr)
    starts = [0] if m.shape[0] <= 4 * win else list(np.linspace(0, m.shape[0] - win, 4).astype(int))
    p = np.concatenate([np.abs(_stft(m[s:s + win, None], sr)[0]) ** 2 for s in starts], axis=1)
    if p.shape[1] < 20:
        return np.zeros(NFFT // 2 + 1), False, -120.0
    p = uniform_filter1d(p, size=5, axis=1, mode="nearest")
    f = np.fft.rfftfreq(NFFT, 1 / sr)
    band = (f > 1000) & (f < min(10000, sr / 2 - 500))
    e = p[band].sum(axis=0)
    quiet = e <= np.percentile(e, 10)
    sq = p[:, quiet].mean(axis=1)
    rel = float(10 * np.log10(e[quiet].mean() + EPS) - 10 * np.log10(np.percentile(e, 95) + EPS))
    # Evenness: the band spectrum against its own smooth trend (removes the pink/brown slope).
    sb = sq[band] + EPS
    trend = median_filter(sb, size=63, mode="nearest")
    ratio = sb / trend
    flatness = float(np.exp(np.mean(np.log(ratio))) / np.mean(ratio))
    abs_db = 10 * np.log10(sq[band].mean() + EPS)
    found = flatness > 0.55 and rel > -65.0 and abs_db > -125.0
    # Noise is broadband: a median across ~700 Hz keeps it and drops narrow peaks (held notes, which
    # are as steady as noise over time but must not be taken for it).
    floor = np.minimum(np.percentile(p, 10, axis=1), sq)
    prof = np.minimum(floor, median_filter(floor, size=33, mode="nearest"))
    return prof, bool(found), rel


def _denoise_block(x: np.ndarray, sr: int, prof: np.ndarray, amount: float, floor_db: float) -> np.ndarray:
    from scipy.ndimage import uniform_filter

    z = _stft(x, sr)
    p = np.abs(z) ** 2
    psm = uniform_filter(p, size=(1, 3, 3), mode="nearest")
    noise = prof[None, :, None] * (1.0 + 2.0 * amount)       # over-subtraction grows with strength
    gain = np.clip(1.0 - noise / (psm + EPS), 0.0, 1.0) ** 0.5
    floor = 10 ** (floor_db / 20)
    gain = floor + (1 - floor) * gain
    gain = uniform_filter(gain, size=(1, 3, 5), mode="nearest")
    return _istft(z * gain, sr, x.shape[0])


def denoise(x: np.ndarray, sr: int, prof: np.ndarray, amount: float, natural: float,
            cancel: CancelToken | None = None) -> tuple[np.ndarray, float]:
    floor_db = -(6.0 + 18.0 * amount * (1.0 - 0.5 * natural))
    out = process_chunked(x, sr, lambda b: {"y": _denoise_block(b, sr, prof, amount, floor_db)},
                          chunk_s=20.0, overlap_s=0.5, cancel=cancel)["y"]
    return out, -floor_db * 0.6


# ---------------------------------------------------------------- tone and air
def band_db(x: np.ndarray, sr: int, lo: float, hi: float) -> float:
    from scipy.signal import welch

    f, p = welch(_mono(x)[: sr * 120], fs=sr, nperseg=4096)
    sel = (f >= lo) & (f < hi)
    return float(10 * np.log10(p[sel].mean() + EPS)) if sel.any() else -120.0


def detect_cutoff(x: np.ndarray, sr: int) -> int:
    """Low-bitrate encoders cut everything above ~11, 15 or 16 kHz: a cliff in the long-term spectrum."""
    from scipy.signal import welch

    f, p = welch(_mono(x)[: sr * 120], fs=sr, nperseg=4096)
    db = 10 * np.log10(p + EPS)
    df = f[1] - f[0]
    best_f, best_drop = 0, 0.0
    for fc in np.arange(5000, min(sr / 2 - 1500, 19500), 100):
        i = int(fc / df)
        below = db[int((fc - 1500) / df): int((fc - 200) / df)].mean()
        above = db[int((fc + 200) / df): int((fc + 1500) / df)].mean()
        if below - above > best_drop:
            best_drop, best_f = below - above, int(fc)
    # The music must be loud enough below the cliff for the cliff to mean anything.
    if best_drop >= 25.0 and band_db(x, sr, 1000, 4000) - band_db(x, sr, best_f - 1500, best_f) < 45:
        return best_f
    return 0


def rebuild_air(x: np.ndarray, sr: int, cutoff: int, amount: float) -> np.ndarray:
    """Harmonics of the octave below the cutoff, placed above it at a natural, falling level."""
    from scipy.signal import butter, sosfilt, sosfiltfilt

    if amount <= 0 or cutoff <= 0 or cutoff > sr / 2 - 1000:
        return x
    src = sosfiltfilt(butter(4, [cutoff / 2, cutoff * 0.98], btype="band", fs=sr, output="sos"), x, axis=0)
    gen = np.abs(src) - np.mean(np.abs(src), axis=0)           # full-wave: one octave up
    gen = sosfiltfilt(butter(8, cutoff, btype="high", fs=sr, output="sos"), gen, axis=0)
    gen = sosfilt(butter(2, min(sr / 2 - 200, cutoff * 1.6), btype="low", fs=sr, output="sos"), gen, axis=0)
    ref = sosfiltfilt(butter(4, [cutoff * 0.75, cutoff * 0.98], btype="band", fs=sr, output="sos"), x, axis=0)
    r_ref, r_gen = np.sqrt(np.mean(ref ** 2)) + EPS, np.sqrt(np.mean(gen ** 2)) + EPS
    target = r_ref * 10 ** (-9 / 20)                          # highs sit below the band under them
    return (x + amount * gen * (target / r_gen)).astype(np.float32)


def tone(x: np.ndarray, sr: int, amount: float, cutoff: int) -> tuple[np.ndarray, float]:
    """Rumble below 25 Hz is always removed. A muffled balance (2-6 kHz far under 250 Hz-1 kHz)
    gets a presence shelf, at most +8 dB."""
    from scipy.signal import sosfiltfilt

    # Zero-phase (forward and backward): the waveform keeps its shape, only the levels change.
    y = sosfiltfilt(filters.highpass(sr, 22.0, 0.6), x, axis=0)
    top = min(6000, (cutoff or sr / 2) - 500)
    if amount <= 0 or top < 3000:
        return y.astype(np.float32), 0.0
    tilt = band_db(x, sr, 2000, top) - band_db(x, sr, 250, 1000)
    # Typical music and speech: about -10..-20 dB. Only a clearly dull balance counts as muffled
    # (dark mixes are a style, not damage).
    if tilt > -26.0:
        return y.astype(np.float32), 0.0
    lack = -20.0 - tilt
    if lack <= 1.0:
        return y.astype(np.float32), 0.0
    gain = float(min(lack, 8.0) * amount)
    if gain < 0.5:
        return y.astype(np.float32), 0.0
    y = sosfiltfilt(filters.high_shelf(sr, 2500.0, gain / 2, 0.7), y, axis=0)  # applied twice: half each way
    return y.astype(np.float32), gain


# ---------------------------------------------------------------- whole chain
def restore_audio(data: np.ndarray, sr: int, strength: float = 0.6, natural: float = 0.5,
                  neural: dict | None = None, progress: Progress | None = None,
                  cancel: CancelToken | None = None) -> tuple[np.ndarray, Report]:
    """neural: optional {"denoise": fn(x)->x, "dereverb": fn(x)->x} from the Quality Pack models."""
    from .refine import dry_dsp, estimate_t60

    strength = float(np.clip(strength, 0.0, 1.0))
    natural = float(np.clip(natural, 0.0, 1.0))
    soft = strength * (1.0 - 0.5 * natural)                   # for the steps that change the character
    rep = Report()
    neural = neural or {}

    def step(frac: float, msg: str) -> None:
        if cancel:
            cancel.check()
        if progress:
            progress(frac, msg)

    x = np.ascontiguousarray(data, dtype=np.float32)
    in_rms = float(np.sqrt(np.mean(x ** 2)) + EPS)
    step(0.02, "restoring: analysing")
    cutoff = detect_cutoff(x, sr)
    hum_base, harmonics = detect_hum(x, sr)
    t60 = estimate_t60(x, sr, default=0.0)   # 0 = no free decay measured: leave the room alone

    step(0.08, "restoring: clipping")
    x, rep.clipped = declip(x, strength)
    step(0.15, "restoring: clicks")
    x, rep.clicks = declick(x, sr, strength)
    if hum_base:
        step(0.25, "restoring: hum")
        x = dehum(x, sr, harmonics, strength)
        rep.hum = hum_base if strength > 0 else 0

    # Noise: only when a steady broadband floor was found (measured after clicks and hum are gone,
    # so they are not mistaken for it).
    prof, noisy, _ = noise_profile(x, sr)
    if noisy and strength > 0:
        step(0.3, "restoring: noise")
        if "denoise" in neural:
            dry = neural["denoise"](x)
            if dry is not None:
                a = strength * (1.0 - 0.3 * natural)
                x = ((1 - a) * x + a * dry).astype(np.float32)
                rep.neural.append("denoise")
                rep.noise_db = 12.0 * a
        if "denoise" not in rep.neural:
            x, rep.noise_db = denoise(x, sr, prof, strength, natural, cancel)

    if t60 > 0.9 and soft > 0:
        step(0.6, "restoring: room")
        dry = neural["dereverb"](x) if "dereverb" in neural else None
        if dry is not None:
            rep.neural.append("dereverb")
        else:
            dry = dry_dsp(x, sr, t60, strength=1.0, cancel=cancel)
        a = 0.7 * soft
        x = ((1 - a) * x + a * dry).astype(np.float32)
        rep.room = True

    step(0.8, "restoring: tone")
    x, rep.brightened_db = tone(x, sr, soft, cutoff)
    if cutoff:
        step(0.88, "restoring: highs")
        x = rebuild_air(x, sr, cutoff, soft)
        rep.air_hz = cutoff if soft > 0 else 0

    # Same loudness as before (EQ and noise removal move it); the export stage guards the peaks.
    out_rms = float(np.sqrt(np.mean(x ** 2)) + EPS)
    if out_rms > 1e-6:
        x = (x * min(in_rms / out_rms, 2.0)).astype(np.float32)
    step(1.0, "restoring: done")
    log.info("restore: %s", rep)
    return x, rep
