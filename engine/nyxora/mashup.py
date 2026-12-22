"""Mashup: the vocals of one song over the music (beat) of another, in the same tempo, key and beat.

Steps (the separation itself is done by the pipeline with the normal models):
  1. analyse both songs: tempo, beat grid, bar start (downbeat) and key       -> analyze_audio()
  2. plan: how much to stretch, how many semitones to shift, where to place  -> make_plan()
  3. stretch / shift with Rubber Band (in the bundled FFmpeg), place the vocals on the beat grid,
     level them against the beat, make room for them in the beat and limit  -> render()

Only numpy / scipy are used for the analysis, so it works in the bundled runtime.
"""
from __future__ import annotations

import math
import subprocess
import tempfile
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.signal.windows import gaussian, hann

from .audio import Audio, ffmpeg_exe, load, resample
from .dsp import filters, level
from .logs import get
from .separation.base import CancelToken, Progress

log = get("mashup")

SR = 22050                  # analysis sample rate
N_FFT = 2048
HOP = 256
FPS = SR / HOP              # onset envelope frames per second (~86)
ONSET_LAG = 0.029           # the flux of a centred 93 ms window peaks ~29 ms before the attack (measured)
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Kessler key profiles
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
TEMPOS = ("beat", "vocals", "middle")
FAR_APART = 25.0            # % tempo change above which the result is flagged


class MashupError(ValueError):
    pass


# ---------------------------------------------------------------- analysis
@dataclass
class Analysis:
    bpm: float              # tempo
    first_beat: float       # time of the first beat of the grid (seconds, 0 <= first_beat < beat length)
    downbeat: int           # which beat of the grid (0..3) starts a bar
    tonic: int              # 0 = C .. 11 = B
    mode: str               # major | minor
    key_confidence: float   # correlation margin of the best key over the next one (0..~0.5)
    beat_confidence: float  # how well the detected beats fit a straight grid (0..1)
    duration: float

    @property
    def beat_s(self) -> float:
        return 60.0 / self.bpm

    @property
    def first_downbeat(self) -> float:
        return self.first_beat + self.downbeat * self.beat_s

    @property
    def key_name(self) -> str:
        return f"{NOTES[self.tonic]} {self.mode}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(key=self.key_name, bpm=round(self.bpm, 2), first_beat=round(self.first_beat, 4),
                 key_confidence=round(self.key_confidence, 3), beat_confidence=round(self.beat_confidence, 3),
                 duration=round(self.duration, 2))
        return d


def _mono(data: np.ndarray, sr: int) -> np.ndarray:
    m = data.mean(axis=1) if data.ndim == 2 else data
    if sr != SR:
        g = gcd(int(sr), SR)
        m = resample_poly(m, SR // g, int(sr) // g)
    m = m.astype(np.float32)
    peak = float(np.max(np.abs(m))) if m.size else 0.0
    return m / peak if peak > 1e-6 else m


@lru_cache(maxsize=4)
def _band_matrix(n_bins: int, n_bands: int = 48, fmin: float = 30.0, fmax: float = 8000.0) -> np.ndarray:
    freqs = np.linspace(0, SR / 2, n_bins)
    edges = np.geomspace(fmin, fmax, n_bands + 2)
    m = np.zeros((n_bands, n_bins), dtype=np.float32)
    for i in range(n_bands):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - lo) / (mid - lo)
        down = (hi - freqs) / (hi - mid)
        m[i] = np.clip(np.minimum(up, down), 0, None)
    return m


def _frames(y: np.ndarray, n: int, hop: int):
    """Centered, Hann-windowed frames of y, yielded in blocks (bounded memory for long songs)."""
    yp = np.pad(y, (n // 2, n // 2))
    count = 1 + max(0, len(yp) - n) // hop
    view = np.lib.stride_tricks.sliding_window_view(yp, n)[::hop][:count]
    win = hann(n, sym=False).astype(np.float32)
    for a in range(0, count, 2048):
        yield view[a:a + 2048] * win


def _onsets(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Onset strength (spectral flux over log bands) and its low-frequency (kick) part."""
    bands, low = [], []
    lo_bins = None
    for blk in _frames(y, N_FFT, HOP):
        mag = np.abs(np.fft.rfft(blk, axis=1)).astype(np.float32)
        if lo_bins is None:
            lo_bins = np.linspace(0, SR / 2, mag.shape[1]) < 150.0
        bands.append(mag @ _band_matrix(mag.shape[1]).T)
        low.append(mag[:, lo_bins].sum(axis=1))
    s = np.log1p(100.0 * np.concatenate(bands))
    lo = np.log1p(100.0 * np.concatenate(low))
    flux = np.maximum(np.diff(s, axis=0, prepend=s[:1]), 0).sum(axis=1)
    lflux = np.maximum(np.diff(lo, prepend=lo[:1]), 0)

    def clean(x: np.ndarray) -> np.ndarray:
        x = np.maximum(x - uniform_filter1d(x, int(FPS)), 0)
        return (x / (x.std() + 1e-9)).astype(np.float32)

    return clean(flux), clean(lflux)


def _tempo(env: np.ndarray) -> float:
    """Coarse tempo from the autocorrelation of the onset envelope, with a gentle preference for ~120 BPM."""
    x = env - env.mean()
    n = 1 << int(math.ceil(math.log2(2 * len(x))))
    f = np.fft.rfft(x, n)
    ac = np.fft.irfft(f * np.conj(f), n)[: len(x)]
    ac /= ac[0] + 1e-9
    bpms = np.arange(55.0, 215.0, 0.25)
    lags = 60.0 * FPS / bpms

    def at(lag: np.ndarray) -> np.ndarray:
        return np.interp(lag, np.arange(len(ac)), ac, right=0.0)

    score = at(lags) + 0.5 * at(2 * lags) + 0.25 * at(4 * lags)
    prior = np.exp(-0.5 * (np.log2(bpms / 120.0) / 0.9) ** 2)
    return float(bpms[int(np.argmax(score * prior))])


def _track(env: np.ndarray, bpm: float, tightness: float = 100.0) -> np.ndarray:
    """Dynamic-programming beat tracker (Ellis 2007): beats at strong onsets, spaced about one period."""
    period = 60.0 * FPS / bpm
    w = max(3, int(period))
    local = np.convolve(env, gaussian(w | 1, std=max(period / 32.0, 1.0)), mode="same")
    offsets = np.arange(-int(round(2 * period)), -int(round(period / 2)) + 1)
    cost = -tightness * np.log(-offsets / period) ** 2
    n = len(local)
    score = local.astype(np.float64).copy()
    back = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        z = i + offsets
        ok = z >= 0
        if not ok.any():
            continue
        cand = score[z[ok]] + cost[ok]
        j = int(np.argmax(cand))
        if cand[j] > 0:
            score[i] = local[i] + cand[j]
            back[i] = z[ok][j]
    tail = max(1, int(period))
    i = n - tail + int(np.argmax(score[n - tail:]))
    beats = []
    while i >= 0:
        beats.append(i)
        i = int(back[i])
    return np.array(beats[::-1], dtype=np.float64)


def _grid(beats: np.ndarray, bpm: float) -> tuple[float, float, float]:
    """Straight beat grid fitted to the tracked beats: (beat length s, first beat s, fit quality 0..1)."""
    p = 60.0 / bpm
    t = beats / FPS
    if len(t) < 8:
        return p, (t[0] % p) if len(t) else 0.0, 0.0
    k = np.zeros(len(t))
    for i in range(1, len(t)):
        k[i] = k[i - 1] + max(1, round((t[i] - t[i - 1]) / p))
    keep = np.ones(len(t), dtype=bool)
    for _ in range(4):
        slope, icpt = np.polyfit(k[keep], t[keep], 1)
        res = t - (icpt + slope * k)
        keep = np.abs(res) < 0.12 * slope
        if keep.sum() < 8:
            break
    slope, icpt = np.polyfit(k[keep], t[keep], 1)
    quality = float(keep.mean())
    first = icpt % slope
    return float(slope), float(first), quality


def _downbeat(low: np.ndarray, env: np.ndarray, beat: float, first: float) -> int:
    """Bar start among 4 beats: where the kick (low onsets) is strongest."""
    times = np.arange(first, len(env) / FPS, beat)
    idx = np.clip(np.round(times * FPS).astype(int), 0, len(env) - 1)
    near = maximum_filter1d(low + 0.25 * env, 5)[idx]
    if len(near) < 8:
        return 0
    return int(np.argmax([near[m::4].mean() for m in range(4)]))


def _chroma(y: np.ndarray) -> np.ndarray:
    n, hop = 8192, 2048
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    use = (freqs >= 80.0) & (freqs <= 2000.0)
    pc = (np.round(12 * np.log2(freqs[use] / 440.0)) + 69).astype(int) % 12
    total = np.zeros(12)
    for blk in _frames(y, n, hop):
        mag = np.sqrt(np.abs(np.fft.rfft(blk, axis=1))[:, use])
        ch = np.stack([mag[:, pc == c].sum(axis=1) for c in range(12)], axis=1)
        norm = np.linalg.norm(ch, axis=1, keepdims=True)
        loud = norm[:, 0] > 0.1 * (norm.max() + 1e-9)
        total += (ch[loud] / (norm[loud] + 1e-9)).sum(axis=0)
    return total


def _key(chroma: np.ndarray) -> tuple[int, str, float]:
    scores = []
    for mode, prof in (("major", MAJOR), ("minor", MINOR)):
        for tonic in range(12):
            scores.append((float(np.corrcoef(chroma, np.roll(prof, tonic))[0, 1]), tonic, mode))
    scores.sort(reverse=True)
    best, tonic, mode = scores[0]
    # The relative key (same notes) is not a competitor: compare with the best key that has other notes.
    rel = (tonic + (3 if mode == "minor" else -3)) % 12
    other = next(s for s, t, m in scores[1:] if not (t == rel and m != mode))
    return tonic, mode, max(0.0, best - other)


def analyze_audio(audio: Audio, path: Path | str | None = None,
                  cancel: CancelToken | None = None) -> Analysis:
    key = _cache_key(path)
    if key and key in _cache:
        return _cache[key]
    y = _mono(audio.data, audio.sr)
    if len(y) < 4 * SR or float(np.sqrt(np.mean(y ** 2))) < 1e-4:
        raise MashupError("too short or silent")
    env, low = _onsets(y)
    cancel and cancel.check()
    bpm0 = _tempo(env)
    beats = _track(env, bpm0)
    cancel and cancel.check()
    beat, first, quality = _grid(beats, bpm0)
    downbeat = _downbeat(low, env, beat, first)
    first += ONSET_LAG
    if first >= beat:
        first -= beat
        downbeat = (downbeat - 1) % 4
    tonic, mode, kconf = _key(_chroma(y))
    a = Analysis(bpm=60.0 / beat, first_beat=first, downbeat=downbeat, tonic=tonic,
                 mode=mode, key_confidence=kconf, beat_confidence=quality, duration=audio.duration)
    log.info("analysed %s: %.2f BPM, %s (key %.2f, beat fit %.2f)", Path(path).name if path else "audio",
             a.bpm, a.key_name, kconf, quality)
    if key:
        with _lock:
            _cache[key] = a
            while len(_cache) > 32:
                _cache.popitem(last=False)
    return a


def analyze_file(path: Path | str, temp_dir: Path | None = None) -> Analysis:
    key = _cache_key(path)
    if key and key in _cache:
        return _cache[key]
    # Own folder: a job may be decoding the same file at the same time (same temp file name).
    with tempfile.TemporaryDirectory(prefix="nyx-ana-", dir=temp_dir) as tmp:
        audio = load(path, temp_dir=Path(tmp))
    return analyze_audio(audio, path)


_cache: "OrderedDict[tuple, Analysis]" = OrderedDict()
_lock = threading.Lock()


def _cache_key(path) -> tuple | None:
    if not path:
        return None
    try:
        st = Path(path).stat()
        return str(Path(path).resolve()), st.st_mtime_ns, st.st_size
    except OSError:
        return None


# ---------------------------------------------------------------- plan
@dataclass
class Plan:
    vocal_stretch: float    # output length / input length of the vocals
    beat_stretch: float     # same for the beat
    semitones: int          # pitch shift of the vocals
    offset: float           # output time (s) where vocal-song time 0 lands
    beat_s: float           # beat length in the output
    out_bpm: float
    key_matched: bool
    beat_bar0: float = 0.0  # output time of the beat's first bar start
    notes: list[str] = field(default_factory=list)

    @property
    def bar_s(self) -> float:
        return 4 * self.beat_s

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(out_bpm=round(self.out_bpm, 2), offset=round(self.offset, 3),
                 vocal_speed=round(100 * (1 / self.vocal_stretch - 1), 1),
                 beat_speed=round(100 * (1 / self.beat_stretch - 1), 1))
        return d


def key_shift(a: Analysis, b: Analysis) -> int:
    """Semitones that move song a's key onto song b's (relative major/minor count as the same notes)."""
    ta = (a.tonic + (3 if a.mode == "minor" else 0)) % 12
    tb = (b.tonic + (3 if b.mode == "minor" else 0)) % 12
    d = (tb - ta) % 12
    return d - 12 if d >= 6 else d


def make_plan(a: Analysis, b: Analysis, spec) -> Plan:
    """a = the song that gives the vocals, b = the song that gives the beat."""
    pa, pb = a.beat_s, b.beat_s
    # Half / double time: one vocal beat may span two beats of the other song.
    s = min((m * pb / pa for m in (0.5, 1.0, 2.0)), key=lambda r: abs(math.log(r)))
    mode = spec.tempo if spec.tempo in TEMPOS else "beat"
    sv, sb = {"beat": (s, 1.0), "vocals": (1.0, 1 / s), "middle": (math.sqrt(s), 1 / math.sqrt(s))}[mode]
    beat_out = pb * sb
    notes = [f"Mashup: vocals {a.bpm:.1f} BPM, {a.key_name}; beat {b.bpm:.1f} BPM, {b.key_name}."]
    vocal_pct, beat_pct = 100 * (1 / sv - 1), 100 * (1 / sb - 1)
    if abs(vocal_pct) >= 0.5:
        notes.append(f"Mashup: vocals {'sped up' if vocal_pct > 0 else 'slowed down'} {abs(vocal_pct):.1f}% "
                     f"to {60 / beat_out:.1f} BPM.")
    if abs(beat_pct) >= 0.5:
        notes.append(f"Mashup: beat {'sped up' if beat_pct > 0 else 'slowed down'} {abs(beat_pct):.1f}% "
                     f"to {60 / beat_out:.1f} BPM.")
    if max(abs(vocal_pct), abs(beat_pct)) > FAR_APART:
        notes.append("Mashup: the tempos are far apart; the stretched part may sound unnatural.")

    matched = False
    if spec.semitones is not None:
        semis = int(spec.semitones)
        if semis:
            notes.append(f"Mashup: vocals shifted {semis:+d} semitones (manual).")
    elif spec.key and min(a.key_confidence, b.key_confidence) >= 0.02:
        semis, matched = key_shift(a, b), True
        notes.append(f"Mashup: vocals shifted {semis:+d} semitones to the beat's key." if semis
                     else "Mashup: the keys already match.")
    else:
        semis = 0
        if spec.key:
            notes.append("Mashup: the key could not be detected reliably; the pitch was left as it is.")

    # Bar starts on bar starts; nothing of the vocal song is cut unless the user moves it earlier.
    offset = b.first_downbeat * sb - a.first_downbeat * sv
    while offset < -1e-6:
        offset += 4 * beat_out
    offset += int(spec.offset_beats) * beat_out
    return Plan(sv, sb, semis, offset, beat_out, 60 / beat_out, matched, b.first_downbeat * sb, notes)


# ---------------------------------------------------------------- stretch / shift
@lru_cache(maxsize=1)
def has_rubberband() -> bool:
    exe = ffmpeg_exe()
    if not exe:
        return False
    try:
        out = subprocess.run([exe, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=30,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except Exception:  # noqa: BLE001
        return False
    return " rubberband " in out


def _ffmpeg_filter(data: np.ndarray, sr: int, chain: str) -> np.ndarray:
    from .audio import _run_ffmpeg

    with tempfile.TemporaryDirectory(prefix="nyx-mash-") as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        sf.write(str(src), data, sr, subtype="FLOAT")
        _run_ffmpeg(["-i", str(src), "-af", chain, "-c:a", "pcm_f32le", str(dst)])
        out, _ = sf.read(str(dst), dtype="float32", always_2d=True)
    return out


def _atempo_chain(rate: float) -> list[str]:
    chain = []
    while rate < 0.5:
        chain.append("atempo=0.5")
        rate /= 0.5
    while rate > 2.0:
        chain.append("atempo=2.0")
        rate /= 2.0
    chain.append(f"atempo={rate:.6f}")
    return chain


def stretch(data: np.ndarray, sr: int, factor: float, semitones: int = 0, vocals: bool = True) -> np.ndarray:
    """Change the length by `factor` (output/input) and the pitch by `semitones`, keeping the voice's colour.

    Rubber Band (in the bundled FFmpeg) is used; without it, FFmpeg's atempo plus resampling."""
    target = int(round(len(data) * factor))
    if abs(factor - 1) < 1e-5 and not semitones:
        return data
    tempo, pitch = 1.0 / factor, 2.0 ** (semitones / 12.0)
    if has_rubberband():
        opts = [f"tempo={tempo:.6f}", f"pitch={pitch:.6f}", "pitchq=quality", "channels=together"]
        opts += ["formant=preserved", "transients=mixed"] if vocals else ["transients=crisp", "detector=percussive"]
        out = _ffmpeg_filter(data, sr, "rubberband=" + ":".join(opts))
    else:
        out = data
        if semitones:
            from .dsp.effects import change_speed

            out = change_speed(out, sr, pitch, keep_pitch=False)   # pitch * p, length / p
        rate = 1.0 / (pitch * factor) if semitones else tempo
        out = _ffmpeg_filter(out, sr, ",".join(_atempo_chain(rate)))
    if len(out) >= target:
        return np.ascontiguousarray(out[:target])
    return np.vstack([out, np.zeros((target - len(out), out.shape[1]), dtype=np.float32)])


# ---------------------------------------------------------------- mix
def _stereo(x: np.ndarray) -> np.ndarray:
    return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]


def _frame_db(x: np.ndarray, sr: int, ms: float = 50.0) -> np.ndarray:
    hop = max(1, int(sr * ms / 1000))
    n = len(x) // hop
    if n == 0:
        return np.full(1, -120.0)
    p = np.square(x[: n * hop].reshape(n, hop, -1), dtype=np.float64).mean(axis=(1, 2))
    return 10 * np.log10(np.maximum(p, 1e-12))


def active_db(x: np.ndarray, sr: int) -> float:
    """Loudness of the parts where something plays (pauses do not pull it down)."""
    f = _frame_db(x, sr)
    on = f[(f > f.max() - 30) & (f > -70)]
    return float(10 * np.log10(np.mean(10 ** (on / 10)))) if on.size else -120.0


def make_room(beat: np.ndarray, vocals: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """Lower the beat's mid range (where the voice lives) by up to 5 dB while the vocals sing."""
    if amount <= 0 or not len(beat):
        return beat
    f = _frame_db(vocals, sr, 10.0)
    ref = active_db(vocals, sr)
    env = uniform_filter1d(maximum_filter1d(f, 25), 5)                 # ~250 ms hold, smooth edges
    presence = np.clip((env - (ref - 20.0)) / 15.0, 0.0, 1.0)
    hop = max(1, int(sr * 0.01))
    gain_db = -5.0 * amount * presence
    g = 10 ** (np.interp(np.arange(len(beat)), np.arange(len(gain_db)) * hop + hop / 2, gain_db) / 20)
    mid = sosfiltfilt(butter(2, [300, 4000], btype="bandpass", fs=sr, output="sos"), beat, axis=0)
    return (beat + (g[:, None] - 1.0) * mid).astype(np.float32)


def _place(out: np.ndarray, x: np.ndarray, at: int) -> None:
    a, b = max(0, at), min(len(out), at + len(x))
    if b > a:
        out[a:b] += x[a - at:b - at]


def _loop_beat(beat: np.ndarray, sr: int, start_s: float, bar_s: float, need: int) -> np.ndarray:
    """Repeat whole bars of the beat (from its first bar start) until it is `need` samples long."""
    a = int(round(start_s * sr))
    bars = int((len(beat) - a) / (bar_s * sr))
    if bars < 1 or len(beat) >= need:
        return beat
    body_end = a + int(round(bars * bar_s * sr))
    body = beat[a:body_end]
    xf = min(int(0.01 * sr), len(body) // 4)
    ramp = np.linspace(0, 1, xf, dtype=np.float32)[:, None]
    out = [beat[:body_end]]
    total = body_end
    while total < need:
        piece = body.copy()
        prev = out[-1]
        prev[-xf:] = prev[-xf:] * (1 - ramp) + piece[:xf] * ramp   # tiny crossfade at the loop point
        out.append(piece[xf:])
        total += len(piece) - xf
    return np.concatenate(out)[:need]


def render(vocals: np.ndarray, beat: np.ndarray, sr: int, plan: Plan, spec, *, voc_t0: float = 0.0,
           beat_t0: float = 0.0, out_start: float = 0.0, out_len: float | None = None, full: bool = True,
           progress: Progress | None = None, cancel: CancelToken | None = None) -> tuple[np.ndarray, list[str]]:
    """Mix the vocals over the beat. vocals start at vocal-song time voc_t0, beat at beat-song time beat_t0;
    the result covers output time [out_start, out_start + out_len) (the whole song when full=True)."""
    notes: list[str] = []
    if progress:
        progress(0.0, "mashup stretch")
    v = _stretch_part(_stereo(vocals), sr, plan.vocal_stretch, plan.semitones, True)
    cancel and cancel.check()
    if progress:
        progress(0.5, "mashup stretch")
    b = _stretch_part(_stereo(beat), sr, plan.beat_stretch, 0, False)
    cancel and cancel.check()
    v = filters.apply(filters.highpass(sr, 90.0), v)
    v_at = voc_t0 * plan.vocal_stretch + plan.offset - out_start
    b_at = beat_t0 * plan.beat_stretch - out_start
    if full:
        end = b_at + len(b) / sr
        vocal_end = v_at + _last_sound(v, sr)
        if spec.length == "vocals" and vocal_end + plan.bar_s > end:
            need = int(round((vocal_end + plan.bar_s - b_at) * sr))
            looped = _loop_beat(b, sr, plan.beat_bar0, plan.bar_s, need)
            if len(looped) > len(b):
                notes.append("Mashup: the beat was looped so the vocals can finish.")
            b = looped
            end = b_at + len(b) / sr
        out_len = end
    n = int(round(out_len * sr))
    vt = np.zeros((n, 2), dtype=np.float32)
    bt = np.zeros((n, 2), dtype=np.float32)
    _place(vt, v, int(round(v_at * sr)))
    _place(bt, b, int(round(b_at * sr)))
    del v, b
    # Level: vocals sit about 1 dB under the beat's loudness, plus the user's choice.
    vdb, bdb = active_db(vt, sr), active_db(bt, sr)
    if vdb > -100 and bdb > -100:
        vt *= 10 ** (np.clip(bdb - 1.0 + spec.vocal_db - vdb, -24, 24) / 20)
    bt = make_room(bt, vt, sr, spec.duck)
    if full:
        cut = int(round((v_at + len(vt) / sr) * sr)) > n  # vocals were longer than the beat
        if cut or spec.length == "vocals":
            fade = min(n, int(3.0 * sr))
            ramp = np.linspace(1, 0, fade, dtype=np.float32)[:, None]
            vt[n - fade:] *= ramp
            if spec.length == "vocals":
                bt[n - fade:] *= ramp
    mix = vt + bt
    if progress:
        progress(1.0, "mashup mix")
    return level.limiter(mix, sr, -1.0), notes


def _stretch_part(x: np.ndarray, sr: int, factor: float, semis: int, vocals: bool) -> np.ndarray:
    return stretch(x.astype(np.float32), sr, factor, semis, vocals) if len(x) else x


def _last_sound(x: np.ndarray, sr: int) -> float:
    f = _frame_db(x, sr)
    on = np.nonzero(f > f.max() - 40)[0]
    return (on[-1] + 1) * 0.05 if on.size else 0.0


def match_rate(a: Audio, b: Audio) -> tuple[Audio, Audio]:
    """Both at the beat song's sample rate (at least 44.1 kHz)."""
    sr = max(b.sr, 44100)
    return (resample(a, sr) if a.sr != sr else a), (resample(b, sr) if b.sr != sr else b)
