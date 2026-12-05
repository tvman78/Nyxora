"""Audio container + lossless-first I/O.

Internally every signal is float32 shaped (frames, channels) at the source sample rate.
Nothing is resampled or re-quantised unless the user explicitly asks for it.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from .logs import get

log = get("audio")

NATIVE_READ = {".wav", ".flac", ".ogg", ".oga", ".aif", ".aiff", ".mp3", ".w64", ".caf"}
FORMATS = {
    # name: (extension, soundfile format or None for ffmpeg, allowed subtypes)
    "wav": (".wav", "WAV", ("PCM_16", "PCM_24", "PCM_32", "FLOAT")),
    "flac": (".flac", "FLAC", ("PCM_16", "PCM_24")),
    "aiff": (".aiff", "AIFF", ("PCM_16", "PCM_24", "PCM_32", "FLOAT")),
    "mp3": (".mp3", None, ()),
    "ogg": (".ogg", "OGG", ("VORBIS",)),
    "opus": (".opus", None, ()),
    "m4a": (".m4a", None, ()),   # AAC
    "alac": (".m4a", None, ()),  # Apple Lossless
}
LOSSY = {"mp3", "ogg", "opus", "m4a"}
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class Audio:
    data: np.ndarray            # float32 (frames, channels)
    sr: int
    subtype: str = "PCM_24"     # source bit depth, used by "keep original"
    source: Path | None = None
    meta: dict = field(default_factory=dict)

    @property
    def frames(self) -> int:
        return self.data.shape[0]

    @property
    def channels(self) -> int:
        return self.data.shape[1]

    @property
    def duration(self) -> float:
        return self.frames / float(self.sr)

    def with_data(self, data: np.ndarray, sr: int | None = None) -> "Audio":
        return replace(self, data=np.ascontiguousarray(data, dtype=np.float32), sr=sr or self.sr)

    def segment(self, start: float, end: float) -> "Audio":
        a = max(0, int(start * self.sr))
        b = min(self.frames, int(end * self.sr))
        return self.with_data(self.data[a:b])


def ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def ensure_ffmpeg_on_path() -> str | None:
    """Expose the bundled ffmpeg as plain `ffmpeg` on PATH (some model libraries call it by name)."""
    import os

    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    exe = ffmpeg_exe()
    if not exe:
        return None
    from .config import paths

    bin_dir = paths.root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not target.exists() or target.stat().st_size != Path(exe).stat().st_size:
        shutil.copy2(exe, target)
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    return str(target)


def _run_ffmpeg(args: list[str]) -> None:
    exe = ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg is required for this format but was not found")
    proc = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", *args],
                          capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()[-400:]}")


def probe(path: Path) -> dict:
    path = Path(path)
    if path.suffix.lower() in NATIVE_READ:
        try:
            i = sf.info(str(path))
            return {"sr": i.samplerate, "channels": i.channels, "duration": i.duration,
                    "subtype": i.subtype, "format": i.format}
        except Exception:
            pass
    a = load(path)
    return {"sr": a.sr, "channels": a.channels, "duration": a.duration, "subtype": a.subtype, "format": "ffmpeg"}


def load(path: str | Path, temp_dir: Path | None = None) -> Audio:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() in NATIVE_READ:
        try:
            info = sf.info(str(path))
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            return Audio(data, sr, _norm_subtype(info.subtype), path)
        except Exception as exc:  # fall through to ffmpeg (odd mp3/ogg variants)
            log.debug("soundfile could not read %s: %s", path.name, exc)
    # Anything else (m4a, aac, opus, video files...) is decoded by ffmpeg to 32-bit float.
    import tempfile

    tmp_root = temp_dir or Path(tempfile.gettempdir())
    tmp = tmp_root / f"nyx-decode-{abs(hash(str(path)))}.wav"
    try:
        _run_ffmpeg(["-i", str(path), "-vn", "-map", "0:a:0", "-c:a", "pcm_f32le", str(tmp)])
        data, sr = sf.read(str(tmp), dtype="float32", always_2d=True)
    finally:
        tmp.unlink(missing_ok=True)
    return Audio(data, sr, "PCM_24", path)


def _norm_subtype(sub: str) -> str:
    if sub in ("PCM_16", "PCM_24", "PCM_32", "FLOAT"):
        return sub
    if sub in ("DOUBLE",):
        return "FLOAT"
    if sub in ("PCM_S8", "PCM_U8"):
        return "PCM_16"
    return "PCM_24"  # lossy sources are written at 24-bit so no extra loss is added


def resample(audio: Audio, target_sr: int) -> Audio:
    if target_sr == audio.sr:
        return audio
    from math import gcd

    g = gcd(target_sr, audio.sr)
    up, down = target_sr // g, audio.sr // g
    from scipy.signal import resample_poly  # imported on first use: keeps startup fast

    out = resample_poly(audio.data, up, down, axis=0, window=("kaiser", 12.0))
    return audio.with_data(out.astype(np.float32), sr=target_sr)


def _tpdf_dither(data: np.ndarray, bits: int) -> np.ndarray:
    lsb = 1.0 / (2 ** (bits - 1))
    rng = np.random.default_rng(0)
    noise = (rng.random(data.shape, dtype=np.float32) - rng.random(data.shape, dtype=np.float32)) * lsb
    return data + noise


@dataclass
class ExportSpec:
    format: str = "wav"
    bit_depth: str = "source"      # "source" | "16" | "24" | "32" | "float"
    sample_rate: int | str = "source"
    mp3_bitrate: int = 320
    aac_bitrate: int = 320

    def resolve_subtype(self, source_subtype: str) -> str | None:
        fmt = FORMATS[self.format]
        allowed = fmt[2]
        if not allowed:
            return None
        if self.format == "ogg":
            return "VORBIS"
        wanted = {"16": "PCM_16", "24": "PCM_24", "32": "PCM_32", "float": "FLOAT"}.get(
            self.bit_depth, source_subtype)
        if wanted in allowed:
            return wanted
        return "PCM_24" if "PCM_24" in allowed else allowed[-1]


def save(audio: Audio, path: str | Path, spec: ExportSpec | None = None) -> Path:
    spec = spec or ExportSpec()
    if spec.format not in FORMATS:
        raise ValueError(f"unsupported format: {spec.format}")
    ext, sf_format, _ = FORMATS[spec.format]
    path = Path(path).with_suffix(ext)
    path.parent.mkdir(parents=True, exist_ok=True)

    if spec.sample_rate != "source":
        audio = resample(audio, int(spec.sample_rate))
    if spec.format in ("mp3", "opus") and audio.sr > 48000:
        audio = resample(audio, 48000)  # format limit, not a choice
    data = audio.data
    subtype = spec.resolve_subtype(audio.subtype)

    if sf_format is not None:
        if subtype == "PCM_16":
            data = _tpdf_dither(data, 16)
        if subtype and subtype.startswith("PCM"):
            data = np.clip(data, -1.0, 1.0)
        part = path.with_name(path.name + ".part")
        sf.write(str(part), data, audio.sr, subtype=subtype, format=sf_format)
        part.replace(path)
        return path

    # ffmpeg-encoded formats: hand over a 32-bit float intermediate (no extra quantisation).
    tmp = path.with_name(path.stem + ".nyx-tmp.wav")
    sf.write(str(tmp), np.clip(data, -1.0, 1.0), audio.sr, subtype="FLOAT")
    try:
        codec = {
            "mp3": ["-c:a", "libmp3lame", "-b:a", f"{spec.mp3_bitrate}k", "-q:a", "0"],
            "opus": ["-c:a", "libopus", "-b:a", "256k"],
            "m4a": ["-c:a", "aac", "-b:a", f"{spec.aac_bitrate}k"],
            "alac": ["-c:a", "alac", "-sample_fmt", "s32p"],
        }[spec.format]
        part = path.with_name(path.stem + ".part" + path.suffix)
        _run_ffmpeg(["-i", str(tmp), *codec, str(part)])
        part.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
