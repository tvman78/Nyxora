"""Processing pipeline: load -> separate -> post-process -> safety guards -> export.

Safety guards run silently on every job (no prompts, no UI noise):
  * clipping/true-peak guard after every gain-changing step
  * empty-stem detection (skipped instead of writing silent files, reported as a note)
  * never overwriting existing files, atomic writes (.part -> final)
  * temp workspace always removed on success, cancel or error
  * input/output path validation
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import naming
from .audio import LOSSY, Audio, load, save
from .config import paths
from .dsp import cleanup, effects, level
from .logs import get
from .separation.base import CancelToken, Progress, scaled
from .separation.registry import first_available, get_backend, is_available
from .settings import JobSettings
from .tempfiles import TempWorkspace

log = get("pipeline")

# Ordered preferences per workflow/mode; the first installed model wins.
PLANS: dict[str, dict[str, list[str]]] = {
    "vocals": {
        "fast": ["htdemucs", "mdx-kim2", "builtin"],
        "balanced": ["melband-roformer", "htdemucs_ft", "builtin"],
        "max": ["bs-roformer", "melband-roformer", "htdemucs_ft", "builtin"],
    },
    "speech": {
        "fast": ["mdx-kim2", "htdemucs", "builtin-speech"],
        "balanced": ["melband-roformer", "htdemucs_ft", "builtin-speech"],
        "max": ["bs-roformer", "melband-roformer", "builtin-speech"],
    },
    "stems": {
        "fast": ["htdemucs", "builtin"],
        "balanced": ["htdemucs_6s", "htdemucs_ft", "builtin"],
        "max": ["htdemucs_6s", "htdemucs_ft", "builtin"],
    },
}


SPEECH_NAMES = {"vocals": "speech", "instrumental": "background"}


@dataclass
class StemResult:
    stem: str
    path: str | None
    check: dict
    skipped: bool = False


@dataclass
class JobResult:
    source: str
    outputs: list[StemResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    model: str = ""
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "source": self.source, "model": self.model, "seconds": round(self.seconds, 2),
            "notes": self.notes,
            "outputs": [o.__dict__ for o in self.outputs],
        }


def choose_model(settings: JobSettings) -> tuple[str, list[str]]:
    notes: list[str] = []
    if settings.model:
        if is_available(settings.model):
            return settings.model, notes
        notes.append(f"Model '{settings.model}' is not installed; using the best available one.")
    plan = PLANS[settings.workflow][settings.mode]
    chosen = first_available(*plan)
    if chosen.startswith("builtin") and not plan[0].startswith("builtin"):
        notes.append("Quality Pack is not installed: used the built-in preview separator. "
                     "Install it for studio-grade separation.")
        chosen = plan[-1]
    return chosen, notes


def separate(audio: Audio, settings: JobSettings, progress: Progress | None = None,
             cancel: CancelToken | None = None) -> tuple[dict[str, np.ndarray], str, list[str]]:
    """Run the separation stage for a workflow; returns stems, model id and notes."""
    if settings.workflow == "tools":
        return {"mix": audio.data}, "none", []
    model_id, notes = choose_model(settings)
    sep = get_backend(model_id)
    neural = not model_id.startswith("builtin")
    multi_pass = settings.mode == "max" and neural and settings.workflow != "stems"
    main_end = 0.5 if multi_pass else 0.9
    log.info("separating with %s (%s/%s)", model_id, settings.workflow, settings.mode)
    stems = sep.separate(audio.data, audio.sr, scaled(progress, 0.0, main_end), cancel)

    if multi_pass:
        # Ensemble: average with a second architecture to cancel model-specific artefacts.
        second = next((m for m in ("melband-roformer", "htdemucs_ft") if m != model_id and is_available(m)), None)
        if second and "vocals" in stems:
            other = get_backend(second).separate(audio.data, audio.sr, scaled(progress, main_end, 0.75), cancel)
            if "vocals" in other:
                stems["vocals"] = 0.5 * (stems["vocals"] + other["vocals"])
                stems["instrumental"] = audio.data - stems["vocals"]
                notes.append(f"Ensemble: {model_id} + {second}")
    if "instrumental" not in stems and "vocals" in stems:
        stems["instrumental"] = audio.data - stems["vocals"]

    if settings.post.residual_cleanup and neural and "instrumental" in stems and "vocals" in stems:
        # Second pass on the instrumental removes leftover vocals, breaths and vocal reverb.
        cancel and cancel.check()
        residue = sep.separate(stems["instrumental"], audio.sr, scaled(progress, 0.75, 0.9), cancel)
        if "vocals" in residue:
            stems["instrumental"] = stems["instrumental"] - residue["vocals"]
            stems["vocals"] = stems["vocals"] + residue["vocals"]
            notes.append("Residual vocal cleanup applied to the instrumental.")
    if settings.workflow == "speech":
        stems = {SPEECH_NAMES.get(k, k): v for k, v in stems.items()}
    if progress:
        progress(0.9, "separation finished")
    return stems, model_id, notes


def post_process(data: np.ndarray, sr: int, settings: JobSettings, stem: str,
                 cancel: CancelToken | None = None) -> tuple[np.ndarray, int, list[str]]:
    p = settings.post
    notes: list[str] = []
    out = data
    # Lossless outputs are only kept from clipping; lossy encoders need ~1 dB for inter-sample peaks.
    ceiling = p.ceiling_db if p.ceiling_db is not None else (-1.0 if settings.export.format in LOSSY else -0.1)
    if p.dereverb and stem in ("vocals", "speech", "mix"):
        if is_available("dereverb"):
            res = get_backend("dereverb").separate(out, sr, None, cancel)
            out = res.get("dry", out)
        else:
            notes.append("De-reverb needs the Quality Pack; skipped.")
    if p.denoise > 0:
        out = cleanup.denoise(out, sr, p.denoise)
    if p.trim_silence:
        out = cleanup.trim_silence(out, sr)
    if p.remove_silence:
        out = cleanup.remove_silence(out, sr)
    if p.bass_db:
        out = effects.bass_boost(out, sr, p.bass_db, p.bass_freq)
    if abs(p.speed - 1.0) > 1e-6:
        out = effects.change_speed(out, sr, p.speed, p.keep_pitch)
    if p.reverb_mix > 0:
        out = effects.reverb(out, sr, p.reverb_mix, p.reverb_decay)
    if p.normalize in ("peak", "lufs"):
        target = min(p.normalize_target, ceiling) if p.normalize == "peak" else p.normalize_target
        out = level.normalize(out, sr, p.normalize, target, ceiling)
    out = level.safe_peak(out, sr, ceiling)  # silent clipping guard, always on
    return out, sr, notes


def resolve_output_dir(settings: JobSettings, source: Path) -> Path:
    if settings.output_dir:
        out = Path(settings.output_dir).expanduser()
    else:
        out = paths.output
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def run(source: str | Path, settings: JobSettings, progress: Progress | None = None,
        cancel: CancelToken | None = None, index: int = 1) -> JobResult:
    t0 = time.time()
    source = Path(source).expanduser().resolve()
    result = JobResult(source=str(source))
    cancel = cancel or CancelToken()
    with TempWorkspace("job") as ws:
        if progress:
            progress(0.0, "loading")
        audio = load(source, temp_dir=ws.dir)
        if audio.frames == 0:
            raise ValueError("the file contains no audio")
        cancel.check()
        stems, model, notes = separate(audio, settings, scaled(progress, 0.02, 0.85), cancel)
        result.model, result.notes = model, notes

        wanted = settings.stems or list(stems)
        if settings.workflow == "tools":
            wanted = ["mix"]
        elif settings.workflow == "speech":
            wanted = list(dict.fromkeys(SPEECH_NAMES.get(s, s) for s in wanted))
        out_dir = resolve_output_dir(settings, source)
        for i, stem in enumerate(wanted):
            cancel.check()
            if stem not in stems:
                result.notes.append(f"Stem '{stem}' is not produced by {model}.")
                continue
            data = stems[stem]
            check = cleanup.check_stem(data, audio.data, audio.sr) if settings.workflow != "tools" \
                else cleanup.StemCheck(level.rms_db(data), 0.0, 1.0, False)
            if check.empty and settings.skip_empty:
                result.outputs.append(StemResult(stem, None, check.to_dict(), skipped=True))
                result.notes.append(f"'{stem}' has no meaningful signal; no file was written.")
                continue
            data, sr, post_notes = post_process(data, audio.sr, settings, stem, cancel)
            result.notes.extend(n for n in post_notes if n not in result.notes)
            bits = settings.export.resolve_subtype(audio.subtype) or settings.export.format
            name = naming.render(settings.naming, name=source.stem, stem=stem, mode=settings.mode,
                                 preset=settings.preset, workflow=settings.workflow,
                                 format=settings.export.format, sr=sr, bits=bits, index=index)
            from .audio import FORMATS

            target = naming.unique_path(out_dir / (name + FORMATS[settings.export.format][0]))
            written = save(audio.with_data(data, sr), target, settings.export)
            result.outputs.append(StemResult(stem, str(written), check.to_dict()))
            if progress:
                progress(0.87 + 0.13 * (i + 1) / len(wanted), f"saved {stem}")
    result.seconds = time.time() - t0
    log.info("job done: %s -> %d file(s) in %.1fs", source.name,
             sum(1 for o in result.outputs if o.path), result.seconds)
    return result


def preview(source: str | Path, settings: JobSettings, start: float, end: float,
            cache_dir: Path, cancel: CancelToken | None = None) -> dict:
    """Separate only [start, end] for A/B listening. Files go to cache_dir (temp, owned by caller)."""
    source = Path(source).expanduser().resolve()
    full = load(source, temp_dir=cache_dir)
    end = min(end, full.duration)
    start = max(0.0, min(start, end - 0.5))
    seg = full.segment(start, end)
    stems, model, notes = separate(seg, settings, None, cancel)
    from .audio import ExportSpec

    spec = ExportSpec(format="wav", bit_depth="float")
    files = {"original": str(save(seg, cache_dir / "original.wav", spec))}
    for stem, data in stems.items():
        out, sr, _ = post_process(data, seg.sr, settings, stem, cancel)
        files[stem] = str(save(seg.with_data(out, sr), cache_dir / f"{stem}.wav", spec))
    checks = {s: cleanup.check_stem(d, seg.data, seg.sr).to_dict() for s, d in stems.items()}
    return {"start": start, "end": end, "model": model, "notes": notes, "files": files, "checks": checks}
