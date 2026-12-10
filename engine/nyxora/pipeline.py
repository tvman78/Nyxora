"""Processing pipeline: load -> separate -> post-process -> safety guards -> export.

Safety guards run silently on every job (no prompts, no UI noise):
  * clipping/true-peak guard after every gain-changing step
  * empty-stem detection (skipped instead of writing silent files, reported as a note)
  * never overwriting existing files, atomic writes (.part -> final)
  * temp workspace always removed on success, cancel or error
  * input/output path validation
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import naming, refine
from .audio import LOSSY, Audio, load, save
from .config import paths
from .dsp import cleanup, effects, level
from .logs import get
from .separation import runtime
from .separation.base import Cancelled, CancelToken, Progress, scaled
from .separation.registry import first_available, get_backend, is_available
from .settings import JobSettings
from .tempfiles import TempWorkspace

log = get("pipeline")


class JobError(Exception):
    """A problem with the input the user can act on. code is translated by the UI."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def load_checked(source: Path, temp_dir: Path) -> Audio:
    """Load a file, turning missing / unreadable / empty input into a clear JobError."""
    if not source.exists():
        raise JobError("missing", f"The file no longer exists: {source.name}")
    if source.is_dir():
        raise JobError("unreadable", f"Not an audio file: {source.name}")
    try:
        if source.stat().st_size == 0:
            raise JobError("empty", f"The file is empty: {source.name}")
        audio = load(source, temp_dir=temp_dir)
    except JobError:
        raise
    except MemoryError:
        raise JobError("memory", f"Not enough memory to open {source.name}")
    except Exception as exc:
        log.warning("cannot read %s: %s", source, exc)
        raise JobError("unreadable", f"The file could not be read (damaged or unsupported format): {source.name}")
    if audio.frames == 0 or not np.isfinite(audio.data).all():
        if audio.frames and not np.isfinite(audio.data).all():
            audio.data = np.nan_to_num(audio.data, nan=0.0, posinf=1.0, neginf=-1.0)
        else:
            raise JobError("empty", f"The file contains no audio: {source.name}")
    return audio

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


def ensemble_partner(settings: JobSettings, model_id: str) -> str | None:
    """Second model averaged with the first in Maximum mode (vocals/speech), if one is installed."""
    if settings.mode != "max" or model_id.startswith("builtin") or settings.workflow in ("stems", "tools"):
        return None
    return next((m for m in ("melband-roformer", "htdemucs_ft") if m != model_id and is_available(m)), None)


_FAMILY = {"bs-roformer": "roformer", "melband-roformer": "roformer", "mdx-kim2": "mdx",
           "htdemucs": "demucs", "htdemucs_ft": "demucs", "htdemucs_6s": "demucs"}


def refine_partner(model_id: str) -> str | None:
    """Model for the deep-refine second pass: a different architecture than the first pass.

    A model run again on its own instrumental finds practically nothing (measured: MelBand RoFormer
    on its own output left a residue at -115 dB), so the second look has to come from another family.
    """
    if model_id.startswith("builtin"):
        return None
    family = _FAMILY.get(model_id)
    return next((m for m in ("mdx-kim2", "melband-roformer", "bs-roformer", "htdemucs")
                 if _FAMILY.get(m) != family and is_available(m)), None)


def separate(audio: Audio, settings: JobSettings, progress: Progress | None = None,
             cancel: CancelToken | None = None) -> tuple[dict[str, np.ndarray], str, list[str]]:
    """Run the separation stage for a workflow; returns stems, model id and notes.

    On the GPU, an out-of-memory error frees the card and repeats the stage on the CPU at the same
    quality, so the job still finishes.
    """
    if settings.workflow == "tools":
        return {"mix": audio.data}, "none", []
    if settings.workflow == "restore":
        return restore_sound(audio, settings, progress, cancel)
    dev = runtime.device()
    try:
        return _separate(audio, settings, progress, cancel)
    except Cancelled:
        raise
    except Exception as exc:
        if dev == "cpu" or not runtime.is_oom(exc):
            raise
        log.warning("GPU ran out of memory (%s); repeating on the CPU", exc)
        runtime.models.drop_device(dev)
        with runtime.cpu_only():
            stems, model, notes = _separate(audio, settings, progress, cancel)
        notes.insert(0, "The GPU ran out of memory: this file was finished on the CPU at the same quality.")
        return stems, model, notes


def _separate(audio: Audio, settings: JobSettings, progress: Progress | None,
              cancel: CancelToken | None) -> tuple[dict[str, np.ndarray], str, list[str]]:
    model_id, notes = choose_model(settings)
    sep = get_backend(model_id)
    neural = not model_id.startswith("builtin")
    p = settings.post
    pair = settings.workflow in ("vocals", "speech")
    second = ensemble_partner(settings, model_id)
    partner = refine_partner(model_id) if (pair and p.refine) else None
    second_pass = pair and neural and (bool(partner) or p.residual_cleanup)
    # Progress budget of this stage (0..0.9), split by how many model passes will run.
    passes = 1 + bool(second) + bool(second_pass)
    span = (0.8 if (pair and (p.refine or p.texture > 0 or p.vocal_dry > 0)) else 0.9) / passes
    at = 0.0

    def stage() -> Progress:
        nonlocal at
        s = scaled(progress, at, at + span)
        at += span
        return s

    def extra(what: str, fn):
        """Run an optional extra pass. If it fails (e.g. the computer runs out of RAM), the job still
        delivers the main separation and says what was skipped, instead of failing as a whole."""
        try:
            return fn()
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            if runtime.is_oom(exc) and runtime.device() != "cpu":
                raise  # GPU out of memory: the caller repeats the whole file on the CPU
            log.warning("%s skipped: %s", what, exc)
            gc.collect()
            notes.append(f"Skipped: {what} (not enough memory or it failed); the main separation is complete.")
            return None

    log.info("separating with %s (%s/%s) on %s", model_id, settings.workflow, settings.mode, runtime.device())
    stems = sep.separate(audio.data, audio.sr, stage(), cancel)

    if second and "vocals" in stems:
        # Ensemble: average with a second architecture to cancel model-specific artefacts.
        other = extra("ensemble", lambda: get_backend(second).separate(audio.data, audio.sr, stage(), cancel)) or {}
        if "vocals" in other:
            stems["vocals"] = 0.5 * (stems["vocals"] + other["vocals"])
            stems["instrumental"] = audio.data - stems["vocals"]
            notes.append(f"Ensemble: {model_id} + {second}")
    if "instrumental" not in stems and "vocals" in stems:
        stems["instrumental"] = audio.data - stems["vocals"]
    has_pair = pair and "vocals" in stems and "instrumental" in stems

    if second_pass and has_pair:
        # Second pass on the instrumental finds leftover vocals, breaths and vocal reverb.
        cancel and cancel.check()
        if partner:
            def deep():
                residue = get_backend(partner).separate(stems["instrumental"], audio.sr, stage(), cancel).get("vocals")
                if progress:
                    progress(at, "refining")
                return refine.deep_refine(audio.data, stems["vocals"], stems["instrumental"], audio.sr, residue, cancel=cancel)
            done = extra("deep refine", deep)
            if done is not None:
                stems["vocals"], stems["instrumental"] = done
                notes.append(f"Deep refine: second look by {partner}, applied only where the voice was.")
        else:
            residue = (extra("residual cleanup", lambda: sep.separate(stems["instrumental"], audio.sr, stage(), cancel)) or {}).get("vocals")
            if residue is not None:
                stems["instrumental"] = stems["instrumental"] - residue
                stems["vocals"] = stems["vocals"] + residue
                notes.append("Residual vocal cleanup applied to the instrumental.")
    elif p.refine and pair:
        notes.append("Deep refine needs the Quality Pack (a second model); skipped.")

    if p.texture > 0 and has_pair:
        cancel and cancel.check()
        if progress:
            progress(max(at, 0.8), "refining")
        stems["vocals"], stems["instrumental"] = refine.protect_texture(
            audio.data, stems["vocals"], stems["instrumental"], audio.sr, p.texture, cancel=cancel)
        notes.append("Instrumental texture protection applied.")

    vocal_wanted = not settings.stems or any(s in ("vocals", "speech") for s in settings.stems)
    if p.vocal_dry > 0 and pair and "vocals" in stems and vocal_wanted:
        cancel and cancel.check()
        if progress:
            progress(max(at, 0.85), "refining")
        dry = None
        if is_available("dereverb"):
            dry = (extra("vocal character model", lambda: get_backend("dereverb").separate(stems["vocals"], audio.sr, None, cancel)) or {}).get("dry")
        stems["vocals"] = refine.vocal_character(stems["vocals"], audio.sr, p.vocal_dry, dry, cancel=cancel)
        notes.append(f"Vocal character: {round(p.vocal_dry * 100)}% dry studio.")

    if settings.workflow == "speech":
        stems = {SPEECH_NAMES.get(k, k): v for k, v in stems.items()}
    if progress:
        progress(0.9, "separation finished")
    return stems, model_id, notes


def restore_sound(audio: Audio, settings: JobSettings, progress: Progress | None = None,
                  cancel: CancelToken | None = None) -> tuple[dict[str, np.ndarray], str, list[str]]:
    """Audio restoration. In Maximum quality the Quality Pack's neural de-noise and de-reverb models
    help when installed; if one of them fails, its DSP counterpart is used instead."""
    from . import restore

    r = settings.restore
    neural = {}
    if settings.mode == "max":
        def model(mid: str, key: str):
            def run(x: np.ndarray) -> np.ndarray | None:
                try:
                    return get_backend(mid).separate(x, audio.sr, None, cancel).get(key)
                except Cancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    log.warning("restore: %s model skipped: %s", mid, exc)
                    if runtime.is_oom(exc):
                        runtime.free_gpu()
                    return None
            return run
        for mid in ("denoise", "dereverb"):
            if is_available(mid):
                neural[mid] = model(mid, "dry")
    out, rep = restore.restore_audio(audio.data, audio.sr, r.strength, r.natural, neural, progress, cancel)
    notes = rep.notes()
    if rep.neural:
        notes.append("Restore: Quality Pack models used (" + ", ".join(rep.neural) + ").")
    if progress:
        progress(0.9, "separation finished")
    return {"restored": out}, "restore", notes


def post_process(data: np.ndarray, sr: int, settings: JobSettings, stem: str,
                 cancel: CancelToken | None = None) -> tuple[np.ndarray, int, list[str]]:
    p = settings.post
    notes: list[str] = []
    out = data
    # Lossless outputs are only kept from clipping; lossy encoders need ~1 dB for inter-sample peaks.
    ceiling = p.ceiling_db if p.ceiling_db is not None else (-1.0 if settings.export.format in LOSSY else -0.1)
    if p.dereverb and stem in ("vocals", "speech", "mix"):
        if is_available("dereverb"):
            dev = runtime.device()
            try:
                res = get_backend("dereverb").separate(out, sr, None, cancel)
            except Exception as exc:
                if dev == "cpu" or not runtime.is_oom(exc):
                    raise
                runtime.models.drop_device(dev)
                with runtime.cpu_only():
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
    if settings.workflow == "restore":
        vinfo = _video_for(source, settings)
        if vinfo is not None:
            _run_video(source, vinfo, settings, result, progress, cancel, index)
            result.seconds = time.time() - t0
            log.info("job done: %s -> %d file(s) in %.1fs", source.name,
                     sum(1 for o in result.outputs if o.path), result.seconds)
            return result
    with TempWorkspace("job") as ws:
        if progress:
            progress(0.0, "loading")
        audio = load_checked(source, ws.dir)
        cancel.check()
        stems, model, notes = separate(audio, settings, scaled(progress, 0.02, 0.85), cancel)
        result.model, result.notes = model, notes

        wanted = settings.stems or list(stems)
        if settings.workflow == "tools":
            wanted = ["mix"]
        elif settings.workflow == "restore":
            wanted = ["restored"]
        elif settings.workflow == "speech":
            wanted = list(dict.fromkeys(SPEECH_NAMES.get(s, s) for s in wanted))
        out_dir = resolve_output_dir(settings, source)
        for i, stem in enumerate(wanted):
            cancel.check()
            if stem not in stems:
                result.notes.append(f"Stem '{stem}' is not produced by {model}.")
                continue
            data = stems[stem]
            check = cleanup.check_stem(data, audio.data, audio.sr) if settings.workflow not in ("tools", "restore") \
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


def _video_for(source: Path, settings: JobSettings):
    """The video facts when this restore job has a picture to work on, else None (sound only).
    A missing or broken ffmpeg, or "picture only" on a file without a picture, is a clear JobError."""
    from . import video

    r = settings.restore
    if source.suffix.lower() not in video.VIDEO_EXT:
        if r.target == "video":
            raise JobError("novideo", f"This file has no picture to upscale: {source.name}")
        return None
    if not source.exists():
        raise JobError("missing", f"The file no longer exists: {source.name}")
    try:
        video.require_ffmpeg()
    except video.MediaError as exc:
        raise JobError(exc.code, str(exc)) from exc
    info = video.probe_video(source)
    if info is None:
        if r.target == "video":
            raise JobError("novideo", f"This file has no picture to upscale: {source.name}")
        return None
    return info


def _make_upscaler(plan, settings: JobSettings, notes: list[str]):
    """The AI upscaler for Maximum quality, or None (with a note saying why) for the classic chain."""
    from . import upscale

    st = upscale.status()
    if not st["ready"]:
        notes.append({"needs_pack": "Video: AI upscaling needs the Quality Pack; the classic HD filter was used.",
                      "needs_gpu": "Video: AI upscaling needs a graphics card; the classic HD filter was used."}[st["reason"]])
        return None
    try:
        return upscale.Upscaler(plan.out_w, plan.out_h, settings.restore.natural)
    except upscale.UpscaleUnavailable as exc:
        log.warning("%s", exc)
        notes.append("Video: the AI upscaling model could not be downloaded; the classic HD filter was used.")
    except Exception as exc:  # noqa: BLE001
        log.warning("AI upscaler unavailable: %s", exc)
        notes.append("Video: AI upscaling could not start here; the classic HD filter was used.")
    return None


def video_plan(info, settings: JobSettings, notes: list[str]):
    """Plan (and AI upscaler, if it runs) for a video: also used by the before/after frame preview."""
    from . import video

    r = settings.restore
    upscaler = None
    if settings.mode == "max":
        trial = video.make_plan(info, r.height, settings.mode, r.strength, r.natural, ai=True)
        upscaler = _make_upscaler(trial, settings, notes)
        if upscaler is not None:
            notes.extend(trial.notes)
            return trial, upscaler
    plan = video.make_plan(info, r.height, settings.mode, r.strength, r.natural, ai=False)
    notes.extend(plan.notes)
    return plan, None


def _run_video(source: Path, info, settings: JobSettings, result: JobResult, progress: Progress | None,
               cancel: CancelToken, index: int) -> None:
    from . import video

    r = settings.restore
    fix_sound = r.target in ("audio", "both") and info.has_audio
    fix_picture = r.target in ("video", "both")
    if r.target in ("audio", "both") and not info.has_audio:
        result.notes.append("Video: this video has no sound; only the picture was processed.")
        fix_picture = True
    out_dir = resolve_output_dir(settings, source)
    with TempWorkspace("restore") as ws:
        audio_path = None
        if fix_sound:
            if progress:
                progress(0.0, "loading")
            audio = load_checked(source, ws.dir)
            share = 0.25 if fix_picture else 0.85
            stems, _, notes = separate(audio, settings, scaled(progress, 0.02, share), cancel)
            result.notes.extend(notes)
            data, sr, post_notes = post_process(stems["restored"], audio.sr, settings, "restored", cancel)
            result.notes.extend(n for n in post_notes if n not in result.notes)
            from .audio import ExportSpec

            audio_path = save(audio.with_data(data, sr), ws.dir / "restored.wav", ExportSpec(format="wav", bit_depth="float"))
        cancel.check()
        stem = "hd" if fix_picture else "restored"
        name = naming.render(settings.naming, name=source.stem, stem=stem, mode=settings.mode, preset=settings.preset,
                             workflow=settings.workflow, format=r.video_format, sr=0, bits="h264", index=index)
        target = naming.unique_path(out_dir / (name + video.VIDEO_FORMATS[r.video_format]))
        try:
            if not fix_picture:
                # Sound only: copy the picture, put the restored sound in.
                if progress:
                    progress(0.9, "saving video")
                written = video.remux(source, audio_path, target, r.video_format, cancel)
                if written.suffix.lower() != video.VIDEO_FORMATS[r.video_format]:
                    result.notes.append("Video: this picture format cannot go into MP4; saved as MKV instead.")
            else:
                notes: list[str] = []
                plan, upscaler = video_plan(info, settings, notes)
                result.notes.extend(notes)
                vprog = scaled(progress, 0.27 if fix_sound else 0.02, 0.99)
                try:
                    written = video.encode(source, info, plan, target, mode=settings.mode, container=r.video_format,
                                           audio=audio_path, keep_audio=not fix_sound, upscaler=upscaler,
                                           progress=vprog, cancel=cancel)
                except Cancelled:
                    raise
                except video.MediaError:
                    raise
                except Exception as exc:
                    if upscaler is None or not runtime.is_oom(exc):
                        raise
                    # The card ran out of memory in the AI step: finish with the classic chain.
                    log.warning("AI upscaling ran out of GPU memory (%s); using the classic chain", exc)
                    del upscaler
                    runtime.free_gpu()
                    plan = video.make_plan(info, r.height, settings.mode, r.strength, r.natural, ai=False)
                    result.notes.append("Video: the graphics card ran out of memory for AI upscaling; "
                                        "the classic HD filter was used.")
                    written = video.encode(source, info, plan, target, mode=settings.mode, container=r.video_format,
                                           audio=audio_path, keep_audio=not fix_sound, upscaler=None,
                                           progress=vprog, cancel=cancel)
                result.notes.append(f"Video: {info.width}x{info.height} -> {plan.out_w}x{plan.out_h}"
                                    f"{' (AI)' if plan.ai else ''}.")
        except video.MediaError as exc:
            raise JobError(exc.code, str(exc)) from exc
        result.model = "restore"
        result.outputs.append(StemResult("video", str(written), {}))
        if progress:
            progress(1.0, "saved video")


def preview(source: str | Path, settings: JobSettings, start: float, end: float,
            cache_dir: Path, cancel: CancelToken | None = None) -> dict:
    """Separate only [start, end] for A/B listening. Files go to cache_dir (temp, owned by caller)."""
    source = Path(source).expanduser().resolve()
    full = load_checked(source, cache_dir)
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
