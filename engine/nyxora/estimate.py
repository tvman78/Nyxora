"""Processing-time estimate for a job, before it starts.

The estimate follows the same steps the pipeline will run (separation model, ensemble, refine pass,
de-reverb, DSP) and uses the speed measured on this machine for each model and device once it has
run; until then a per-model default for GPU or CPU is used. It is a guide, not a promise.
"""
from __future__ import annotations

from .settings import JobSettings

# Seconds of processing per second of audio (defaults until this machine has measured its own).
DEFAULT_SPEED = {
    "cuda": {"htdemucs": 0.15, "htdemucs_ft": 1.0, "htdemucs_6s": 0.25, "mdx-kim2": 0.12,
             "melband-roformer": 0.6, "bs-roformer": 0.7, "karaoke": 0.6, "dereverb": 0.2, "denoise": 0.2},
    "mps": {"htdemucs": 0.3, "htdemucs_ft": 2.0, "htdemucs_6s": 0.5, "mdx-kim2": 0.25,
            "melband-roformer": 1.2, "bs-roformer": 1.4, "karaoke": 1.2, "dereverb": 0.4, "denoise": 0.4},
    "cpu": {"htdemucs": 1.2, "htdemucs_ft": 9.0, "htdemucs_6s": 2.0, "mdx-kim2": 0.8,
            "melband-roformer": 6.0, "bs-roformer": 7.0, "karaoke": 6.0, "dereverb": 1.2, "denoise": 1.2},
}
LOAD_S = {"cuda": 6.0, "mps": 6.0, "cpu": 4.0}  # first load of a model (it then stays in memory)
DSP_SPEED = 0.04          # refine / texture / vocal character DSP, per second of audio
POST_SPEED = 0.02         # effects and cleanup per exported stem
FIXED_S = 1.5             # decode + write


def _key(model_id: str) -> str:
    from .separation.registry import MODELS

    _, kwargs, _ = MODELS[model_id]
    return kwargs.get("model_file") or kwargs.get("model") or model_id


def speed_factor(model: str, device: str) -> float:
    """model: a model id or its file/model name. Measured value when there is one, else the default."""
    from .separation.neural import measured_speeds

    from .separation.registry import MODELS

    key = _key(model) if model in MODELS else model
    measured = measured_speeds().get(f"{key}@{device}")
    if measured:
        return float(measured)
    model_id = model if model in MODELS else next((k for k in MODELS if _key(k) == model), model)
    table = DEFAULT_SPEED.get(device, DEFAULT_SPEED["cpu"])
    return table.get(model_id, 1.0 if device != "cpu" else 8.0)


def _loaded(model_id: str, device: str) -> bool:
    from .separation import runtime

    backend = "demucs:" if model_id.startswith("htdemucs") else "uvr:"
    return (backend + _key(model_id), device) in runtime.models._items


# Restore & HD: seconds per frame of a 1920x1080 output (scaled by the output size).
RESTORE_DSP = 0.12                                             # sound repair, per second of audio
VIDEO_FILTER = {"fast": 0.008, "balanced": 0.02, "max": 0.15}  # classic chain (max = NL-means)
VIDEO_X264 = {"fast": 0.008, "balanced": 0.025, "max": 0.05}
VIDEO_HW_ENC = 0.003                                           # NVENC / Quick Sync / AMF
AI_PER_MPIX = {"cuda": 1.3, "mps": 2.5}                        # AI upscaler, per input megapixel (GTX 1050 Ti: 1.3)


def _restore_estimate(duration_s: float, settings: JobSettings, video: dict | None, device: str,
                      model_pass, steps: list[dict]) -> None:
    from .separation.registry import is_available

    r = settings.restore
    has_audio = video.get("has_audio", True) if video else True
    if r.target in ("audio", "both") and has_audio:
        steps.append({"step": "restore", "model": "", "seconds": round(duration_s * RESTORE_DSP, 1)})
        if settings.mode == "max" and is_available("denoise"):
            model_pass("restore_denoise", "denoise")
    if not video:
        return
    if r.target == "audio" and has_audio:
        steps.append({"step": "video_copy", "model": "", "seconds": round(2 + duration_s * 0.01, 1)})
        return
    from . import upscale, video as vid

    w, h, fps = int(video.get("display_width") or video.get("width") or 640), int(video.get("height") or 360), \
        float(video.get("fps") or 25)
    out_h = max(r.height, h)
    out_w = w * out_h / max(h, 1)
    px = out_w * out_h / (1920 * 1080)
    frames = duration_s * fps
    ai = settings.mode == "max" and upscale.status()["ready"]
    if ai:
        in_h = min(h, out_h / 2) if h * 4 > out_h * 2 else h
        per = AI_PER_MPIX.get(device, 8.0) * (w * in_h / max(h, 1)) * in_h / 1e6
    else:
        per = VIDEO_FILTER[settings.mode] * px
    enc = VIDEO_HW_ENC * px if vid.capabilities()["ok"] and vid.hardware_encoder() else VIDEO_X264[settings.mode] * px
    steps.append({"step": "video", "model": "ai" if ai else "", "seconds": round(frames * (per + enc), 1)})


def estimate(duration_s: float, settings: JobSettings, video: dict | None = None) -> dict:
    """Seconds for one file of the given duration, with the steps that make it up.
    video: the picture facts (width, height, fps, has_audio) of a video file for the restore workflow."""
    from .pipeline import SPEECH_NAMES, choose_model, ensemble_partner, refine_partner
    from .separation import runtime
    from .separation.registry import is_available

    device = runtime.device()
    steps: list[dict] = []
    loaded: set[str] = set()
    if settings.workflow == "restore":
        def restore_pass(step: str, model_id: str) -> None:
            s = duration_s * speed_factor(model_id, device) + (0 if _loaded(model_id, device) else LOAD_S.get(device, 4.0))
            steps.append({"step": step, "model": model_id, "seconds": round(s, 1)})
        _restore_estimate(duration_s, settings, video, device, restore_pass, steps)
        steps.append({"step": "export", "model": "", "seconds": round(FIXED_S + duration_s * POST_SPEED, 1)})
        return {"seconds": round(sum(s["seconds"] for s in steps), 1), "device": device, "steps": steps}

    def model_pass(step: str, model_id: str) -> None:
        s = duration_s * speed_factor(model_id, device)
        if model_id not in loaded and not _loaded(model_id, device):
            s += LOAD_S.get(device, 4.0)
        loaded.add(model_id)
        steps.append({"step": step, "model": model_id, "seconds": round(s, 1)})

    p = settings.post
    stems = list(settings.stems or [])
    if settings.workflow != "tools":
        model_id, _ = choose_model(settings)
        neural = not model_id.startswith("builtin")
        if neural:
            model_pass("separate", model_id)
        else:
            steps.append({"step": "separate", "model": model_id, "seconds": round(duration_s * 0.05, 1)})
        partner = ensemble_partner(settings, model_id)
        if partner:
            model_pass("ensemble", partner)
        pair = settings.workflow in ("vocals", "speech")
        second = refine_partner(model_id) if (pair and p.refine) else None
        if pair and neural and second:
            model_pass("refine", second)
            steps.append({"step": "dsp", "model": "", "seconds": round(duration_s * DSP_SPEED, 1)})
        elif pair and neural and p.residual_cleanup:
            model_pass("refine", model_id)
        if pair and p.texture > 0:
            steps.append({"step": "dsp", "model": "", "seconds": round(duration_s * DSP_SPEED, 1)})
        vocal_out = any(s in ("vocals", "speech") for s in stems) or not stems
        if pair and p.vocal_dry > 0 and vocal_out:
            if is_available("dereverb"):
                model_pass("vocal_character", "dereverb")
            else:
                steps.append({"step": "vocal_character", "model": "", "seconds": round(duration_s * DSP_SPEED, 1)})
        if p.dereverb and is_available("dereverb"):
            wanted = [SPEECH_NAMES.get(s, s) for s in stems] if settings.workflow == "speech" else stems
            for _ in [s for s in wanted if s in ("vocals", "speech")]:
                model_pass("dereverb", "dereverb")
    elif p.dereverb and is_available("dereverb"):
        model_pass("dereverb", "dereverb")
    n_out = max(1, len(stems)) if settings.workflow != "tools" else 1
    steps.append({"step": "export", "model": "", "seconds": round(FIXED_S + duration_s * POST_SPEED * n_out, 1)})
    total = sum(s["seconds"] for s in steps)
    return {"seconds": round(total, 1), "device": device, "steps": steps}


def estimate_files(durations: list[float], settings: JobSettings, videos: list | None = None) -> dict:
    """Total for several files: the model load is only counted for the first one.
    videos: per file, the picture facts of a video file or None."""
    if not durations:
        return {"seconds": 0.0, "device": None, "files": []}
    videos = list(videos or []) + [None] * len(durations)
    first = estimate(durations[0], settings, videos[0])
    files = [first["seconds"]]
    if len(durations) > 1:
        load = sum(LOAD_S.get(first["device"], 4.0) for s in first["steps"]
                   if s["model"] and s["model"] != "ai" and not _loaded(s["model"], first["device"]))
        for d, v in zip(durations[1:], videos[1:]):
            files.append(round(max(estimate(d, settings, v)["seconds"] - load, 0.5), 1))
    return {"seconds": round(sum(files), 1), "device": first["device"], "files": files, "steps": first["steps"]}
