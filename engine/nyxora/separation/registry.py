"""Model catalog and backend lookup. Edit MODELS to add or swap models without touching code."""
from __future__ import annotations

from .base import Separator
from .builtin import BuiltinSeparator
from .neural import DemucsSeparator, UVRSeparator

# id -> (backend, constructor kwargs, human description)
MODELS: dict[str, tuple[str, dict, str]] = {
    "builtin": ("builtin", {}, "Built-in centre extraction (offline, instant, preview quality)"),
    "builtin-speech": ("builtin", {"speech": True}, "Built-in speech-band extraction (preview quality)"),
    "htdemucs": ("demucs", {"model": "htdemucs"}, "Demucs v4, 4 stems, fast"),
    "htdemucs_ft": ("demucs", {"model": "htdemucs_ft", "shifts": 2}, "Demucs v4 fine-tuned, 4 stems"),
    "htdemucs_6s": ("demucs", {"model": "htdemucs_6s", "shifts": 1}, "Demucs v4, 6 stems (guitar, piano)"),
    "bs-roformer": ("uvr", {"model_file": "model_bs_roformer_ep_317_sdr_12.9755.ckpt"},
                    "BS-RoFormer vocals/instrumental (top quality)"),
    "melband-roformer": ("uvr", {"model_file": "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"},
                         "MelBand RoFormer vocals/instrumental"),
    "mdx-kim2": ("uvr", {"model_file": "Kim_Vocal_2.onnx"}, "MDX-Net Kim Vocal 2 (fast, light)"),
    "karaoke": ("uvr", {"model_file": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
                        "stems": ("vocals", "instrumental")}, "Lead vs backing vocals"),
    "dereverb": ("uvr", {"model_file": "UVR-DeEcho-DeReverb.pth", "stems": ("dry", "reverb")},
                 "Remove reverb and echo from vocals or speech"),
    "denoise": ("uvr", {"model_file": "UVR-DeNoise.pth", "stems": ("dry", "noise")},
                "Neural noise removal"),
}


def get_backend(model_id: str) -> Separator:
    if model_id not in MODELS:
        raise KeyError(f"unknown model: {model_id}")
    backend, kwargs, _ = MODELS[model_id]
    cls = {"builtin": BuiltinSeparator, "demucs": DemucsSeparator, "uvr": UVRSeparator}[backend]
    return cls(**kwargs)


def is_available(model_id: str) -> bool:
    backend = MODELS[model_id][0]
    return {"builtin": BuiltinSeparator, "demucs": DemucsSeparator, "uvr": UVRSeparator}[backend].available()


def available_backends() -> list[dict]:
    return [{"id": k, "backend": v[0], "description": v[2], "available": is_available(k)}
            for k, v in MODELS.items()]


def first_available(*model_ids: str) -> str:
    for m in model_ids:
        if is_available(m):
            return m
    return "builtin"
