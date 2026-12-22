"""Job settings, quality modes and one-click presets."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any

from .audio import FORMATS, ExportSpec

WORKFLOWS = ("vocals", "speech", "stems", "tools", "restore", "mashup")
MODES = ("fast", "balanced", "max")


@dataclass
class RestoreSpec:
    """Sound restoration (workflow "restore"). Maximum quality adds the Quality Pack models."""
    strength: float = 0.6             # repair intensity 0..1
    natural: float = 0.5              # natural texture protection 0..1


@dataclass
class MashupSpec:
    """Mashup (workflow "mashup"): the job's file gives the vocals, `beat` the music they are put on."""
    beat: str = ""                    # path of the song whose instrumental is used
    tempo: str = "beat"               # beat (vocals follow the beat) | vocals (beat follows) | middle
    key: bool = True                  # shift the vocals into the beat's key
    semitones: int | None = None      # manual vocal pitch shift; None = automatic
    offset_beats: int = 0             # move the vocals later (+) or earlier (-) by whole beats
    vocal_db: float = 0.0             # vocal level against the beat
    duck: float = 0.5                 # make room for the vocals in the beat's mid range 0..1
    length: str = "beat"              # beat (the beat's length) | vocals (loop the beat until the vocals end)


@dataclass
class PostProcess:
    """Optional cleanup / creative steps. Applied to every exported stem (or the whole file in "tools")."""
    dereverb: bool = False            # neural de-reverb / de-echo (Quality Pack)
    denoise: float = 0.0              # 0 = off, 0..1 spectral noise reduction strength
    residual_cleanup: bool = False    # second pass that removes vocal leftovers from the instrumental
    refine: bool = False              # deep refine: gated second pass + mixture-consistent re-masking
    vocal_dry: float = 0.0            # vocal character: 0 = natural (as separated) .. 1 = dry studio
    texture: float = 0.0              # instrumental texture protection: 0 = off .. 1 = full
    trim_silence: bool = False
    remove_silence: bool = False
    bass_db: float = 0.0              # bass boost amount
    bass_freq: float = 90.0
    speed: float = 1.0                # <1 slowed, >1 sped up
    keep_pitch: bool = False
    reverb_mix: float = 0.0           # 0 = off
    reverb_decay: float = 2.6
    normalize: str = "off"            # off | peak | lufs
    normalize_target: float = -14.0
    ceiling_db: float | None = None   # clipping guard ceiling; None = auto (-0.1 lossless, -1.0 lossy)


@dataclass
class JobSettings:
    workflow: str = "vocals"
    mode: str = "balanced"
    model: str | None = None          # explicit model id overrides the mode's choice
    stems: list[str] = field(default_factory=lambda: ["vocals", "instrumental"])
    post: PostProcess = field(default_factory=PostProcess)
    export: ExportSpec = field(default_factory=ExportSpec)
    naming: str = "{name}_{stem}"
    output_dir: str | None = None
    skip_empty: bool = True
    preset: str = "custom"
    restore: RestoreSpec = field(default_factory=RestoreSpec)
    mashup: MashupSpec = field(default_factory=MashupSpec)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "JobSettings":
        data = copy.deepcopy(data or {})
        post = PostProcess(**{k: v for k, v in (data.pop("post", None) or {}).items()
                              if k in PostProcess.__dataclass_fields__})
        export = ExportSpec(**{k: v for k, v in (data.pop("export", None) or {}).items()
                               if k in ExportSpec.__dataclass_fields__})
        restore = RestoreSpec(**{k: v for k, v in (data.pop("restore", None) or {}).items()
                                 if k in RestoreSpec.__dataclass_fields__})
        mashup = MashupSpec(**{k: v for k, v in (data.pop("mashup", None) or {}).items()
                               if k in MashupSpec.__dataclass_fields__})
        s = cls(post=post, export=export, restore=restore, mashup=mashup,
                **{k: v for k, v in data.items() if k in cls.__dataclass_fields__
                   and k not in ("post", "export", "restore", "mashup")})
        r = s.restore
        r.strength = min(max(float(r.strength), 0.0), 1.0)
        r.natural = min(max(float(r.natural), 0.0), 1.0)
        m = s.mashup
        m.beat = str(m.beat or "")
        m.tempo = m.tempo if m.tempo in ("beat", "vocals", "middle") else "beat"
        m.length = m.length if m.length in ("beat", "vocals") else "beat"
        m.key = bool(m.key)
        m.semitones = None if m.semitones in (None, "", "auto") else min(max(int(m.semitones), -12), 12)
        m.offset_beats = min(max(int(m.offset_beats), -64), 64)
        m.vocal_db = min(max(float(m.vocal_db), -12.0), 12.0)
        m.duck = min(max(float(m.duck), 0.0), 1.0)
        if s.workflow not in WORKFLOWS:
            raise ValueError(f"workflow must be one of {WORKFLOWS}")
        if s.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if s.export.format not in FORMATS:
            raise ValueError(f"unsupported export format {s.export.format}")
        s.post.speed = min(max(float(s.post.speed), 0.25), 4.0)
        s.post.denoise = min(max(float(s.post.denoise), 0.0), 1.0)
        s.post.reverb_mix = min(max(float(s.post.reverb_mix), 0.0), 1.0)
        s.post.bass_db = min(max(float(s.post.bass_db), -12.0), 18.0)
        s.post.vocal_dry = min(max(float(s.post.vocal_dry), 0.0), 1.0)
        s.post.texture = min(max(float(s.post.texture), 0.0), 1.0)
        s.post.refine = bool(s.post.refine)
        if s.post.ceiling_db is not None:
            s.post.ceiling_db = min(float(s.post.ceiling_db), -0.1)
        return s


PRESETS: dict[str, dict] = {
    "clean-vocals": {
        "label": "Clean Vocals",
        "settings": {"workflow": "vocals", "mode": "max", "stems": ["vocals"],
                     "post": {"dereverb": True, "denoise": 0.2, "normalize": "peak", "normalize_target": -1.0}},
    },
    "pure-instrumental": {
        "label": "Pure Instrumental",
        "settings": {"workflow": "vocals", "mode": "max", "stems": ["instrumental"],
                     "post": {"residual_cleanup": True}},
    },
    "podcast-clarity": {
        "label": "Podcast Speech Clarity",
        "settings": {"workflow": "speech", "mode": "balanced", "stems": ["speech"],
                     "post": {"dereverb": True, "denoise": 0.6, "remove_silence": True,
                              "normalize": "lufs", "normalize_target": -16.0}},
    },
    "quick-preview": {
        "label": "Quick Preview",
        "settings": {"workflow": "vocals", "mode": "fast", "stems": ["vocals", "instrumental"]},
    },
    "all-stems": {
        "label": "All Stems",
        "settings": {"workflow": "stems", "mode": "max",
                     "stems": ["vocals", "drums", "bass", "guitar", "piano", "other"]},
    },
    "slowed-reverb": {
        "label": "Slowed + Reverb",
        "settings": {"workflow": "tools", "stems": ["mix"],
                     "post": {"speed": 0.85, "reverb_mix": 0.3, "reverb_decay": 3.2, "normalize": "peak",
                              "normalize_target": -1.0}},
    },
    "bass-boost": {
        "label": "Bass Boost",
        "settings": {"workflow": "tools", "stems": ["mix"], "post": {"bass_db": 6.0, "bass_freq": 90.0}},
    },
    "nightcore": {
        "label": "Speed Up",
        "settings": {"workflow": "tools", "stems": ["mix"], "post": {"speed": 1.25}},
    },
}


def preset(name: str, overrides: dict | None = None) -> JobSettings:
    if name not in PRESETS:
        raise KeyError(f"unknown preset: {name}")
    data = copy.deepcopy(PRESETS[name]["settings"])
    data["preset"] = name
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(data.get(k), dict):
            data[k].update(v)
        else:
            data[k] = v
    return JobSettings.from_dict(data)
