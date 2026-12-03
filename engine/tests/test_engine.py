import os
import tempfile
from pathlib import Path

os.environ.setdefault("NYXORA_HOME", tempfile.mkdtemp(prefix="nyx-home-"))

import numpy as np
import pytest
import soundfile as sf

from nyxora import naming, pipeline
from nyxora.audio import ExportSpec, load, save
from nyxora.dsp import cleanup, effects, level
from nyxora.jobs import JobQueue
from nyxora.separation.base import Cancelled, CancelToken, process_chunked
from nyxora.settings import JobSettings, preset

SR = 44100


def song(seconds=6.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    voice = 0.3 * np.sin(2 * np.pi * 440 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    guitar_l = 0.25 * np.sin(2 * np.pi * 196 * t)
    guitar_r = 0.25 * np.sin(2 * np.pi * 247 * t)
    return np.stack([voice + guitar_l, voice + guitar_r], axis=1).astype(np.float32)


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "Test Song.wav"
    sf.write(p, song(), SR, subtype="PCM_24")
    return p


def test_roundtrip_keeps_bit_depth_and_rate(wav, tmp_path):
    a = load(wav)
    assert a.subtype == "PCM_24" and a.sr == SR
    out = save(a, tmp_path / "copy", ExportSpec("flac"))
    info = sf.info(out)
    assert info.subtype == "PCM_24" and info.samplerate == SR
    b = load(out)
    assert np.max(np.abs(a.data - b.data)) < 1e-6  # lossless


def test_mp3_export(wav, tmp_path):
    out = save(load(wav), tmp_path / "x", ExportSpec("mp3"))
    assert out.suffix == ".mp3" and out.stat().st_size > 10000


def test_limiter_never_clips():
    x = song() * 4.0
    y = level.limiter(x, SR, -1.0)
    assert level.sample_peak(y) <= level.undb(-1.0) + 1e-6
    assert y.shape == x.shape


def test_lufs_normalize():
    y = level.normalize(song() * 0.1, SR, "lufs", -14.0)
    assert abs(level.integrated_lufs(y, SR) - (-14.0)) < 1.0
    assert level.sample_peak(y) <= level.undb(-1.0) + 1e-6


def test_bass_boost_raises_lows():
    t = np.arange(SR) / SR
    x = (0.1 * np.sin(2 * np.pi * 60 * t))[:, None].astype(np.float32)
    y = effects.bass_boost(x, SR, 6.0, 90.0)
    assert level.rms_db(y[SR // 2:]) > level.rms_db(x[SR // 2:]) + 3


def test_slowed_lengthens_and_reverb_tails():
    x = song(2.0)
    slow = effects.change_speed(x, SR, 0.8)
    assert abs(slow.shape[0] - x.shape[0] / 0.8) < 5
    wet = effects.reverb(x, SR, 0.3, 1.5)
    assert wet.shape[0] > x.shape[0] and level.sample_peak(wet) <= 1.0


def test_silence_tools_and_empty_stem():
    x = song(2.0)
    padded = np.concatenate([np.zeros((SR, 2), np.float32), x, np.zeros((2 * SR, 2), np.float32), x])
    assert cleanup.trim_silence(padded, SR).shape[0] < padded.shape[0]
    assert cleanup.remove_silence(padded, SR).shape[0] < padded.shape[0] - SR
    assert cleanup.check_stem(x * 1e-5, x, SR).empty
    assert not cleanup.check_stem(x * 0.5, x, SR).empty


def test_chunked_processing_is_seamless():
    x = song(5.0)
    out = process_chunked(x, SR, lambda c: {"same": c}, chunk_s=1.0, overlap_s=0.25)
    assert np.max(np.abs(out["same"] - x)) < 1e-5


def test_cancel_token():
    tok = CancelToken()
    tok.cancel()
    with pytest.raises(Cancelled):
        process_chunked(song(3.0), SR, lambda c: {"x": c}, chunk_s=1.0, cancel=tok)


def test_naming_template(tmp_path):
    assert naming.render("{name}_{stem}_{mode}.x", name="a/b:c", stem="vocals", mode="max") == "a_b_c_vocals_max.x"
    assert naming.validate("{name}_{nope}") == ["nope"]
    f = tmp_path / "x.wav"
    f.write_bytes(b"1")
    assert naming.unique_path(f).name == "x (2).wav"


def test_pipeline_vocals_builtin(wav, tmp_path):
    s = JobSettings.from_dict({"workflow": "vocals", "mode": "fast", "model": "builtin", "output_dir": str(tmp_path / "out"),
                               "naming": "{name}_{stem}_{mode}", "export": {"format": "flac"}})
    res = pipeline.run(wav, s)
    names = sorted(Path(o.path).name for o in res.outputs if o.path)
    assert res.model == "builtin"
    assert names == ["Test Song_instrumental_fast.flac", "Test Song_vocals_fast.flac"]
    assert sf.info(res.outputs[0].path).subtype == "PCM_24"


def test_pipeline_speech_accepts_default_stem_names(wav, tmp_path):
    s = JobSettings.from_dict({"workflow": "speech", "model": "builtin-speech", "output_dir": str(tmp_path)})
    res = pipeline.run(wav, s)
    assert sorted(o.stem for o in res.outputs) == ["background", "speech"]


def test_pipeline_tools_slowed_reverb(wav, tmp_path):
    s = preset("slowed-reverb", {"output_dir": str(tmp_path)})
    res = pipeline.run(wav, s)
    out = sf.read(res.outputs[0].path)[0]
    assert out.shape[0] > song().shape[0] / 0.85 - 10
    assert np.max(np.abs(out)) <= level.undb(-1.0) + 1e-3


def test_skip_empty_stem(tmp_path):
    p = tmp_path / "mono-sides.wav"
    t = np.arange(3 * SR) / SR
    # Pure hard-panned content: no centre signal -> builtin "vocals" should be empty.
    sig = np.stack([0.3 * np.sin(2 * np.pi * 300 * t), 0.3 * np.sin(2 * np.pi * 523 * t + 1)], 1)
    sf.write(p, sig.astype(np.float32), SR)
    res = pipeline.run(p, JobSettings.from_dict({"model": "builtin", "output_dir": str(tmp_path / "o")}))
    voc = next(o for o in res.outputs if o.stem == "vocals")
    assert voc.skipped and voc.path is None


def test_queue_runs_and_cancels(wav, tmp_path):
    q = JobQueue()
    events = []
    q.subscribe(events.append)
    q.pause()
    s = JobSettings.from_dict({"model": "builtin", "output_dir": str(tmp_path)})
    a, b = q.add(str(wav), s), q.add(str(wav), s)
    q.move(b.id, -1)
    assert q.list()[0]["id"] == b.id
    q.cancel(a.id)
    q.resume()
    assert q.wait_idle(60)
    states = {j["id"]: j["state"] for j in q.list()}
    assert states == {a.id: "cancelled", b.id: "done"}
    assert any(e["type"] == "updated" for e in events)
    q.shutdown()


def test_preview(wav, tmp_path):
    d = pipeline.preview(wav, JobSettings(model="builtin"), 1.0, 4.0, tmp_path)
    assert set(d["files"]) >= {"original", "vocals", "instrumental"}
    assert abs(sf.info(d["files"]["original"]).duration - 3.0) < 0.05


def test_lossless_export_does_not_touch_loud_peaks(tmp_path):
    p = tmp_path / "loud.wav"
    x = song(2.0)
    x = x / np.max(np.abs(x)) * 0.95  # -0.45 dBFS: loud master, but not clipping
    sf.write(p, x, SR, subtype="FLOAT")
    res = pipeline.run(p, JobSettings.from_dict({"workflow": "tools", "output_dir": str(tmp_path / "o")}))
    y = sf.read(res.outputs[0].path, dtype="float32")[0]
    assert np.max(np.abs(y - x)) < 1e-6