"""Refine layers, in-job pause/cancel, time estimate and clear errors for bad input."""
from __future__ import annotations

import os
import tempfile

os.environ.setdefault("NYXORA_HOME", tempfile.mkdtemp(prefix="nyx-home-"))

import threading
import time

import numpy as np
import pytest
import soundfile as sf

from nyxora import pipeline, refine
from nyxora.estimate import estimate, estimate_files
from nyxora.jobs import JobQueue
from nyxora.separation.base import Cancelled, CancelToken
from nyxora.settings import JobSettings

SR = 44100


def tone(freq, seconds, amp=0.3, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def stereo(x):
    return np.stack([x, x], axis=1)


def band_rms(x, sr, f0, width=30.0):
    spec = np.abs(np.fft.rfft(x.mean(axis=1)))
    f = np.fft.rfftfreq(x.shape[0], 1 / sr)
    return float(np.sqrt((spec[(f > f0 - width) & (f < f0 + width)] ** 2).sum()))


@pytest.fixture
def song():
    """8 s: a steady 1 kHz 'synth' throughout, a 440 Hz 'voice' only in the second half."""
    n = 8 * SR
    synth = tone(1000, 8, 0.2)
    voice = tone(440, 8, 0.3)
    voice[: n // 2] = 0
    return stereo(synth + voice), stereo(voice), stereo(synth)


def test_deep_refine_sums_to_mix_and_keeps_instruments_outside_voice(song):
    mix, voc, inst = song
    # A second pass that wrongly calls part of the synth "voice" everywhere, plus real leftover voice.
    residue = 0.5 * inst + 0.1 * voc
    v, i = refine.deep_refine(mix, 0.9 * voc, inst + 0.1 * voc, SR, residue)
    assert v.shape == mix.shape and i.shape == mix.shape
    assert np.isfinite(v).all() and np.isfinite(i).all()
    assert np.max(np.abs(v + i - mix)) < 1e-4  # vocals + instrumental == mix
    first = slice(SR // 2, 3 * SR)  # no voice here: the synth must stay in the instrumental
    assert band_rms(i[first], SR, 1000) > 0.9 * band_rms(inst[first], SR, 1000)
    second = slice(5 * SR, 7 * SR)  # voice here: the instrumental gets cleaner than its input
    assert band_rms(i[second], SR, 440) < 0.5 * band_rms(0.1 * voc[second], SR, 440)


def test_deep_refine_without_residue(song):
    mix, voc, inst = song
    v, i = refine.deep_refine(mix, voc + 0.05 * inst, inst - 0.05 * inst + 0.05 * inst, SR, None)
    assert np.max(np.abs(v + i - mix)) < 1e-4


def test_protect_texture_moves_sub_bass_and_keeps_sum(song):
    mix, voc, inst = song
    sub = stereo(tone(28, 8, 0.2))  # deep sub-bass (below the 30-60 Hz crossover)
    mix2 = mix + sub
    v, i = refine.protect_texture(mix2, voc + sub, inst, SR, 1.0)  # the model put the sub in the vocal
    assert np.isfinite(v).all() and np.isfinite(i).all()
    assert band_rms(v, SR, 28, 6) < 0.2 * band_rms(sub, SR, 28, 6)
    assert band_rms(i, SR, 28, 6) > 0.8 * band_rms(sub, SR, 28, 6)
    assert np.max(np.abs(v + i - mix2)) < 1e-4
    # A low male voice at 90 Hz must stay in the vocal.
    low_voice = stereo(tone(90, 8, 0.2))
    v2, _ = refine.protect_texture(mix + low_voice, voc + low_voice, inst, SR, 1.0)
    assert band_rms(v2, SR, 90, 8) > 0.9 * band_rms(low_voice, SR, 90, 8)


def test_protect_texture_restores_dulled_band():
    rng = np.random.default_rng(1)
    n = 6 * SR
    hats = rng.standard_normal((n, 2)).astype(np.float32) * 0.05
    from scipy.signal import butter, sosfilt

    hats = sosfilt(butter(4, 6000, "high", fs=SR, output="sos"), hats, axis=0).astype(np.float32)
    body = stereo(tone(200, 6, 0.2))
    mix = hats + body
    dull = body + 0.5 * hats  # the model lost half of the highs (-6 dB) and there is no voice at all
    v, i = refine.protect_texture(mix, np.zeros_like(mix), dull, SR, 1.0)
    hi = lambda x: float(np.sqrt(np.mean(sosfilt(butter(4, 6000, "high", fs=SR, output="sos"), x, axis=0) ** 2)))
    assert hi(i) > 1.25 * hi(dull)       # brought back up...
    assert hi(i) < 1.0 * hi(mix) + 1e-6  # ...but never above the original (limited to +3 dB)


def test_vocal_character_dries_reverb():
    rng = np.random.default_rng(0)
    n = 6 * SR
    dry = np.zeros(n, np.float32)
    for s in range(0, n - SR, SR):
        dry[s:s + 4410] = tone(300, 0.1, 0.5)
    ir = (rng.standard_normal(int(1.2 * SR)) * np.exp(-np.arange(int(1.2 * SR)) / (0.25 * SR))).astype(np.float32) * 0.05
    ir[0] = 1.0
    from scipy.signal import fftconvolve

    wet = stereo(fftconvolve(dry, ir)[:n].astype(np.float32))
    assert refine.vocal_character(wet, SR, 0.0) is wet  # natural = unchanged
    out = refine.vocal_character(wet, SR, 1.0)
    tail = np.concatenate([np.arange(s + 8000, s + 40000) for s in range(0, n - SR, SR)])
    head = np.concatenate([np.arange(s + 500, s + 4000) for s in range(0, n - SR, SR)])
    ratio = lambda x: np.sqrt(np.mean(x[tail] ** 2)) / np.sqrt(np.mean(x[head] ** 2))
    assert ratio(out) < 0.7 * ratio(wet)  # clearly less reverb tail relative to the direct sound (DSP fallback)
    half = refine.vocal_character(wet, SR, 0.5)
    assert ratio(out) < ratio(half) < ratio(wet)


def test_cancel_token_pause_resume_and_cancel_while_paused():
    tok = CancelToken()
    tok.pause()
    passed = threading.Event()
    th = threading.Thread(target=lambda: (tok.check(), passed.set()), daemon=True)
    th.start()
    time.sleep(0.4)
    assert not passed.is_set()  # held while paused
    tok.resume()
    th.join(2)
    assert passed.is_set()
    tok.pause()
    errors = []
    th = threading.Thread(target=lambda: errors.append(pytest.raises(Cancelled, tok.check)), daemon=True)
    th.start()
    time.sleep(0.3)
    tok.cancel()  # a paused job must still be cancellable
    th.join(2)
    assert errors


def test_interruptible_hooks_cancel_inside_a_library_call():
    from types import SimpleNamespace

    from nyxora.separation import runtime

    calls = []
    holder = SimpleNamespace(model_run=lambda x: calls.append(x) or x)
    tok = CancelToken()
    with runtime.interruptible(holder, "model_run", tok):
        assert holder.model_run(1) == 1
        tok.cancel()
        with pytest.raises(Cancelled):
            holder.model_run(2)
    assert calls == [1] and holder.model_run(3) == 3  # wrapper removed afterwards

    torch = pytest.importorskip("torch")
    net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU())
    tok = CancelToken()
    owner = SimpleNamespace(model=net)
    with runtime.interruptible(owner, "model", tok):
        net(torch.zeros(1, 4))
        tok.cancel()
        with pytest.raises(Cancelled):
            net(torch.zeros(1, 4))
    net(torch.zeros(1, 4))  # hooks removed afterwards


def test_oom_detection():
    from nyxora.separation import runtime

    assert runtime.is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert runtime.is_oom(RuntimeError("[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : BFCArena::AllocateRawInternal Failed to allocate memory"))
    assert not runtime.is_oom(ValueError("bad shape"))


def test_queue_pause_holds_running_job():
    steps = []

    def runner(source, settings, progress=None, cancel=None, index=1):
        for k in range(30):
            cancel.check()
            steps.append(k)
            time.sleep(0.05)
        return {"ok": True}

    q = JobQueue(runner=runner)
    job = q.add("nothing.wav", JobSettings())
    while not steps:
        time.sleep(0.01)
    q.pause()
    time.sleep(0.2)
    held = len(steps)
    time.sleep(0.5)
    assert len(steps) == held and job.state == "running" and job.to_dict()["paused"]
    q.resume()
    assert q.wait_idle(10)
    assert job.state == "done" and len(steps) == 30
    q.shutdown()


def test_estimate_grows_with_work():
    base = JobSettings.from_dict({"workflow": "vocals", "mode": "fast"})
    more = JobSettings.from_dict({"workflow": "vocals", "mode": "max", "post": {"refine": True, "texture": 0.5, "vocal_dry": 0.5}})
    e1, e2 = estimate(180, base), estimate(180, more)
    assert e1["seconds"] > 0 and e2["seconds"] > e1["seconds"]
    assert e1["device"] in ("cuda", "mps", "cpu")
    assert estimate(360, base)["seconds"] > e1["seconds"]
    multi = estimate_files([180, 180], base)
    assert len(multi["files"]) == 2 and multi["seconds"] <= 2 * e1["seconds"] + 1e-6
    tools = estimate(180, JobSettings.from_dict({"workflow": "tools"}))
    assert tools["seconds"] < e1["seconds"]


def test_settings_clamp_new_fields():
    s = JobSettings.from_dict({"post": {"vocal_dry": 3, "texture": -1, "refine": 1}})
    assert s.post.vocal_dry == 1.0 and s.post.texture == 0.0 and s.post.refine is True
    assert JobSettings().post.refine is False and JobSettings().post.vocal_dry == 0 and JobSettings().post.texture == 0


@pytest.mark.parametrize("make,code", [
    (lambda p: None, "missing"),
    (lambda p: p.write_bytes(b""), "empty"),
    (lambda p: p.write_bytes(b"this is not audio at all" * 100), "unreadable"),
])
def test_bad_input_gives_clear_error(tmp_path, make, code):
    src = tmp_path / "song.wav"
    make(src)
    with pytest.raises(pipeline.JobError) as err:
        pipeline.run(src, JobSettings.from_dict({"model": "builtin"}))
    assert err.value.code == code and "song.wav" in str(err.value)


def test_queue_reports_error_code(tmp_path):
    q = JobQueue()
    job = q.add(str(tmp_path / "gone.wav"), JobSettings.from_dict({"model": "builtin"}))
    assert q.wait_idle(20)
    d = job.to_dict()
    assert d["state"] == "failed" and d["error_code"] == "missing"
    q.shutdown()


def test_failing_extra_pass_does_not_fail_the_job(tmp_path, monkeypatch):
    # The partner model of deep refine runs out of RAM ("bad allocation" from ONNX Runtime on the CPU):
    # the job must still deliver the main separation and say what was skipped.
    class Main:
        def separate(self, data, sr, progress=None, cancel=None):
            v = data * 0.5
            return {"vocals": v, "instrumental": data - v}

    class Broken:
        def separate(self, *a, **k):
            raise RuntimeError("[ONNXRuntimeError] : 1 : FAIL : bad allocation")

    monkeypatch.setattr(pipeline, "choose_model", lambda s: ("fake-main", []))
    monkeypatch.setattr(pipeline, "refine_partner", lambda m: "fake-partner")
    monkeypatch.setattr(pipeline, "get_backend", lambda m: Main() if m == "fake-main" else Broken())
    monkeypatch.setattr(pipeline, "is_available", lambda m: False)
    src = tmp_path / "mix.wav"
    sf.write(src, stereo(tone(440, 3)), SR, subtype="PCM_24")
    settings = JobSettings.from_dict({"workflow": "vocals", "stems": ["vocals", "instrumental"],
                                      "output_dir": str(tmp_path / "out"), "post": {"refine": True}})
    res = pipeline.run(src, settings)
    notes = " ".join(res.notes)
    assert "Skipped: deep refine" in notes and "Deep refine:" not in notes
    assert len([o for o in res.outputs if o.path]) == 2


def test_pipeline_with_all_refine_layers_on_builtin(tmp_path, monkeypatch):
    # Offline: use the DSP vocal-character path instead of downloading the de-reverb model.
    real = pipeline.is_available
    monkeypatch.setattr(pipeline, "is_available", lambda m: False if m == "dereverb" else real(m))
    mix =np.stack([tone(440, 5) + tone(1000, 5, 0.1), tone(440, 5) + tone(1500, 5, 0.1)], axis=1)
    src = tmp_path / "mix.wav"
    sf.write(src, mix, SR, subtype="PCM_24")
    settings = JobSettings.from_dict({"model": "builtin", "workflow": "vocals", "stems": ["vocals", "instrumental"],
                                      "output_dir": str(tmp_path / "out"),
                                      "post": {"refine": True, "texture": 0.7, "vocal_dry": 0.6}})
    res = pipeline.run(src, settings)
    notes = " ".join(res.notes)
    assert "Deep refine" in notes and "texture" in notes and "Vocal character" in notes
    written = [o for o in res.outputs if o.path]
    assert len(written) == 2
    for o in written:
        data, sr = sf.read(o.path)
        assert sr == SR and data.shape[0] == mix.shape[0] and np.isfinite(data).all()
