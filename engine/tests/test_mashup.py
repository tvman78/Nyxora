"""Mashup: tempo / key / bar analysis, the plan, stretching, a whole job, preview, estimate and server."""
from __future__ import annotations

import os
import tempfile

os.environ.setdefault("NYXORA_HOME", tempfile.mkdtemp(prefix="nyx-home-"))

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from nyxora import mashup, pipeline
from nyxora.audio import Audio
from nyxora.estimate import estimate
from nyxora.settings import JobSettings, MashupSpec

SR = 44100
H = {"x-nyxora-token": "t0k"}


def tone(f, n):
    t = np.arange(n) / SR
    env = np.minimum(1, t / 0.01) * np.exp(-t * 1.5)
    return sum(np.sin(2 * np.pi * f * h * t) / h for h in (1, 2, 3, 4)) * env


def song(bpm, tonic, mode, seconds=40.0, start=0.3, seed=0, voice=False):
    """Drums, one chord per bar and a melody; `voice` adds a centred sung-like line (separable)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = np.zeros((n, 2))
    beat = 60 / bpm
    root = 48 + tonic
    prog = [0, 7, 9, 5] if mode == "major" else [0, 8, 3, 10]
    third = {0: 4, 7: 4, 9: 3, 5: 4} if mode == "major" else {0: 3, 8: 4, 3: 4, 10: 4}
    scale = [0, 2, 4, 5, 7, 9, 11] if mode == "major" else [0, 2, 3, 5, 7, 8, 10]
    k, t = 0, start
    while t < seconds - beat:
        i = int(t * SR)
        pos = k % 4
        if pos in (0, 2):
            L = int(0.25 * SR)
            tt = np.arange(L) / SR
            kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 12) * (1 if pos == 0 else 0.7)
            x[i:i + L] += kick[: n - i, None]
        if pos in (1, 3):
            L = int(0.15 * SR)
            x[i:i + L] += (rng.standard_normal((L, 2)) * np.exp(-np.arange(L) / SR * 25)[:, None] * 0.35)[: n - i]
        if pos == 0:
            deg = prog[(k // 4) % 4]
            L = min(int(4 * beat * SR), n - i)
            for iv, pan in ((0, (1.0, 0.6)), (third[deg], (0.6, 1.0)), (7, (0.9, 0.7))):
                x[i:i + L] += 0.12 * tone(440 * 2 ** ((root + deg + iv - 69) / 12), L)[:, None] * pan
        m = root + 12 + scale[rng.integers(0, 7)]
        L = min(int(beat * SR), n - i)
        x[i:i + L] += 0.1 * tone(440 * 2 ** ((m - 69) / 12), L)[:, None] * (0.8, 1.0)
        if voice and pos == 0:
            L = min(int(2 * beat * SR), n - i)
            v = root + 24 + scale[rng.integers(0, 7)]
            tt = np.arange(L) / SR
            sung = np.sin(2 * np.pi * 440 * 2 ** ((v - 69) / 12) * tt * (1 + 0.003 * np.sin(2 * np.pi * 5 * tt)))
            x[i:i + L] += 0.25 * (sung * np.minimum(1, tt / 0.05) * np.minimum(1, (L / SR - tt) / 0.05))[:, None]
        k += 1
        t += beat
    x = x / np.max(np.abs(x)) * 0.8
    return x.astype(np.float32)


@pytest.fixture(scope="module")
def songs(tmp_path_factory):
    d = tmp_path_factory.mktemp("mash")
    a, b = d / "Vocal Song.wav", d / "Beat Song.wav"
    sf.write(a, song(100, 9, "minor", seconds=30, start=0.37, voice=True, seed=1), SR, subtype="PCM_16")
    sf.write(b, song(124, 0, "major", seconds=30, start=0.11, seed=2), SR, subtype="PCM_16")
    return a, b


def test_analysis_finds_tempo_key_and_bar_start():
    for bpm, tonic, mode, start in ((100, 9, "minor", 0.37), (128, 0, "major", 0.11), (87, 2, "major", 0.9),
                                    (172, 4, "minor", 0.2), (122.5, 10, "minor", 1.3)):
        a = mashup.analyze_audio(Audio(song(bpm, tonic, mode, seconds=45, start=start), SR))
        assert abs(a.bpm - bpm) < 0.3, (bpm, a.bpm)
        bar = 4 * 60 / bpm
        err = ((a.first_downbeat - start) / bar) % 1
        assert min(err, 1 - err) * bar < 0.02, (bpm, a.first_downbeat, start)
        rel = lambda t, m: (t + 3) % 12 if m == "minor" else t  # noqa: E731 - relative keys share the notes
        assert rel(a.tonic, a.mode) == rel(tonic, mode), (bpm, a.key_name)
        assert a.beat_confidence > 0.9


def test_silence_or_too_short_is_refused():
    with pytest.raises(mashup.MashupError):
        mashup.analyze_audio(Audio(np.zeros((10 * SR, 2), np.float32), SR))
    with pytest.raises(mashup.MashupError):
        mashup.analyze_audio(Audio(song(120, 0, "major", seconds=2), SR))


def A(bpm, tonic, mode, first=0.0, downbeat=0):
    return mashup.Analysis(bpm, first, downbeat, tonic, mode, 0.1, 1.0, 60.0)


def test_plan_tempo_key_and_offset():
    a, b = A(100, 9, "minor", first=0.37), A(125, 0, "major", first=0.11)
    p = mashup.make_plan(a, b, MashupSpec())
    assert p.vocal_stretch == pytest.approx(100 / 125) and p.beat_stretch == 1.0
    assert p.semitones == 0 and p.key_matched           # A minor and C major use the same notes
    assert p.out_bpm == pytest.approx(125)
    # the vocals' first bar start lands on a bar start of the beat
    bars = (0.37 * p.vocal_stretch + p.offset - 0.11) / p.bar_s
    assert bars == pytest.approx(round(bars), abs=1e-6)
    assert p.offset >= 0
    p = mashup.make_plan(a, b, MashupSpec(tempo="vocals"))
    assert p.vocal_stretch == 1.0 and p.beat_stretch == pytest.approx(125 / 100) and p.out_bpm == pytest.approx(100)
    p = mashup.make_plan(a, b, MashupSpec(tempo="middle"))
    assert p.out_bpm == pytest.approx((100 * 125) ** 0.5)
    # double time: 70 BPM vocals on a 140 BPM beat are not stretched at all
    assert mashup.make_plan(A(70, 0, "major"), A(140, 0, "major"), MashupSpec()).vocal_stretch == pytest.approx(1.0)
    # keys: D major -> F major is +3; E -> C is -4 (the short way); manual wins; off keeps the pitch
    assert mashup.make_plan(A(120, 2, "major"), A(120, 5, "major"), MashupSpec()).semitones == 3
    assert mashup.make_plan(A(120, 4, "major"), A(120, 0, "major"), MashupSpec()).semitones == -4
    assert mashup.make_plan(A(120, 4, "major"), A(120, 0, "major"), MashupSpec(semitones=2)).semitones == 2
    assert mashup.make_plan(A(120, 4, "major"), A(120, 0, "major"), MashupSpec(key=False)).semitones == 0
    p0 = mashup.make_plan(a, b, MashupSpec())
    assert mashup.make_plan(a, b, MashupSpec(offset_beats=2)).offset == pytest.approx(p0.offset + 2 * p0.beat_s)


def test_render_puts_vocal_bars_on_the_beat_bars():
    """Clicks on the vocal song's bar starts must land on the beat song's bar starts after stretching."""
    a, b = A(100, 9, "minor", first=0.37), A(124, 0, "major", first=0.11)
    plan = mashup.make_plan(a, b, MashupSpec())

    def clicks(an, seconds):
        x = np.zeros((int(seconds * SR), 2), np.float32)
        t = an.first_downbeat
        while t < seconds - 0.1:
            x[int(t * SR):int(t * SR) + 64] = 0.9
            t += 4 * an.beat_s
        return x

    voc = clicks(a, 30.0)
    out, _ = mashup.render(voc, np.zeros((int(30 * SR), 2), np.float32), SR, plan, MashupSpec(duck=0))
    env = np.abs(out[:, 0])
    loud = np.nonzero(env > 0.3 * env.max())[0]
    peaks = [loud[0] / SR] + [s / SR for p, s in zip(loud, loud[1:]) if s - p > SR // 2]
    assert len(peaks) >= 8
    bar = 4 * b.beat_s
    errs = [abs(((p - b.first_downbeat) / bar + 0.5) % 1 - 0.5) * bar for p in peaks]
    assert max(errs) < 0.015, errs        # within 15 ms of a bar start of the beat


def test_stretch_keeps_length_and_moves_pitch():
    t = np.arange(4 * SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 440 * t))[:, None].repeat(2, 1).astype(np.float32)
    y = mashup.stretch(x, SR, 1.25, 3)
    assert len(y) == int(round(len(x) * 1.25))
    spec = np.abs(np.fft.rfft(y[SR:3 * SR, 0]))
    f = np.argmax(spec) * SR / (2 * SR)
    assert f == pytest.approx(440 * 2 ** 0.25, rel=0.01)
    # FFmpeg builds without Rubber Band: atempo + resampling gives the same length and pitch
    mashup.has_rubberband.cache_clear()
    monkey = pytest.MonkeyPatch()
    monkey.setattr(mashup, "has_rubberband", lambda: False)
    try:
        y = mashup.stretch(x, SR, 0.8, -2)
    finally:
        monkey.undo()
    assert len(y) == int(round(len(x) * 0.8))
    spec = np.abs(np.fft.rfft(y[SR // 2:SR // 2 + 2 * SR, 0]))
    assert np.argmax(spec) * SR / (2 * SR) == pytest.approx(440 * 2 ** (-2 / 12), rel=0.01)


def test_settings_validate():
    s = JobSettings.from_dict({"workflow": "mashup", "mashup": {"beat": "x.wav", "tempo": "odd", "length": "?",
                                                                "semitones": 40, "offset_beats": -999,
                                                                "vocal_db": 99, "duck": 3, "junk": 1}})
    m = s.mashup
    assert (m.tempo, m.length, m.semitones, m.offset_beats, m.vocal_db, m.duck) == ("beat", "beat", 12, -64, 12.0, 1.0)
    assert JobSettings.from_dict({"mashup": {"semitones": "auto"}}).mashup.semitones is None
    assert "mashup" in JobSettings().to_dict()


def test_mashup_job(songs, tmp_path):
    a, b = songs
    s = JobSettings(workflow="mashup", model="builtin", output_dir=str(tmp_path),
                    mashup=MashupSpec(beat=str(b)))
    steps = []
    res = pipeline.run(a, s, progress=lambda f, m="": steps.append((f, m)))
    assert len(res.outputs) == 1 and res.outputs[0].stem == "mashup"
    out = res.outputs[0].path
    assert "Vocal Song x Beat Song" in os.path.basename(out)
    data, sr = sf.read(out, always_2d=True)
    assert sr == SR and abs(len(data) / sr - 30.0) < 0.2         # the beat's length
    assert np.max(np.abs(data)) <= 10 ** (-1 / 20) + 1e-3        # limited to -1 dBFS
    assert any("124" in n and "BPM" in n for n in res.notes)
    assert any("sped up" in n for n in res.notes)
    assert steps[-1][0] == 1.0
    # longer vocals: the beat is looped by whole bars until they finish
    s.mashup.length = "vocals"
    s.mashup.tempo = "vocals"                                    # the beat slows to 100 BPM: 30 s -> 37.2 s
    res = pipeline.run(a, s)
    data, sr = sf.read(res.outputs[0].path, always_2d=True)
    assert abs(len(data) / sr - 30 * 124 / 100) < 0.3


def test_mashup_job_errors(songs, tmp_path):
    a, b = songs
    with pytest.raises(pipeline.JobError) as e:
        pipeline.run(a, JobSettings(workflow="mashup", model="builtin", output_dir=str(tmp_path)))
    assert e.value.code == "mashup_beat"
    with pytest.raises(pipeline.JobError) as e:
        pipeline.run(a, JobSettings(workflow="mashup", model="builtin", mashup=MashupSpec(beat=str(a))))
    assert e.value.code == "mashup_same"
    silent = tmp_path / "silent.wav"
    sf.write(silent, np.zeros((8 * SR, 2), np.float32), SR)
    with pytest.raises(pipeline.JobError) as e:
        pipeline.run(a, JobSettings(workflow="mashup", model="builtin", mashup=MashupSpec(beat=str(silent))))
    assert e.value.code in ("empty", "mashup_rhythm")


def test_mashup_preview(songs, tmp_path):
    a, b = songs
    s = JobSettings(workflow="mashup", model="builtin", mashup=MashupSpec(beat=str(b)))
    p = pipeline.preview(a, s, 5.0, 15.0, tmp_path)
    assert set(p["files"]) == {"original", "mashup"} and p["plan"]["out_bpm"] == pytest.approx(124, abs=0.5)
    for f in p["files"].values():
        d, sr = sf.read(f, always_2d=True)
        assert abs(len(d) / sr - 10.0) < 0.05 and np.max(np.abs(d)) > 0.05


def test_estimate_counts_separation_and_mix():
    e = estimate(60.0, JobSettings(workflow="mashup", model="builtin"))
    assert [s["step"] for s in e["steps"]][-1] == "mashup" and e["seconds"] > 0


def test_server_plan_and_job(songs, tmp_path):
    from nyxora.server import create_app

    a, b = songs
    c = TestClient(create_app(token="t0k"), base_url="http://127.0.0.1")
    r = c.post("/api/mashup/plan", json={"vocals": str(a), "beat": str(b), "settings": {"workflow": "mashup"}},
               headers=H)
    assert r.status_code == 200, r.text
    j = r.json()
    assert abs(j["vocals"]["bpm"] - 100) < 0.3 and abs(j["beat"]["bpm"] - 124) < 0.3
    assert j["plan"]["vocal_speed"] == pytest.approx(24.0, abs=0.5)
    assert c.post("/api/mashup/plan", json={"vocals": str(a), "beat": "nope.wav"}, headers=H).status_code == 400
    assert "mashup" in c.get("/api/info", headers=H).json()["workflows"]
    body = {"sources": [str(a), str(b)], "settings": {"workflow": "mashup", "model": "builtin",
                                                       "output_dir": str(tmp_path), "mashup": {"beat": str(b)}}}
    r = c.post("/api/jobs", json=body, headers=H)
    assert r.status_code == 200 and len(r.json()["jobs"]) == 1
    assert r.json()["jobs"][0]["name"] == "Vocal Song.wav × Beat Song.wav"
    c.post(f"/api/jobs/{r.json()['jobs'][0]['id']}/cancel", headers=H)
    body["settings"]["mashup"]["beat"] = str(tmp_path / "missing.wav")
    assert c.post("/api/jobs", json=body, headers=H).status_code == 400
