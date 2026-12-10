"""Restore & HD upscale: audio repair, video HD chain, muxing, errors, pause/cancel, estimate, server."""
from __future__ import annotations

import os
import tempfile

os.environ.setdefault("NYXORA_HOME", tempfile.mkdtemp(prefix="nyx-home-"))

import subprocess
import threading
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from nyxora import pipeline, restore, upscale, video
from nyxora.estimate import estimate
from nyxora.separation.base import Cancelled, CancelToken
from nyxora.settings import JobSettings

SR = 44100
H = {"x-nyxora-token": "t0k"}
needs_ffmpeg = pytest.mark.skipif(not video.capabilities()["ok"], reason="ffmpeg not available")


@pytest.fixture(scope="module")
def music():
    rng = np.random.default_rng(1)
    t = np.arange(8 * SR) / SR
    x = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 330 * t) \
        + 0.1 * np.sin(2 * np.pi * 1760 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t))
    for k in range(16):  # drum-like hits: must not be taken for clicks
        s, n = int(k * 0.5 * SR), int(0.08 * SR)
        x[s:s + n] += 0.4 * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.01 * SR))
    return np.stack([x, 0.9 * x], axis=1).astype(np.float32)


def snr(ref, x):
    return 10 * np.log10(np.sum(ref ** 2) / max(np.sum((ref - x) ** 2), 1e-20))


def test_clean_sound_is_left_alone(music):
    out, rep = restore.restore_audio(music, SR, 0.8, 0.5)
    assert snr(music, out) > 30
    assert rep.notes() == ["Restore: no damage found; the sound was left as it was."]


def test_clicks_hum_noise_are_repaired(music):
    rng = np.random.default_rng(2)
    clicky = music.copy()
    clicky[rng.integers(SR, len(music) - SR, 120)] = 0.8
    out, rep = restore.restore_audio(clicky, SR, 0.6, 0.5)
    assert rep.clicks >= 90 and snr(music, out) > snr(music, clicky) + 6
    t = np.arange(len(music)) / SR
    hummy = music + (0.03 * np.sin(2 * np.pi * 60 * t) + 0.015 * np.sin(2 * np.pi * 180 * t))[:, None].astype(np.float32)
    out, rep = restore.restore_audio(hummy, SR, 0.6, 0.5)
    assert rep.hum == 60 and snr(music, out) > snr(music, hummy) + 6
    noisy = music + 0.01 * rng.standard_normal(music.shape).astype(np.float32)
    out, rep = restore.restore_audio(noisy, SR, 0.8, 0.3)
    assert rep.noise_db > 0
    hiss_in = np.std(noisy[: SR // 4] - music[: SR // 4])
    assert snr(music, out) > snr(music, noisy)
    assert hiss_in > 0


def test_lowpassed_and_clipped(music):
    from scipy.signal import butter, sosfiltfilt

    low = sosfiltfilt(butter(16, 11000, fs=SR, output="sos"),
                      music + np.stack([0.05 * np.sin(2 * np.pi * 5000 * np.arange(len(music)) / SR)] * 2, 1), axis=0)
    out, rep = restore.restore_audio(low.astype(np.float32), SR, 0.7, 0.3)
    assert 10500 <= rep.air_hz <= 12000
    clipped = (np.clip(music * 1.6, -0.5, 0.5) / 1.6).astype(np.float32)
    out, rep = restore.restore_audio(clipped, SR, 0.8, 0.5)
    assert rep.clipped > 0


def test_strength_zero_changes_nothing_audible(music):
    rng = np.random.default_rng(3)
    clicky = music.copy()
    clicky[rng.integers(SR, len(music) - SR, 50)] = 0.8
    out, rep = restore.restore_audio(clicky, SR, 0.0, 0.5)
    assert snr(clicky, out) > 30


def test_settings_validate_restore():
    s = JobSettings.from_dict({"workflow": "restore", "restore": {"height": 1000, "strength": 3, "video_format": "avi"}})
    assert s.restore.height == 1080 and s.restore.strength == 1.0 and s.restore.video_format == "mp4"
    with pytest.raises(ValueError):
        JobSettings.from_dict({"workflow": "restore", "restore": {"target": "nope"}})


def test_audio_file_restore_job(tmp_path, music):
    src = tmp_path / "old.wav"
    sf.write(src, music, SR, subtype="PCM_16")
    st = JobSettings.from_dict({"workflow": "restore", "output_dir": str(tmp_path / "out"), "export": {"format": "flac"}})
    res = pipeline.run(src, st)
    assert [o.stem for o in res.outputs] == ["restored"] and res.outputs[0].path.endswith("_restored.flac")
    st = JobSettings.from_dict({"workflow": "restore", "restore": {"target": "video"}})
    with pytest.raises(pipeline.JobError) as e:
        pipeline.run(src, st)
    assert e.value.code == "novideo"


# ---------------------------------------------------------------- video
def make_video(path, size="160x120", seconds=2, audio=True):
    exe = video.capabilities()["exe"]
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
           f"testsrc2=s={size}:r=25:d={seconds},noise=alls=20:allf=t"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=f=440:d={seconds}", "-c:a", "aac", "-shortest"]
    subprocess.run(cmd + ["-c:v", "libx264", "-crf", "30", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    if not video.capabilities()["ok"]:
        pytest.skip("ffmpeg not available")
    d = tmp_path_factory.mktemp("vid")
    return make_video(d / "low.mp4"), make_video(d / "mute.mkv", audio=False), d


@needs_ffmpeg
def test_probe_video(clip):
    v = video.probe_video(clip[0])
    assert (v.width, v.height, v.fps, v.has_audio) == (160, 120, "25", True) and abs(v.duration - 2) < 0.1
    assert video.probe_video(clip[1]).has_audio is False


@needs_ffmpeg
@pytest.mark.parametrize("target", ["both", "video", "audio"])
def test_video_jobs(clip, target):
    src, _, d = clip
    st = JobSettings.from_dict({"workflow": "restore", "mode": "fast", "output_dir": str(d / target),
                                "restore": {"target": target, "height": 720, "video_format": "mp4"}})
    res = pipeline.run(src, st)
    out = video.probe_video(res.outputs[0].path)
    assert res.outputs[0].stem == "video" and out.has_audio and abs(out.duration - 2) < 0.15
    assert (out.width, out.height) == ((160, 120) if target == "audio" else (960, 720))
    assert not list((d / target).glob("*.part*"))


@needs_ffmpeg
def test_video_without_sound_and_mkv(clip):
    _, mute, d = clip
    st = JobSettings.from_dict({"workflow": "restore", "mode": "balanced", "output_dir": str(d / "mute"),
                                "restore": {"target": "both", "height": 720, "video_format": "mkv"}})
    res = pipeline.run(mute, st)
    assert res.outputs[0].path.endswith(".mkv") and any("no sound" in n for n in res.notes)
    assert video.probe_video(res.outputs[0].path).height == 720


@needs_ffmpeg
def test_cancel_and_pause_video(clip, tmp_path):
    src = make_video(tmp_path / "long.mp4", size="320x240", seconds=8)
    info = video.probe_video(src)
    plan = video.make_plan(info, 1080, "balanced", 0.6, 0.5, ai=False)
    tok, seen = CancelToken(), []
    target = tmp_path / "o.mp4"

    def prog(f, m):
        seen.append(f)
        if f > 0.2 and not tok.paused and len(seen) < 1000:
            tok.pause()
            threading.Timer(1.5, tok.cancel).start()

    t0 = time.time()
    with pytest.raises(Cancelled):
        video.encode(src, info, plan, target, mode="balanced", container="mp4", audio=None, keep_audio=True,
                     progress=prog, cancel=tok)
    assert time.time() - t0 >= 1.4                  # it held while paused
    assert not target.exists() and not list(tmp_path.glob("*.part*"))


def test_missing_ffmpeg_is_a_clear_error(tmp_path, monkeypatch):
    src = tmp_path / "x.mp4"
    src.write_bytes(b"\0" * 100)
    monkeypatch.setattr(video, "capabilities", lambda: {"ok": False, "error": "ffmpeg_missing", "exe": None,
                                                         "version": "", "filters": [], "encoders": []})
    with pytest.raises(pipeline.JobError) as e:
        pipeline.run(src, JobSettings.from_dict({"workflow": "restore"}))
    assert e.value.code == "ffmpeg_missing" and "Reinstall" in str(e.value)


def test_ai_unavailable_falls_back_with_note(monkeypatch):
    monkeypatch.setattr(upscale, "status", lambda: {"ready": False, "reason": "needs_gpu", "model": False})
    info = video.VideoInfo(320, 240, "25", 25.0, 2.0, "h264", 320, True, "aac")
    notes = []
    plan, up = pipeline.video_plan(info, JobSettings.from_dict({"workflow": "restore", "mode": "max"}), notes)
    assert up is None and not plan.ai and any("graphics card" in n for n in notes)


def test_ai_network_and_tiling():
    torch = pytest.importorskip("torch")
    net = upscale.build_net()
    assert sum(1 for _ in net.parameters()) == 101   # matches the official weights layout
    torch.manual_seed(0)
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.02)
    net.eval()
    up = upscale.Upscaler.__new__(upscale.Upscaler)
    up.torch, up.net, up.half = torch, net, False
    x = torch.rand(1, 3, 40, 52)
    with torch.inference_mode():
        whole = net(x)
        up.TILE, up.PAD = 16, 8
        tiled = up._run(x)
    assert tiled.shape == whole.shape == (1, 3, 160, 208)
    assert torch.allclose(tiled, whole, atol=1e-4)


def test_estimate_for_video():
    v = {"width": 640, "height": 360, "fps": 30, "has_audio": True, "display_width": 640}
    fast = estimate(60, JobSettings.from_dict({"workflow": "restore", "mode": "fast"}), v)["seconds"]
    bal = estimate(60, JobSettings.from_dict({"workflow": "restore", "mode": "balanced"}), v)["seconds"]
    uhd = estimate(60, JobSettings.from_dict({"workflow": "restore", "mode": "balanced", "restore": {"height": 2160}}), v)["seconds"]
    snd = estimate(60, JobSettings.from_dict({"workflow": "restore", "restore": {"target": "audio"}}), v)["seconds"]
    assert snd < fast < bal < uhd


@needs_ffmpeg
def test_server_probe_status_and_still(clip):
    from nyxora.server import create_app

    c = TestClient(create_app(token="t0k"), base_url="http://127.0.0.1")
    r = c.post("/api/probe", json={"source": str(clip[1])}, headers=H)
    assert r.status_code == 200 and r.json()["no_audio"] and r.json()["video"]["width"] == 160
    st = c.get("/api/restore/status", headers=H).json()
    assert st["ffmpeg"]["ok"] and st["encoder"]
    r = c.post("/api/restore/still", json={"source": str(clip[0]), "at": 1.0,
                                           "settings": {"workflow": "restore", "mode": "balanced"}}, headers=H)
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["width"], body["height"]) == (1440, 1080)
    for u in body["urls"].values():
        img = c.get(u, headers=H)
        assert img.status_code == 200 and img.content[:4] == b"\x89PNG"
    r = c.post("/api/estimate", json={"durations": [2, 0, 3], "videos": [body and {"width": 160, "height": 120, "fps": 25},
                                                                          None, None],
                                      "settings": {"workflow": "restore"}}, headers=H)
    assert r.status_code == 200 and len(r.json()["files"]) == 2
