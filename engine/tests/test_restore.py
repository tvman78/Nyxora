"""Sound restoration: repairs, settings, jobs (audio files and the sound of video files), estimate, server."""
from __future__ import annotations

import os
import tempfile

os.environ.setdefault("NYXORA_HOME", tempfile.mkdtemp(prefix="nyx-home-"))

import subprocess

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from nyxora import pipeline, restore
from nyxora.audio import ffmpeg_exe
from nyxora.estimate import estimate
from nyxora.settings import JobSettings

SR = 44100
H = {"x-nyxora-token": "t0k"}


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
    s = JobSettings.from_dict({"workflow": "restore", "restore": {"strength": 3, "natural": -1}})
    assert s.restore.strength == 1.0 and s.restore.natural == 0.0
    # settings saved by v0.3.0 (video options) still load: the old keys are ignored
    s = JobSettings.from_dict({"workflow": "restore", "restore": {"target": "both", "height": 1080, "video_format": "mp4"}})
    assert s.restore.strength == 0.6 and not hasattr(s.restore, "height")


def test_audio_file_restore_job(tmp_path, music):
    src = tmp_path / "old.wav"
    sf.write(src, music, SR, subtype="PCM_16")
    st = JobSettings.from_dict({"workflow": "restore", "output_dir": str(tmp_path / "out"), "export": {"format": "flac"}})
    res = pipeline.run(src, st)
    assert [o.stem for o in res.outputs] == ["restored"] and res.outputs[0].path.endswith("_restored.flac")


@pytest.mark.skipif(ffmpeg_exe() is None, reason="ffmpeg not available")
def test_sound_of_a_video_is_restored_as_audio(tmp_path):
    src = tmp_path / "clip.mp4"
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x120:r=25:d=2",
                    "-f", "lavfi", "-i", "sine=f=440:d=2", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(src)], check=True)
    st = JobSettings.from_dict({"workflow": "restore", "output_dir": str(tmp_path / "out")})
    res = pipeline.run(src, st)
    assert [o.stem for o in res.outputs] == ["restored"] and res.outputs[0].path.endswith("_restored.wav")
    assert abs(sf.info(res.outputs[0].path).duration - 2) < 0.15


def test_estimate_for_restore():
    bal = estimate(60, JobSettings.from_dict({"workflow": "restore", "mode": "balanced"}))
    assert bal["seconds"] > 0 and bal["steps"][0]["step"] == "restore"


def test_server_has_no_video_endpoints():
    from nyxora.server import create_app

    c = TestClient(create_app(token="t0k"), base_url="http://127.0.0.1")
    assert c.get("/api/restore/status", headers=H).status_code == 404
    r = c.post("/api/estimate", json={"durations": [2, 0, 3], "settings": {"workflow": "restore"}}, headers=H)
    assert r.status_code == 200 and len(r.json()["files"]) == 2