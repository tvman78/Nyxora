"""Audio editor: cut, keep, volume, fades, normalize, join, preview/save through the server."""
from __future__ import annotations

import os
import tempfile

os.environ.setdefault("NYXORA_HOME", tempfile.mkdtemp(prefix="nyx-home-"))

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from nyxora import editor
from nyxora.server import create_app

SR = 44100
H = {"x-nyxora-token": "t0k"}


def write(path, data, sr=SR, subtype="PCM_24"):
    sf.write(str(path), data, sr, subtype=subtype)
    return str(path)


@pytest.fixture
def files(tmp_path):
    t = np.arange(4 * SR) / SR
    ramp = np.stack([np.linspace(-0.5, 0.5, 4 * SR), np.linspace(0.5, -0.5, 4 * SR)], axis=1).astype(np.float32)
    mono = (0.3 * np.sin(2 * np.pi * 440 * np.arange(2 * 48000) / 48000)).astype(np.float32)[:, None]
    return {"a": write(tmp_path / "a.wav", ramp), "mono48": write(tmp_path / "m.wav", mono, 48000),
            "ramp": ramp, "dir": tmp_path, "t": t}


def proj(*clips, **kw):
    return {"clips": [dict(zip(("source", "start", "end", "gain_db"), c)) for c in clips], **kw}


def test_single_clip_is_bit_exact(files):
    out = editor.render(proj((files["a"], 0, 4, 0)))
    assert out.sr == SR and out.subtype == "PCM_24"
    assert np.allclose(out.data, files["ramp"], atol=1e-6)  # untouched when nothing is edited


def test_cut_as_two_clips(files):
    # "Delete 1 s - 2 s" is two clips: 0-1 and 2-4.
    out = editor.render(proj((files["a"], 0, 1, 0), (files["a"], 2, 4, 0)))
    assert out.frames == 3 * SR
    r = files["ramp"]
    assert np.allclose(out.data[1000:SR - 1000], r[1000:SR - 1000], atol=1e-6)
    assert np.allclose(out.data[SR + 1000:-1000], r[2 * SR + 1000:-1000], atol=1e-6)
    # micro-fade at the join: no step at the cut point
    jump = np.abs(np.diff(out.data[SR - 200:SR + 200], axis=0)).max()
    assert jump < 0.01


def test_gain_fades_normalize(files):
    out = editor.render(proj((files["a"], 0, 4, -6.0)))
    assert np.allclose(out.data[SR], files["ramp"][SR] * 10 ** (-6 / 20), atol=1e-5)
    out = editor.render(proj((files["a"], 0, 4, 0), fade_in=1.0, fade_out=1.0))
    assert abs(out.data[0]).max() < 1e-6 and abs(out.data[-1]).max() < 1e-6
    assert np.allclose(out.data[2 * SR], files["ramp"][2 * SR], atol=1e-6)  # middle untouched
    out = editor.render(proj((files["a"], 0, 4, -12.0), normalize=True))
    assert abs(20 * np.log10(np.abs(out.data).max()) - -1.0) < 0.05


def test_boost_never_clips(files):
    out = editor.render(proj((files["a"], 0, 4, 24.0)))
    assert np.abs(out.data).max() <= 10 ** (-0.1 / 20) + 1e-6


def test_join_mixed_rate_and_channels(files):
    out = editor.render(proj((files["a"], 0, 4, 0), (files["mono48"], 0, 2, 0)))
    assert out.sr == SR and out.channels == 2
    assert abs(out.frames - 6 * SR) <= 2
    tail = out.data[-SR:]
    assert np.allclose(tail[:, 0], tail[:, 1])  # mono joined to stereo sits in the centre


def test_bad_projects(files):
    with pytest.raises(editor.EditError):
        editor.render({"clips": []})
    with pytest.raises(editor.EditError):
        editor.render(proj((str(files["dir"] / "missing.wav"), 0, 1, 0)))
    bad = files["dir"] / "bad.wav"
    bad.write_bytes(os.urandom(3000))
    with pytest.raises(editor.EditError):
        editor.render(proj((str(bad), 0, 1, 0)))


def test_peaks_outline(files):
    p = editor.peaks(files["ramp"], 100)
    assert len(p) == 2 and len(p[0]) == 100
    assert all(lo <= hi for lo, hi in zip(*p))


def test_server_preview_and_save(files):
    app = create_app(token="t0k")
    c = TestClient(app, base_url="http://127.0.0.1")
    project = proj((files["a"], 0, 1, 0), (files["a"], 3, 4, 3.0), fade_out=0.5)
    r = c.post("/api/edit/preview", json={"project": project}, headers=H)
    assert r.status_code == 200, r.text
    body = r.json()
    assert abs(body["duration"] - 2.0) < 1e-3 and len(body["peaks"][0]) > 100
    wav = c.get(body["url"], headers=H)
    assert wav.status_code == 200 and wav.content[:4] == b"RIFF"
    settings = {"export": {"format": "flac", "bit_depth": "source"}, "output_dir": str(files["dir"] / "out")}
    r = c.post("/api/edit/save", json={"project": project, "settings": settings}, headers=H)
    assert r.status_code == 200, r.text
    saved = r.json()["path"]
    assert saved.endswith(".flac") and "edit" in os.path.basename(saved)
    info = sf.info(saved)
    assert info.subtype == "PCM_24" and abs(info.duration - 2.0) < 1e-3
    # a clear 400, not a crash, for a missing source
    r = c.post("/api/edit/preview", json={"project": proj((str(files["dir"] / "x.wav"), 0, 1, 0))}, headers=H)
    assert r.status_code == 400
