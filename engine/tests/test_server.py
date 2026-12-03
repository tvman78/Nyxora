import os
import tempfile

os.environ.setdefault("NYXORA_HOME", tempfile.mkdtemp(prefix="nyx-home-"))

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from nyxora.server import create_app


def client():
    app = create_app(token="t0k")
    return TestClient(app, base_url="http://127.0.0.1"), app


def test_auth_and_host_guard():
    c, _ = client()
    assert c.get("/api/health").status_code == 200
    assert c.get("/api/info").status_code == 401
    assert c.get("/api/info", headers={"x-nyxora-token": "t0k"}).status_code == 200
    evil = TestClient(c.app, base_url="http://evil.example")
    assert evil.get("/api/health").status_code == 403


def test_upload_job_and_preview(tmp_path):
    c, app = client()
    h = {"x-nyxora-token": "t0k"}
    p = tmp_path / "a.wav"
    t = np.arange(44100 * 3) / 44100
    sf.write(p, np.stack([np.sin(2 * np.pi * 220 * t)] * 2, 1).astype(np.float32) * 0.3, 44100)
    with p.open("rb") as fh:
        up = c.post("/api/upload", files={"file": ("a.wav", fh, "audio/wav")}, headers=h).json()
    r = c.post("/api/preview", json={"source": up["path"], "start": 0, "end": 2, "settings": {"model": "builtin"}}, headers=h).json()
    assert "original" in r["urls"]
    assert c.get(r["urls"]["vocals"], headers=h).status_code == 200
    j = c.post("/api/jobs", json={"sources": [up["path"]], "preset": "bass-boost",
                                  "settings": {"output_dir": str(tmp_path / "o")}}, headers=h).json()
    assert j["jobs"][0]["state"] == "queued"
    assert app.state.queue.wait_idle(60)
    jobs = c.get("/api/jobs", headers=h).json()["jobs"]
    assert jobs[0]["state"] == "done", jobs[0]
    assert "Nyxora engine" in c.get("/api/logs", headers=h).text
    app.state.queue.shutdown()
