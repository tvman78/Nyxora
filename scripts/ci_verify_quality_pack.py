"""CI check: install the Quality Pack with the app's own installer, then run real separations.

Run with the bundled runtime: build/runtime/bin/python3 scripts/ci_verify_quality_pack.py
Uses a throw-away NYXORA_HOME so nothing outside the workspace is touched.
"""
import os
import sys
import tempfile
import time

os.environ["NYXORA_HOME"] = tempfile.mkdtemp(prefix="nyx-ci-")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from nyxora import pipeline, qualitypack  # noqa: E402
from nyxora.settings import JobSettings  # noqa: E402


def main() -> int:
    t0 = time.time()
    print("index/target:", qualitypack.torch_index(), flush=True)
    qualitypack._install()
    st = qualitypack.status()
    print("quality pack:", st, f"({time.time() - t0:.0f}s)", flush=True)
    if not st["installed"]:
        return 1

    import torch

    print("torch", torch.__version__, "mps available:", torch.backends.mps.is_available(), flush=True)
    from nyxora.hardware import detect

    detect.cache_clear()
    print("best device:", detect().best, flush=True)

    sr = 44100
    t = np.arange(sr * 12) / sr
    voice = 0.3 * np.sin(2 * np.pi * 440 * t) * (np.sin(2 * np.pi * 0.7 * t) > 0)
    mix = np.stack([voice + 0.2 * np.sin(2 * np.pi * 110 * t), voice + 0.2 * np.sin(2 * np.pi * 165 * t)], 1)
    src = os.path.join(os.environ["NYXORA_HOME"], "clip.wav")
    sf.write(src, mix.astype(np.float32), sr, subtype="PCM_24")

    failures = 0
    models = ("htdemucs",) if st["scope"] == "demucs" else ("htdemucs", "mdx-kim2")
    for model in models:
        t1 = time.time()
        try:
            res = pipeline.run(src, JobSettings.from_dict({
                "model": model, "output_dir": os.path.join(os.environ["NYXORA_HOME"], "out", model),
                "export": {"format": "flac"}}))
            files = [o.path for o in res.outputs if o.path]
            ok = res.model == model and files and all(os.path.getsize(f) > 1000 for f in files)
            print(f"{model}: {'OK' if ok else 'FAILED'} {time.time() - t1:.0f}s files={len(files)} notes={res.notes}",
                  flush=True)
            failures += 0 if ok else 1
        except Exception as exc:  # report and keep going so every model is checked
            print(f"{model}: FAILED {type(exc).__name__}: {exc}", flush=True)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
