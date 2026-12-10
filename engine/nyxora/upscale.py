"""AI video upscaling (Maximum quality): Real-ESRGAN "general x4 v3" (SRVGGNetCompact), BSD-3-Clause,
by Xintao Wang et al. https://github.com/xinntao/Real-ESRGAN

The network is defined here (about 30 lines), so no extra library is needed: it runs on the PyTorch of
the Quality Pack. The 4.9 MB weights are downloaded once from the official release and checked
against a fixed SHA-256. Needs a GPU to be practical; without one the classic HD filter is used.
"""
from __future__ import annotations

import hashlib
import threading
import urllib.request
from pathlib import Path

import numpy as np

from .config import paths
from .logs import get

log = get("upscale")

MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
MODEL_SHA256 = "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"
MODEL_FILE = "realesr-general-x4v3.pth"
SCALE = 4
_lock = threading.Lock()


class UpscaleUnavailable(RuntimeError):
    """The AI upscaler cannot run here; `reason` is a short code for the UI."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def model_path() -> Path:
    return paths.models / "upscale" / MODEL_FILE


def model_ready() -> bool:
    p = model_path()
    return p.is_file() and p.stat().st_size > 1_000_000


def status() -> dict:
    """Can the AI upscaler run on this computer, and if not, why."""
    from .separation import runtime

    try:
        import torch  # noqa: F401
    except Exception:
        return {"ready": False, "reason": "needs_pack", "model": model_ready()}
    dev = runtime.device()
    if dev == "cpu":
        return {"ready": False, "reason": "needs_gpu", "model": model_ready()}
    return {"ready": True, "reason": "", "device": dev, "model": model_ready()}


def ensure_model() -> Path:
    """Download the weights once (verified). Raises UpscaleUnavailable("download", ...) on failure."""
    p = model_path()
    with _lock:
        if model_ready():
            return p
        p.parent.mkdir(parents=True, exist_ok=True)
        part = p.with_suffix(".part")
        try:
            req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Nyxora"})
            h = hashlib.sha256()
            with urllib.request.urlopen(req, timeout=60) as res, part.open("wb") as fh:
                while chunk := res.read(1 << 16):
                    h.update(chunk)
                    fh.write(chunk)
            if h.hexdigest() != MODEL_SHA256:
                raise ValueError("checksum mismatch")
            part.replace(p)
            log.info("upscale model installed: %s", p)
        except Exception as exc:
            part.unlink(missing_ok=True)
            raise UpscaleUnavailable("download", f"The AI upscaling model could not be downloaded: {exc}") from exc
    return p


def build_net():
    import torch
    from torch import nn

    class SRVGGNetCompact(nn.Module):
        def __init__(self, feat: int = 64, convs: int = 32, scale: int = SCALE) -> None:
            super().__init__()
            self.scale = scale
            body = [nn.Conv2d(3, feat, 3, 1, 1), nn.PReLU(num_parameters=feat)]
            for _ in range(convs):
                body += [nn.Conv2d(feat, feat, 3, 1, 1), nn.PReLU(num_parameters=feat)]
            body.append(nn.Conv2d(feat, 3 * scale * scale, 3, 1, 1))
            self.body = nn.ModuleList(body)
            self.up = nn.PixelShuffle(scale)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out = x
            for layer in self.body:
                out = layer(out)
            return self.up(out) + nn.functional.interpolate(x, scale_factor=self.scale, mode="nearest")

    return SRVGGNetCompact()


class Upscaler:
    """Frame in (H, W, 3) uint8 RGB -> frame out at exactly (out_h, out_w)."""

    TILE = 384     # input tile edge; keeps 4 GB cards safe at any size
    PAD = 12

    def __init__(self, out_w: int, out_h: int, natural: float = 0.5, device: str | None = None,
                 weights: Path | None = None) -> None:
        import torch

        from .separation import runtime

        self.torch = torch
        self.device = device or runtime.device()
        net = build_net()
        state = torch.load(str(weights or ensure_model()), map_location="cpu", weights_only=True)
        net.load_state_dict(state.get("params", state))
        net.eval().to(self.device)
        # FP16 only where it is fast (Volta and newer); Pascal cards run FP16 far slower than FP32.
        self.half = self.device == "cuda" and torch.cuda.get_device_capability()[0] >= 7
        self.net = net.half() if self.half else net
        self.out_w, self.out_h = out_w, out_h
        self.natural = float(np.clip(natural, 0.0, 1.0))

    def _run(self, x):
        torch = self.torch
        _, _, h, w = x.shape
        if h * w <= self.TILE * self.TILE * 1.6:
            return self.net(x)
        out = torch.empty((1, 3, h * SCALE, w * SCALE), dtype=x.dtype, device=x.device)
        t, p = self.TILE, self.PAD
        for y0 in range(0, h, t):
            for x0 in range(0, w, t):
                y1, x1 = min(y0 + t, h), min(x0 + t, w)
                ya, xa, yb, xb = max(y0 - p, 0), max(x0 - p, 0), min(y1 + p, h), min(x1 + p, w)
                tile = self.net(x[:, :, ya:yb, xa:xb])
                oy, ox = (y0 - ya) * SCALE, (x0 - xa) * SCALE
                out[:, :, y0 * SCALE:y1 * SCALE, x0 * SCALE:x1 * SCALE] = \
                    tile[:, :, oy:oy + (y1 - y0) * SCALE, ox:ox + (x1 - x0) * SCALE]
        return out

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        torch = self.torch
        F = torch.nn.functional
        with torch.inference_mode():
            x = torch.from_numpy(frame).to(self.device).permute(2, 0, 1)[None].float().div_(255.0)
            if self.half:
                x = x.half()
            y = self._run(x).float()
            y = F.interpolate(y, size=(self.out_h, self.out_w), mode="bicubic", antialias=True, align_corners=False)
            if self.natural > 0:
                # "Natural texture": part of a plain bicubic enlargement keeps the original grain.
                plain = F.interpolate(x.float(), size=(self.out_h, self.out_w), mode="bicubic", align_corners=False)
                a = 0.35 * self.natural
                y = (1 - a) * y + a * plain
            y = y.clamp_(0, 1).mul_(255.0).round_().to(torch.uint8)[0].permute(1, 2, 0).contiguous()
            return y.cpu().numpy()
