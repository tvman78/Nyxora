"""Built-in separator that needs no model download.

Uses stereo-coherence spectral masking (centre extraction). Quality is far below neural
models; it exists so the app works offline out of the box and for instant previews.
"""
from __future__ import annotations

import numpy as np

from .base import CancelToken, Progress, Separator, process_chunked


class BuiltinSeparator(Separator):
    name = "builtin"
    stems = ("vocals", "instrumental")
    quality = "preview"

    def __init__(self, speech: bool = False, nperseg: int = 4096) -> None:
        self.speech = speech
        self.nperseg = nperseg

    def _run(self, x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
        nper = self.nperseg
        if x.shape[0] < nper:
            return {"vocals": x * 0.5, "instrumental": x * 0.5}
        st = x if x.shape[1] >= 2 else np.repeat(x, 2, axis=1)
        from scipy.ndimage import uniform_filter
        from scipy.signal import istft, stft

        _, _, L = stft(st[:, 0], fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
        f, _, R = stft(st[:, 1], fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
        # Coherence: how much each bin is panned centre and in phase.
        num = np.abs(L * np.conj(R))
        den = 0.5 * (np.abs(L) ** 2 + np.abs(R) ** 2) + 1e-10
        centre = uniform_filter(num / den, size=(3, 3))
        band = np.ones_like(f)
        lo, hi = (85.0, 7500.0) if self.speech else (120.0, 12000.0)
        band = np.clip((f - lo * 0.6) / (lo * 0.4), 0, 1) * np.clip((hi * 1.4 - f) / (hi * 0.4), 0, 1)
        mask = np.clip((centre - 0.35) / 0.6, 0, 1) ** 2 * band[:, None]
        _, vl = istft(L * mask, fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
        _, vr = istft(R * mask, fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
        n = x.shape[0]
        voc = np.stack([vl[:n], vr[:n]], axis=1)
        if voc.shape[0] < n:
            voc = np.pad(voc, ((0, n - voc.shape[0]), (0, 0)))
        if x.shape[1] == 1:
            voc = voc.mean(axis=1, keepdims=True)
        voc = voc.astype(np.float32)
        return {"vocals": voc, "instrumental": (x - voc).astype(np.float32)}

    def separate(self, data, sr, progress: Progress | None = None, cancel: CancelToken | None = None):
        return process_chunked(data, sr, lambda c: self._run(c, sr), chunk_s=30.0, overlap_s=1.0,
                               progress=progress, cancel=cancel)
