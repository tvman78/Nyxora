"""Reference MDX-Net demix in numpy + onnxruntime: the spec the JS and Android engines are checked against.
It matches audio-separator's MDX code path, including scaling the input to a peak of 1.0.

Usage: python mdx_ref.py <model.onnx | fake> <x.f32 out> <v.f32 out> [seconds]
Writes a synthetic stereo test signal (no copyrighted audio needed) and the reference vocals, both as
interleaved float32. "fake" replaces the model with a fixed linear map (out = 0.5 * in), which checks every step
around the model exactly without onnxruntime (used for the iOS core test on GitHub's Macs).
"""
import sys

import numpy as np

N_FFT, HOP, DIM_F, DIM_T = 7680, 1024, 3072, 256
TRIM = N_FFT // 2
CHUNK = HOP * (DIM_T - 1)
WIN = np.hanning(N_FFT + 1)[:-1]  # periodic Hann, as torch.hann_window(periodic=True)


def stft(x):  # (2, CHUNK) -> (4, DIM_F, DIM_T), center=True, reflect pad
    out = np.zeros((4, DIM_F, DIM_T), np.float32)
    for c in range(2):
        p = np.pad(x[c], (N_FFT // 2, N_FFT // 2), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(p, N_FFT)[::HOP][:DIM_T] * WIN
        spec = np.fft.rfft(frames, axis=1).T[:DIM_F]
        out[2 * c], out[2 * c + 1] = spec.real, spec.imag
    return out


def istft(s):  # (4, DIM_F, DIM_T) -> (2, CHUNK)
    nb = N_FFT // 2 + 1
    y = np.zeros((2, CHUNK), np.float64)
    length = N_FFT + HOP * (DIM_T - 1)
    for c in range(2):
        spec = np.zeros((nb, DIM_T), np.complex128)
        spec[:DIM_F] = s[2 * c] + 1j * s[2 * c + 1]
        frames = np.fft.irfft(spec.T, n=N_FFT, axis=1) * WIN
        acc = np.zeros(length)
        wsum = np.zeros(length)
        for t in range(DIM_T):
            acc[t * HOP:t * HOP + N_FFT] += frames[t]
            wsum[t * HOP:t * HOP + N_FFT] += WIN ** 2
        y[c] = (acc / np.where(wsum > 1e-11, wsum, 1.0))[N_FFT // 2:N_FFT // 2 + CHUNK]
    return y


def demix(mix, run, overlap=0.25):  # mix: (2, n); run: (1, 4, F, T) float32 -> same shape
    peak = np.max(np.abs(mix))
    gain = 1.0 / peak if peak > 0 else 1.0
    mix = mix * gain
    n = mix.shape[1]
    gen = CHUNK - 2 * TRIM
    pad = gen + TRIM - (n % gen)
    mixture = np.concatenate([np.zeros((2, TRIM)), mix, np.zeros((2, pad))], 1)
    step = int((1 - overlap) * CHUNK)
    result = np.zeros_like(mixture)
    div = np.zeros_like(mixture)
    for i in range(0, mixture.shape[1], step):
        end = min(i + CHUNK, mixture.shape[1])
        part = mixture[:, i:end]
        if part.shape[1] < CHUNK:
            part = np.concatenate([part, np.zeros((2, CHUNK - part.shape[1]))], 1)
        spec = stft(part)
        spec[:, :3, :] = 0
        pred = run(spec[None].astype(np.float32))[0]
        w = np.hanning(end - i)
        result[:, i:end] += istft(pred)[:, :end - i] * w
        div[:, i:end] += w
    return (result / np.where(div == 0, 1, div))[:, TRIM:TRIM + n] / gain


def synthetic(seconds, sr=44100):
    """A centred 'voice' (vibrato harmonics with syllables) over a wide chord, bass and noise hits."""
    rng = np.random.default_rng(7)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 220 * 2 ** (np.floor(t * 2) % 5 / 12) * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voice = sum(np.sin(k * phase) / k for k in range(1, 12)) * (0.5 + 0.5 * np.sin(2 * np.pi * 2 * t) ** 2)
    chord = [sum(np.sin(2 * np.pi * f * t + p) for f, p in zip((130.8, 164.8, 196.0, 246.9), rng.uniform(0, 6, 4))) for _ in range(2)]
    bass = np.sin(2 * np.pi * 55 * t)
    hits = rng.normal(0, 1, t.size) * np.exp(-((t * 4) % 1) * 30)
    left = 0.35 * voice + 0.15 * chord[0] + 0.25 * bass + 0.1 * hits
    right = 0.35 * voice + 0.15 * chord[1] + 0.25 * bass + 0.1 * np.roll(hits, 300)
    x = np.stack([left, right])
    return 0.8 * x / np.max(np.abs(x))


if __name__ == "__main__":
    model, x_out, v_out = sys.argv[1:4]
    seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 12
    if model == "fake":
        run = lambda spec: spec * np.float32(0.5)
    else:
        import onnxruntime as ort
        sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        run = lambda spec: sess.run(None, {name: spec})[0]
    x = synthetic(seconds).astype(np.float32)
    v = demix(x.astype(np.float64), run)
    x.T.astype("<f4").tofile(x_out)
    v.T.astype("<f4").tofile(v_out)
    print(f"reference written: {x.shape[1]} frames, vocals rms {np.sqrt(np.mean(v ** 2)):.4f}")
