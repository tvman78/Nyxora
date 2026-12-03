# Nyxora architecture

## Technology choice

| Layer | Choice | Why |
| --- | --- | --- |
| Engine (desktop) | Python 3.12, numpy/scipy, soundfile, bundled ffmpeg | Every state-of-the-art separation model (Demucs, BS/MelBand RoFormer, MDX23C, VR) ships for PyTorch; Python is the only stack that runs all of them unchanged |
| Neural backends | PyTorch (CUDA / Apple MPS / CPU), `demucs`, `audio-separator` | Optional "Quality Pack" so the base app stays small and starts without a GPU |
| Local API | FastAPI + WebSocket on 127.0.0.1 | One engine serves the desktop shell, the browser UI and the CLI |
| UI | Plain HTML/CSS/JS (no build step) | Same UI on desktop and, later, inside the mobile shell |
| Desktop shell | Electron (Windows 10/11, macOS) | Same toolchain as the other projects; real file paths for drag and drop |
| Mobile (Android, iOS, iPadOS) | Capacitor shell + native engine with ONNX Runtime Mobile | Python/PyTorch cannot ship on iOS; models are exported to ONNX and run on-device (CoreML / NNAPI execution providers) |
| Packaging | Embeddable CPython + electron-builder (NSIS, DMG) | No Python install required; pip stays available for the in-app Quality Pack |

Hardware found on the development machine: NVIDIA GTX 1050 Ti (4 GB). Pascal cards need the CUDA 12.6
PyTorch build; chunk length is lowered to fit 4 GB VRAM automatically (`hardware.chunk_seconds`).

## Module map

```
engine/nyxora/
  config.py        app data, temp, logs, models, inbox and output folders (per OS)
  hardware.py      CUDA / MPS / CPU detection, VRAM-based chunk size
  logs.py          rotating log file + in-memory ring buffer, diagnostic report export
  tempfiles.py     per-job TempWorkspace (always cleaned) + stale sweep at start-up
  audio.py         load (soundfile, ffmpeg fallback), save with bit depth / sample rate control, dither
  naming.py        output name templates, sanitising, never-overwrite
  settings.py      JobSettings, PostProcess, quality modes, one-click presets
  dsp/
    filters.py     RBJ biquads (shelf, peak, high/low pass)
    level.py       BS.1770 loudness, true peak, look-ahead limiter, normalize, safe_peak guard
    effects.py     bass boost, slowed / speed-up (tape or keep-pitch), convolution reverb
    cleanup.py     silence trim/remove, spectral noise reduction, empty-stem detection
  separation/
    base.py        Separator interface, CancelToken, progress scaling, chunked overlap-add
    builtin.py     model-free centre extraction (offline fallback and instant previews)
    neural.py      Demucs and audio-separator (RoFormer / MDX / VR) backends
    registry.py    model catalog (edit here to add models), availability checks
  pipeline.py      load -> separate (ensemble, residual cleanup) -> post-process -> guards -> export; A/B preview
  jobs.py          batch queue: reorder, pause/resume, per-job cancel, ETA, event stream
  server.py        local API + security guard, uploads, preview media, logs, WebSocket events
  __main__.py      CLI (serve, run, info, presets)
```

## Where each feature lives

| Feature | Module(s) |
| --- | --- |
| Quality modes and model choice | `pipeline.PLANS`, `separation/registry.MODELS` |
| Multi-stage cleanup (ensemble, residual vocals, de-reverb) | `pipeline.separate`, `pipeline.post_process` |
| Speech / music | `workflow="speech"` in `pipeline`, stems renamed to speech / background |
| A/B preview | `pipeline.preview`, `POST /api/preview`, synced players in `app/web/app.js` |
| Empty-stem detection | `dsp/cleanup.check_stem`, `JobSettings.skip_empty` |
| Naming templates | `naming.py`, `POST /api/naming/preview` |
| Sample rate / bit depth | `audio.ExportSpec` (`source` keeps the original) |
| Clipping protection | `dsp/level.safe_peak` after every gain step, limiter in `normalize` |
| Chunking and cleanup | `separation/base.process_chunked`, `tempfiles.TempWorkspace` |
| Drag and drop, queue | `app/web/app.js`, `jobs.JobQueue`, `/api/jobs*`, `/api/queue/*` |
| Presets | `settings.PRESETS` |
| Logs | `logs.py`, `/api/logs`, `/api/logs/export` |
| Bass, slowed, reverb | `dsp/effects.py`, `workflow="tools"` or as post-processing on any stem |

## Silent safety layer

These checks run on every request and job without prompts or extra UI:

- the API binds to 127.0.0.1, requires a per-session random token and rejects foreign Host headers (DNS rebinding);
- uploads are size-limited, renamed and kept in the inbox folder; preview media is served only from its own workspace;
- every gain change passes the clipping guard; writes are atomic (`.part` then rename) and never overwrite;
- temporary workspaces are removed on success, cancel or error, and stale ones are swept at start-up.

The UI only shows the outcome (for example "vocals: empty, not written") when it matters to the user.

## Measured performance (GTX 1050 Ti 4 GB, 30 s stereo clip, models cached)

| Model | Time | Peak VRAM | Notes |
| --- | --- | --- | --- |
| htdemucs (Fast) | 5 s | 0.6 GB | 4 stems |
| htdemucs_6s | 79 s (first run, includes model download) | 0.7 GB | 6 stems; silent stems (e.g. no piano) are detected and skipped |
| Kim Vocal 2 (MDX) | 38 s (includes model load) | ONNX | light |
| MelBand RoFormer (Balanced) | ~114 s (3.8x) | 1.9 GB | vocals + instrumental reconstruct the mix to -146 dB |
| BS-RoFormer | ~111 s (3.7x) | 1.6 GB | same, lossless |
| De-reverb (VR) | ~9 s (0.3x) | 1.1 GB | |
| Clean Vocals preset (Maximum: ensemble + de-reverb) | 276 s | < 2 GB | |
| Pure Instrumental preset (ensemble + residual cleanup) | 330 s | < 2 GB | |

audio-separator writes 16-bit and peak-normalises by default; Nyxora hands it 32-bit float with 6 dB headroom,
forces the soundfile writer and restores the exact gain, so separation adds no quantisation or level change.

## Roadmap

1. **Core engine** (done): I/O, DSP tools, built-in separator, pipeline, queue, API, web UI, tests.
2. **Quality Pack** (done): PyTorch cu126 + demucs + audio-separator, every core model verified on a GTX 1050 Ti,
   lossless float hand-off, measured-speed progress/ETA.
3. **Desktop release** (Windows done): embeddable CPython runtime + Electron NSIS installer, in-app Quality Pack
   installer (`qualitypack.py`, pip `--prefix` into %LOCALAPPDATA%\Nyxora\qp so it survives updates), auto-update
   via GitHub Releases. macOS DMG pending.
4. **Mobile**: export RoFormer / MDX models to ONNX, native DSP port, Capacitor app for Android and iOS/iPadOS.
5. **Extras**: waveform/spectrogram view with range selection, karaoke (lead/backing) workflow, pitch shift.
