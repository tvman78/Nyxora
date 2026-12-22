<p align="center"><img src="assets/icon/nyxora-1024.png" width="128" alt="Nyxora"></p>

# Nyxora

**Free, unlimited, studio-quality audio separation and processing.** Made by **Tv Man**. No accounts, no paywalls, no watermarks,
no quality caps: every feature is free for everyone, and every output is written at full quality.

## Features

| Area | What it does |
| --- | --- |
| Vocals / Instrumental | Neural separation (BS-RoFormer, MelBand RoFormer, MDX-Net, Demucs v4) with Fast / Balanced / Maximum modes, model ensembles and a residual-vocal cleanup pass |
| Refine | Optional deep refine (a second model of another architecture removes vocal leftovers from the instrumental, only where the voice was), a Vocal character slider from natural to dry studio, and instrumental texture protection |
| Speech / Music | Separates dialogue from music and ambience, with de-reverb, noise reduction and pause shortening for podcasts |
| Multi-stem | Vocals, drums, bass, guitar, piano and other (Demucs 6-stem) |
| Audio tools | Bass boost, slowed / sped-up (tape style or pitch-preserving), convolution reverb, noise reduction, silence trimming, peak/LUFS normalization, format conversion |
| A/B preview | Render a chosen time range and switch between original and every stem instantly, in sync (keys 1, 2, 3...) |
| Batch queue | Drag and drop, reorder, cancel single jobs, pause and resume (a running job holds within a fraction of a second), estimated time before you start, progress with ETA |
| GPU / CPU | Uses the GPU when it is usable and runs on the CPU at full quality otherwise; if the GPU runs out of memory, the file is finished on the CPU automatically. Loaded models are reused between jobs |
| Settings memory | The last settings are restored at the next start |
| Audio editor | Cut, keep a part, volume, fade in/out, normalize, join and reorder pieces of input files or separated outputs, with waveform, live preview and undo; nothing changes until you save (also on Android/iOS) |
| Restore sound (desktop) | Repairs noise, hiss, clicks, mains hum, clipping, muffled sound, room echo and missing highs in old or damaged recordings, with *Repair intensity* and *Natural texture* sliders and an instant original/restored A/B; Maximum adds the Quality Pack's noise and echo models |
| Mashup (desktop) | One song's vocals on another song's music: both are separated, tempo, beat grid, bar starts and key are detected, the vocals are time-stretched and pitch-shifted with formants kept (Rubber Band) so their bars land on the music's bars, then levelled, given room in the mix and limited. Tempo can follow the music, the vocals or meet in the middle; key automatic, manual or off; vocal timing, level and length adjustable; A/B preview of any part |
| Naming templates | `{name}`, `{stem}`, `{mode}`, `{preset}`, `{workflow}`, `{format}`, `{sr}`, `{bits}`, `{date}`, `{time}`, `{index}` |
| Presets | Clean Vocals, Pure Instrumental, Podcast Speech Clarity, Quick Preview, All Stems, Slowed + Reverb, Bass Boost, Speed Up |
| Logs | Copy or save a full diagnostic report in one click |
| Languages | English, Turkish, Spanish, Portuguese, French, German, Italian, Russian, Ukrainian, Polish, Arabic (RTL), Hindi, Chinese, Japanese, Korean, Indonesian; follows the system language |

### Quality guarantees

- 32-bit float processing end to end; the source sample rate and bit depth are kept by default.
- WAV, FLAC, AIFF, ALAC (lossless), MP3 320 kbps, AAC 320 kbps, Opus 256 kbps, Ogg Vorbis.
- A look-ahead limiter guards every gain change, so outputs never clip.
- TPDF dither when reducing to 16-bit.
- Empty stems are detected and not written; existing files are never overwritten.
- Long files are processed in overlapping chunks, so GPU/RAM use stays bounded.
- Temporary files are removed on success, cancel and error.
- Missing, damaged or empty files get a clear message instead of a crash.
- The refine layers keep vocals + instrumental equal to the original mix (phase and time aligned); they were measured against reference stems so that they never lower separation quality.

## Platforms

| Platform | Status |
| --- | --- |
| Windows 10 / 11 | Installer with automatic updates; Quality Pack (CUDA) installs from inside the app |
| macOS 12+ (Intel) | DMG, tested in CI; Quality Pack includes Demucs v4 (PyTorch for Intel Macs stops at 2.2) |
| macOS 12+ (Apple silicon) | DMG, preview: cross-built on Intel and not yet tested on an Apple silicon Mac |
| Android 7+ | APK, preview: on-device engine (MDX vocal/instrumental separation with ONNX Runtime, all effects), tested in CI and in a phone-sized browser, not yet on a real phone |
| iPhone, iPad (iOS 16.4+) | Unsigned IPA, preview: same on-device app, separation runs with ONNX Runtime Web (slower than Android's native engine); built in CI, not yet tested on a device. Install with a sideloading tool |

## Download (Windows 10 / 11)

Get **Nyxora-Setup-x.y.z.exe** from [Releases](https://github.com/tvman78/Nyxora/releases) and run it. No admin rights
or Python needed. For studio-grade AI separation, click **Quality Pack not installed** in the top bar and press
**Install** (free, about 3 GB, downloaded once, kept across updates).

## Download (macOS)

Get **Nyxora-x.y.z-mac-arm64.dmg** (Apple silicon) or **Nyxora-x.y.z-mac-x64.dmg** (Intel) from
[Releases](https://github.com/tvman78/Nyxora/releases), open it and drag Nyxora to Applications. The app is ad-hoc signed
but not notarized by Apple, so macOS blocks the first launch: on macOS 15 or newer open it once, then click **Open Anyway** in
System Settings > Privacy & Security; on macOS 12-14 right-click Nyxora in Applications and choose **Open** (or run
`xattr -dr com.apple.quarantine /Applications/Nyxora.app`). From v0.1.4 the app updates itself: it downloads new versions in the
background and swaps them in when you press **Restart now**; **Check for updates** in the top bar checks right away.

## Download (Android)

Get **Nyxora-x.y.z-android.apk** from [Releases](https://github.com/tvman78/Nyxora/releases) on your phone and open it;
Android asks once to allow installs from your browser or file manager. Everything runs on the phone, offline. For AI
separation tap **Quality Pack not installed** and **Install** (one model, about 67 MB). Phones separate vocals and
instrumental; multi-stem separation and de-reverb need the desktop app. Saved files go to **Documents/Nyxora**; tap a
finished file to share it. From v0.1.4 the app updates itself: tap **Check for updates**, then **Install** and confirm
Android's prompt (settings and the model are kept).

## Download (iPhone and iPad)

Get **Nyxora-x.y.z-ios-unsigned.ipa** from [Releases](https://github.com/tvman78/Nyxora/releases). Apple only installs signed
apps, so install it with a sideloading tool such as AltStore or Sideloadly, which signs it with your own Apple ID (free
Apple IDs must refresh the app every 7 days). Saved files appear in the Files app under **On My iPhone > Nyxora**. AI
separation runs on the device with ONNX Runtime Web: expect a few minutes per song.

## Getting started (development)

1. Install Python 3.10 or newer.
2. Run `Start-Nyxora.bat`. It creates the environment and opens the UI in your browser.
3. Optional, for studio-grade separation: run `Install-QualityPack.bat` (PyTorch + Demucs + audio-separator).
   Models download automatically on first use.

Command line:

```
python -m nyxora run song.flac --preset clean-vocals --format flac
python -m nyxora run song.mp3 --workflow tools --speed 0.85 --reverb 0.3 --bass 4
python -m nyxora info
```

## Project layout

```
engine/nyxora/   Python engine: I/O, DSP, separation backends, pipeline, queue, local API
app/web/         UI (HTML/CSS/JS), served by the engine
app/desktop/     Electron shell for Windows and macOS (auto-update via GitHub Releases)
app/mobile/      Android/iOS app (Capacitor): on-device engine in JavaScript plus a native Android plugin
scripts/         Runtime build, version bump and release notes
assets/icon/     App icon
docs/            Architecture and roadmap
```

## Releasing

`Publish-Update.bat` runs the tests, bumps the version, builds the embedded runtime and installer, pushes a tag and
publishes the GitHub release that installed apps update from. Publishing the release starts the macOS, Android and iOS builds,
which attach the DMGs, the APK and the IPA to it.

## Tests

```
.venv\Scripts\python.exe -m pytest engine
```

## License

Copyright © 2026 Tv Man. Released under the MIT License. Neural models are downloaded from their original authors and keep their own licenses.
