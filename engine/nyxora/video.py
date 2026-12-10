"""Video HD upscaling with synchronous audio repair (the "restore" workflow, video side).

Flow:  ffmpeg decoder (clean-up + scale filters) -> raw frames -> Python -> ffmpeg encoder (+ audio) -> file
Frames pass through Python so a job can be paused (the pipes simply stop) and cancelled between any two
frames, progress is exact, and Maximum quality can run the AI upscaler on each frame.

Quality modes:
  fast      light denoise, Lanczos scaling, light sharpening, quick encoder preset
  balanced  temporal denoise + debanding, Lanczos, contrast-adaptive sharpening
  max       AI upscaling (Real-ESRGAN, GPU) when it can run here, otherwise strong NL-means classic chain
Encoding uses the graphics card's encoder (NVENC / Quick Sync / AMF) when it works, otherwise x264.
"""
from __future__ import annotations

import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .audio import CREATE_NO_WINDOW, ffmpeg_exe
from .logs import get
from .separation.base import CancelToken, Progress

log = get("video")

VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg", ".ts", ".3gp"}
HEIGHTS = (720, 1080, 1440, 2160)
VIDEO_FORMATS = {"mp4": ".mp4", "mkv": ".mkv"}
MP4_AUDIO_COPY = {"aac", "mp3", "ac3", "eac3", "alac", "opus"}


class MediaError(Exception):
    """A video problem the user can act on. code: ffmpeg_missing | ffmpeg_broken | novideo | decode | encode."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------- ffmpeg capabilities
@lru_cache(maxsize=1)
def capabilities() -> dict:
    """What the ffmpeg on this computer can do. Never raises: problems are reported in the result."""
    exe = ffmpeg_exe()
    if not exe:
        return {"ok": False, "error": "ffmpeg_missing", "exe": None, "version": "", "filters": [], "encoders": []}

    def run(*args: str) -> str:
        p = subprocess.run([exe, "-hide_banner", *args], capture_output=True, text=True, timeout=30,
                           creationflags=CREATE_NO_WINDOW, errors="replace")
        return p.stdout + p.stderr

    try:
        version = run("-version").splitlines()[0]
        filters = sorted(set(re.findall(r"^\s*[T.][S.][C.]?\s+(\w+)\s", run("-filters"), re.M)))
        encoders = sorted(set(re.findall(r"^\s*V[.F][.S][.X][.B][.D]\s+(\w+)", run("-encoders"), re.M)))
    except Exception as exc:  # noqa: BLE001
        log.warning("ffmpeg does not run: %s", exc)
        return {"ok": False, "error": "ffmpeg_broken", "exe": exe, "version": "", "filters": [], "encoders": []}
    needed = {"scale", "hqdn3d"}
    if not needed <= set(filters) or "libx264" not in encoders:
        return {"ok": False, "error": "ffmpeg_broken", "exe": exe, "version": version,
                "filters": filters, "encoders": encoders}
    return {"ok": True, "error": "", "exe": exe, "version": version, "filters": filters, "encoders": encoders}


def require_ffmpeg() -> dict:
    cap = capabilities()
    if not cap["ok"]:
        if cap["error"] == "ffmpeg_missing":
            raise MediaError("ffmpeg_missing", "FFmpeg (the video engine) was not found. Reinstall Nyxora to restore it.")
        raise MediaError("ffmpeg_broken", "FFmpeg (the video engine) is damaged or incomplete. Reinstall Nyxora to repair it.")
    return cap


_hw_lock = threading.Lock()
_hw_result: dict[str, bool] = {}
_hw_hint: dict[str, str] = {}      # why a present hardware encoder cannot be used ("driver")


def _encoder_works(name: str) -> bool:
    """A hardware encoder may be listed but unusable (no such GPU, old driver): try one tiny encode."""
    with _hw_lock:
        if name in _hw_result:
            return _hw_result[name]
        cap = capabilities()
        ok = False
        if cap["ok"] and name in cap["encoders"]:
            try:
                p = subprocess.run([cap["exe"], "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                                    "color=c=gray:s=320x240:d=0.2", "-c:v", name, "-f", "null", "-"],
                                   capture_output=True, timeout=30, creationflags=CREATE_NO_WINDOW)
                ok = p.returncode == 0
                if not ok and re.search(rb"driver", p.stderr or b"", re.I) and re.search(rb"nvenc|amf|qsv", p.stderr or b"", re.I):
                    _hw_hint[name] = "driver"
            except Exception:  # noqa: BLE001
                ok = False
        _hw_result[name] = ok
        return ok


def hardware_hint() -> str:
    """'driver' when the graphics card has a video encoder that a newer driver would enable."""
    hardware_encoder()
    return "driver" if _hw_hint else ""


def mark_broken(name: str) -> None:
    with _hw_lock:
        _hw_result[name] = False


def hardware_encoder() -> str | None:
    for name in ("h264_nvenc", "h264_qsv", "h264_amf", "h264_videotoolbox"):
        if _encoder_works(name):
            return name
    return None


def encoder_args(name: str, mode: str) -> list[str]:
    if name == "libx264":
        preset, crf = {"fast": ("veryfast", 20), "balanced": ("medium", 18), "max": ("slow", 17)}[mode]
        return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf)]
    if name == "h264_nvenc":
        preset, cq = {"fast": ("p3", 22), "balanced": ("p5", 20), "max": ("p6", 18)}[mode]
        return ["-c:v", name, "-preset", preset, "-tune", "hq", "-rc", "vbr", "-cq", str(cq), "-b:v", "0"]
    if name == "h264_qsv":
        return ["-c:v", name, "-global_quality", {"fast": "23", "balanced": "21", "max": "19"}[mode]]
    if name == "h264_amf":
        q = {"fast": "22", "balanced": "20", "max": "18"}[mode]
        return ["-c:v", name, "-rc", "cqp", "-qp_i", q, "-qp_p", q]
    return ["-c:v", name, "-q:v", "65"]


# ---------------------------------------------------------------- probe
@dataclass
class VideoInfo:
    width: int
    height: int
    fps: str                  # exact rate for ffmpeg, e.g. "30000/1001"
    fps_value: float
    duration: float
    codec: str
    display_width: int        # width after the pixel aspect ratio (what a player shows)
    has_audio: bool
    audio_codec: str = ""

    @property
    def frames(self) -> int:
        return max(1, int(round(self.duration * self.fps_value)))

    def to_dict(self) -> dict:
        return {"width": self.width, "height": self.height, "fps": round(self.fps_value, 3), "duration": self.duration,
                "codec": self.codec, "display_width": self.display_width, "has_audio": self.has_audio}


_RATES = {23.98: "24000/1001", 23.976: "24000/1001", 29.97: "30000/1001", 59.94: "60000/1001", 47.95: "48000/1001",
          119.88: "120000/1001"}


def probe_video(path: str | Path) -> VideoInfo | None:
    """Video stream facts parsed from `ffmpeg -i`. None = no video stream (or not a media file)."""
    cap = capabilities()
    if not cap["ok"]:
        return None
    try:
        p = subprocess.run([cap["exe"], "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                           timeout=60, creationflags=CREATE_NO_WINDOW, errors="replace")
    except Exception:  # noqa: BLE001
        return None
    text = p.stderr
    vid = next((ln for ln in text.splitlines() if re.search(r"Stream #\S+.*: Video: ", ln)
                and "attached pic" not in ln and "(attached_pic)" not in ln), None)
    if not vid:
        return None
    size = re.search(r", (\d{2,5})x(\d{2,5})[, \[]", vid)
    if not size:
        return None
    w, h = int(size.group(1)), int(size.group(2))
    fps_m = re.search(r", ([\d.]+) fps", vid) or re.search(r", ([\d.]+) tbr", vid)
    fps_v = float(fps_m.group(1)) if fps_m else 25.0
    if fps_v <= 0 or fps_v > 240:
        fps_v = 25.0
    fps_s = _RATES.get(round(fps_v, 3)) or _RATES.get(round(fps_v, 2)) or (str(int(fps_v)) if abs(fps_v - round(fps_v)) < 1e-3 else f"{fps_v:.3f}")
    dur_m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    duration = int(dur_m.group(1)) * 3600 + int(dur_m.group(2)) * 60 + float(dur_m.group(3)) if dur_m else 0.0
    codec = (re.search(r"Video: (\w+)", vid) or [None, "?"])[1]
    # Rotated phone videos are turned upright by ffmpeg while decoding: swap the size then.
    if re.search(r"rotation of -?(90|270)", text):
        w, h = h, w
    dar = re.search(r"DAR (\d+):(\d+)", vid)
    disp_w = w
    if dar and int(dar.group(2)) > 0 and not re.search(r"rotation of -?(90|270)", text):
        disp_w = int(round(h * int(dar.group(1)) / int(dar.group(2)) / 2) * 2)
    aud = next((ln for ln in text.splitlines() if re.search(r"Stream #\S+.*: Audio: ", ln)), None)
    acodec = (re.search(r"Audio: (\w+)", aud) or [None, ""])[1] if aud else ""
    return VideoInfo(w, h, fps_s, fps_v, duration, codec, disp_w or w, bool(aud), acodec)


# ---------------------------------------------------------------- plan
@dataclass
class VideoPlan:
    out_w: int
    out_h: int
    decode_w: int             # size of the frames that come out of the decoder
    decode_h: int
    vf: str                   # decoder filter chain
    pix_fmt: str              # raw frame format between the processes
    ai: bool
    upscaled: bool
    notes: list[str] = field(default_factory=list)


def _even(v: float) -> int:
    return max(2, int(round(v / 2.0)) * 2)


def make_plan(info: VideoInfo, height: int, mode: str, strength: float, natural: float, ai: bool) -> VideoPlan:
    filters = set(capabilities()["filters"])
    notes: list[str] = []
    src_h, src_w = info.height, info.display_width
    out_h = int(height)
    if src_h >= out_h:
        out_h = src_h
        notes.append(f"Video: already {src_h}p or more; cleaned up and sharpened at its own size.")
    out_h = _even(out_h)
    out_w = _even(src_w * out_h / src_h)
    s = float(np.clip(strength, 0, 1))
    soft = s * (1.0 - 0.5 * float(np.clip(natural, 0, 1)))
    chain = [f"fps={info.fps}"]
    if ai:
        # AI input: the source, or a smaller copy so that 4x lands no further than 2x above the target.
        in_h = min(src_h, _even(out_h / 2)) if src_h * 4 > out_h * 2 else src_h
        in_h = _even(in_h)
        in_w = _even(src_w * in_h / src_h)
        if (in_w, in_h) != (info.width, info.height):
            chain.append(f"scale={in_w}:{in_h}:flags=lanczos")
        chain += ["setsar=1", "format=rgb24"]
        return VideoPlan(out_w, out_h, in_w, in_h, ",".join(chain), "rgb24", True, out_h > src_h, notes)

    # Classic chain: clean the source first (noise and blocks get bigger when scaled), then scale, then sharpen.
    if mode == "max" and "nlmeans" in filters:
        chain.append(f"nlmeans=s={1.0 + 4.0 * s:.2f}:p=5:r=11")
    elif s > 0:
        k = 0.6 if mode == "fast" else 1.0
        chain.append(f"hqdn3d={k * (1 + 3 * s):.2f}:{k * (1 + 2 * s):.2f}:{k * (2 + 4 * s):.2f}:{k * (2 + 3 * s):.2f}")
    if mode != "fast" and "deband" in filters and s > 0:
        chain.append("deband=1thr=0.015:2thr=0.015:3thr=0.015:range=16:blur=1")
    chain.append(f"scale={out_w}:{out_h}:flags=lanczos+accurate_rnd+full_chroma_int")
    chain.append("setsar=1")
    if soft > 0:
        if "cas" in filters:
            chain.append(f"cas=strength={min(0.95, 0.25 + 0.6 * soft):.2f}")
        else:
            chain.append(f"unsharp=5:5:{0.4 + 1.2 * soft:.2f}:5:5:0.0")
    chain.append("format=yuv420p")
    return VideoPlan(out_w, out_h, out_w, out_h, ",".join(chain), "yuv420p", False, out_h > src_h, notes)


def frame_bytes(w: int, h: int, pix_fmt: str) -> int:
    return w * h * 3 if pix_fmt == "rgb24" else w * h * 3 // 2


# ---------------------------------------------------------------- run
class _Tail(threading.Thread):
    """Drain a process's stderr (so it never blocks) and keep the last lines for error messages."""

    def __init__(self, stream) -> None:
        super().__init__(daemon=True)
        self.stream, self.lines = stream, []
        self.start()

    def run(self) -> None:
        for raw in iter(self.stream.readline, b""):
            self.lines.append(raw.decode("utf-8", "replace").rstrip())
            del self.lines[:-12]

    def text(self) -> str:
        return " | ".join(ln for ln in self.lines if ln)[-500:]


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf += chunk
    return bytes(buf)


def _kill(*procs) -> None:
    """Stop the processes and wait until they are gone (Windows keeps their files locked until then)."""
    for p in procs:
        if p and p.poll() is None:
            try:
                p.kill()
            except Exception:  # noqa: BLE001
                pass
    for p in procs:
        if p:
            try:
                p.wait(timeout=10)
            except Exception:  # noqa: BLE001
                pass


def _remove(path: Path) -> None:
    for _ in range(20):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            time.sleep(0.1)
    log.warning("could not remove %s", path)


def encode(source: Path, info: VideoInfo, plan: VideoPlan, target: Path, *, mode: str, container: str,
           audio: Path | None, keep_audio: bool, upscaler=None, encoder: str | None = None,
           progress: Progress | None = None, cancel: CancelToken | None = None) -> Path:
    """Decode -> (AI) -> encode with audio. audio: a restored WAV to put in, or None to keep (copy)
    the original sound when keep_audio, or leave it out."""
    cap = require_ffmpeg()
    exe = cap["exe"]
    cancel = cancel or CancelToken()
    enc_name = encoder or hardware_encoder() or "libx264"
    part = target.with_name(target.stem + ".part" + target.suffix)
    target.parent.mkdir(parents=True, exist_ok=True)

    dec_cmd = [exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(source), "-map", "0:v:0",
               "-vf", plan.vf, "-f", "rawvideo", "-pix_fmt", plan.pix_fmt, "pipe:1"]
    w, h = (plan.out_w, plan.out_h)
    enc_cmd = [exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt",
               "rgb24" if plan.ai else plan.pix_fmt, "-s", f"{w}x{h}", "-r", info.fps, "-i", "pipe:0"]
    if audio is not None:
        enc_cmd += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0"]
        enc_cmd += ["-c:a", "flac"] if container == "mkv" else ["-c:a", "aac", "-b:a", "320k"]
    elif keep_audio and info.has_audio:
        enc_cmd += ["-i", str(source), "-map", "0:v:0", "-map", "1:a:0?"]
        copy = container == "mkv" or info.audio_codec in MP4_AUDIO_COPY
        enc_cmd += ["-c:a", "copy"] if copy else ["-c:a", "aac", "-b:a", "320k"]
    else:
        enc_cmd += ["-map", "0:v:0"]
    enc_cmd += encoder_args(enc_name, mode) + ["-pix_fmt", "yuv420p", "-shortest"]
    if container == "mp4":
        enc_cmd += ["-movflags", "+faststart"]
    enc_cmd += ["-metadata", "comment=Restored with Nyxora", str(part)]

    log.info("video: %s %dx%d -> %dx%d (%s, %s, %s)", source.name, info.width, info.height, w, h,
             "AI" if plan.ai else "classic", mode, enc_name)
    log.debug("decoder: %s", " ".join(dec_cmd))
    log.debug("encoder: %s", " ".join(enc_cmd))
    n_in = frame_bytes(plan.decode_w, plan.decode_h, plan.pix_fmt)
    total = info.frames
    dec = enc = None
    done = 0
    try:
        dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=n_in * 2,
                               creationflags=CREATE_NO_WINDOW)
        enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
        dec_err, enc_err = _Tail(dec.stderr), _Tail(enc.stderr)
        last = 0.0
        while True:
            cancel.check()                       # waits here while the queue is paused
            buf = _read_exact(dec.stdout, n_in)
            if len(buf) < n_in:
                break
            if plan.ai:
                frame = np.frombuffer(bytearray(buf), np.uint8).reshape(plan.decode_h, plan.decode_w, 3)
                buf = upscaler(frame).tobytes()
            try:
                enc.stdin.write(buf)
            except (BrokenPipeError, OSError):
                break
            done += 1
            now = time.time()
            if progress and now - last > 0.25:
                last = now
                progress(min(done / total, 0.999), f"video {done}/{total}")
        try:
            enc.stdin.close()
        except OSError:
            pass
        enc_rc, dec_rc = enc.wait(), dec.wait()
        dec_err.join(2)
        enc_err.join(2)
        if dec_rc != 0 and done == 0:
            raise MediaError("decode", f"The video could not be decoded: {dec_err.text() or 'unknown error'}")
        if enc_rc != 0:
            if enc_name != "libx264" and done < 30:
                # A hardware encoder that fails at once: forget it and run again with x264.
                mark_broken(enc_name)
                log.warning("%s failed (%s); repeating with libx264", enc_name, enc_err.text())
                _remove(part)
                return encode(source, info, plan, target, mode=mode, container=container, audio=audio,
                              keep_audio=keep_audio, upscaler=upscaler, encoder="libx264",
                              progress=progress, cancel=cancel)
            raise MediaError("encode", f"The video could not be written: {enc_err.text() or 'unknown error'}")
        if done == 0:
            raise MediaError("decode", "The video contains no frames that could be read.")
        part.replace(target)
        if progress:
            progress(1.0, "video done")
        return target
    finally:
        _kill(dec, enc)
        _remove(part)


def remux(source: Path, audio: Path, target: Path, container: str,
          cancel: CancelToken | None = None) -> Path:
    """Sound only: the original picture is copied untouched (no re-encoding, so no quality loss and
    seconds instead of minutes) and the restored sound is put in. If the picture's codec cannot go
    into MP4, the file is written as MKV instead."""
    cap = require_ffmpeg()
    target.parent.mkdir(parents=True, exist_ok=True)
    for cont in dict.fromkeys([container, "mkv"]):
        out = target.with_suffix(VIDEO_FORMATS[cont])
        part = out.with_name(out.stem + ".part" + out.suffix)
        acodec = ["-c:a", "flac"] if cont == "mkv" else ["-c:a", "aac", "-b:a", "320k"]
        cmd = [cap["exe"], "-hide_banner", "-loglevel", "error", "-y", "-nostdin", "-i", str(source), "-i", str(audio),
               "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", *acodec, "-shortest",
               *(["-movflags", "+faststart"] if cont == "mp4" else []), str(part)]
        proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
        err = _Tail(proc.stderr)
        try:
            while proc.poll() is None:
                if cancel:
                    cancel.check()
                time.sleep(0.1)
            err.join(2)
            if proc.returncode == 0 and part.is_file():
                from .naming import unique_path

                final = unique_path(out)
                part.replace(final)
                return final
            log.warning("remux into %s failed: %s", cont, err.text())
        finally:
            _kill(proc)
            _remove(part)
    raise MediaError("encode", f"The video could not be written: {err.text() or 'unknown error'}")


# ---------------------------------------------------------------- still frame for before / after
def still_frames(source: Path, info: VideoInfo, plan: VideoPlan, at: float, out_dir: Path,
                 upscaler=None) -> dict[str, Path]:
    """One frame at `at` seconds: the original enlarged plainly (what a player shows full screen)
    and the restored one, both as PNG at the output size."""
    cap = require_ffmpeg()
    exe = cap["exe"]
    at = max(0.0, min(at, max(0.0, info.duration - 0.1)))
    run = lambda args: subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", *args],  # noqa: E731
                                      capture_output=True, timeout=120, creationflags=CREATE_NO_WINDOW)
    before = out_dir / "before.png"
    p = run(["-ss", f"{at:.3f}", "-i", str(source), "-frames:v", "1",
             "-vf", f"scale={plan.out_w}:{plan.out_h}:flags=bicubic,setsar=1", str(before)])
    if p.returncode != 0 or not before.is_file():
        raise MediaError("decode", f"The video could not be decoded: {p.stderr.decode('utf-8', 'replace')[-300:]}")
    after = out_dir / "after.png"
    if plan.ai:
        p = run(["-ss", f"{at:.3f}", "-i", str(source), "-frames:v", "1", "-vf", plan.vf.split(",", 1)[1],
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        n = frame_bytes(plan.decode_w, plan.decode_h, "rgb24")
        if p.returncode != 0 or len(p.stdout) < n:
            raise MediaError("decode", "The video could not be decoded.")
        frame = np.frombuffer(bytearray(p.stdout[:n]), np.uint8).reshape(plan.decode_h, plan.decode_w, 3)
        out = upscaler(frame)
        q = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{plan.out_w}x{plan.out_h}", "-i", "pipe:0", str(after)],
                           input=out.tobytes(), capture_output=True, timeout=120, creationflags=CREATE_NO_WINDOW)
        if q.returncode != 0:
            raise MediaError("encode", "The frame could not be written.")
    else:
        # Temporal filters need a few frames of context: start 1 s earlier and keep the last one.
        pre = min(at, 1.0)
        vf = plan.vf.replace("format=yuv420p", "format=rgb24")
        p = run(["-ss", f"{at - pre:.3f}", "-i", str(source), "-t", f"{pre + 0.05:.3f}", "-vf", vf,
                 "-update", "1", str(after)])
        if p.returncode != 0 or not after.is_file():
            raise MediaError("decode", f"The video could not be decoded: {p.stderr.decode('utf-8', 'replace')[-300:]}")
    return {"before": before, "after": after}
