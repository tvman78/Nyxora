"""Command line: python -m nyxora {serve,run,info,presets}."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__, logs
from .config import paths


def _progress(frac: float, msg: str = "") -> None:
    bar = int(frac * 30)
    sys.stdout.write(f"\r  [{'#' * bar}{'.' * (30 - bar)}] {frac * 100:5.1f}% {msg[:40]:<40}")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nyxora", description="Nyxora audio engine")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="start the local engine API + web UI")
    s.add_argument("--port", type=int, default=47800)
    s.add_argument("--open", action="store_true", help="open the UI in the browser")

    r = sub.add_parser("run", help="process files")
    r.add_argument("files", nargs="+")
    r.add_argument("--preset")
    r.add_argument("--workflow", choices=["vocals", "speech", "stems", "tools"])
    r.add_argument("--mode", choices=["fast", "balanced", "max"])
    r.add_argument("--model")
    r.add_argument("--stems", help="comma separated, e.g. vocals,instrumental")
    r.add_argument("--format", default=None)
    r.add_argument("--bits", default=None, help="source|16|24|32|float")
    r.add_argument("--sr", default=None, help="source or a rate like 48000")
    r.add_argument("--out")
    r.add_argument("--name", help='naming template, e.g. "{name}_{stem}_{mode}"')
    r.add_argument("--bass", type=float)
    r.add_argument("--speed", type=float)
    r.add_argument("--keep-pitch", action="store_true")
    r.add_argument("--reverb", type=float, help="reverb mix 0..1")
    r.add_argument("--denoise", type=float)
    r.add_argument("--normalize", choices=["off", "peak", "lufs"])
    r.add_argument("--target", type=float)

    sub.add_parser("info", help="hardware and model status")
    sub.add_parser("presets", help="list presets")
    args = ap.parse_args(argv)
    logs.setup()
    paths.ensure()

    if args.cmd == "serve":
        from .server import serve

        serve(args.port, args.open)
        return 0
    if args.cmd == "info":
        from .hardware import detect
        from .separation.registry import available_backends

        print(json.dumps({"hardware": detect().to_dict(), "models": available_backends()}, indent=2))
        return 0
    if args.cmd == "presets":
        from .settings import PRESETS

        for k, v in PRESETS.items():
            print(f"{k:20} {v['label']}")
        return 0

    from . import pipeline
    from .settings import JobSettings, preset

    over: dict = {"post": {}, "export": {}}
    for key, val in (("workflow", args.workflow), ("mode", args.mode), ("model", args.model),
                     ("output_dir", args.out), ("naming", args.name)):
        if val is not None:
            over[key] = val
    if args.stems:
        over["stems"] = [x.strip() for x in args.stems.split(",") if x.strip()]
    for key, val in (("format", args.format), ("bit_depth", args.bits), ("sample_rate", args.sr)):
        if val is not None:
            over["export"][key] = val
    for key, val in (("bass_db", args.bass), ("speed", args.speed), ("reverb_mix", args.reverb),
                     ("denoise", args.denoise), ("normalize", args.normalize),
                     ("normalize_target", args.target)):
        if val is not None:
            over["post"][key] = val
    if args.keep_pitch:
        over["post"]["keep_pitch"] = True
    settings = preset(args.preset, over) if args.preset else JobSettings.from_dict(over)
    failures = 0
    for i, f in enumerate(args.files, 1):
        print(f"[{i}/{len(args.files)}] {f}")
        try:
            res = pipeline.run(f, settings, progress=_progress, index=i)
        except Exception as exc:
            failures += 1
            print(f"\n  failed: {exc}")
            continue
        print()
        for o in res.outputs:
            print(f"  {o.stem:12} {'skipped (empty)' if o.skipped else o.path}")
        for n in res.notes:
            print(f"  note: {n}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
