#!/usr/bin/env bash
# Builds the self-contained macOS engine runtime (build/runtime) from a relocatable CPython
# (astral-sh/python-build-standalone). Usage: scripts/build-runtime-mac.sh aarch64-apple-darwin|x86_64-apple-darwin
# Needs GH_TOKEN (or gh auth) to look up the CPython download.
set -euo pipefail
TRIPLE="${1:?target triple required}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"
RUNTIME="$BUILD/runtime"
mkdir -p "$BUILD"
rm -rf "$RUNTIME"

ASSET=$(gh release view --repo astral-sh/python-build-standalone --json assets \
  --jq ".assets[].name | select(test(\"^cpython-3\\\\.12\\\\.[0-9]+\\\\+[0-9]+-${TRIPLE}-install_only\\\\.tar\\\\.gz$\"))" | sort -V | tail -1)
[ -n "$ASSET" ] || { echo "no CPython 3.12 build found for $TRIPLE"; exit 1; }
TAG=$(gh release view --repo astral-sh/python-build-standalone --json tagName --jq .tagName)
echo "Using $ASSET"
curl -fsSL "https://github.com/astral-sh/python-build-standalone/releases/download/$TAG/$ASSET" -o "$BUILD/python.tar.gz"
tar -xzf "$BUILD/python.tar.gz" -C "$BUILD"
mv "$BUILD/python" "$RUNTIME"
PY="$RUNTIME/bin/python3"

# Intel Macs: the newest PyTorch for x86_64 macOS (2.2.x) is built against NumPy 1.x.
EXTRA=()
if [ "$TRIPLE" = "x86_64-apple-darwin" ]; then EXTRA=("numpy<2" "scipy<1.15"); fi

"$PY" -m pip install --disable-pip-version-check --no-warn-script-location --upgrade pip
"$PY" -m pip install --disable-pip-version-check --no-warn-script-location \
  numpy scipy soundfile imageio-ffmpeg fastapi "uvicorn[standard]" python-multipart "${EXTRA[@]}" \
  -c "$ROOT/engine/runtime-constraints.txt"
cp -R "$ROOT/engine/nyxora" "$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/nyxora"

# Trim what the app never needs, then pre-compile so nothing is written inside the signed bundle later.
find "$RUNTIME" -type d \( -name "tests" -o -name "test" -o -name "idle_test" \) -path "*site-packages*" -prune -exec rm -rf {} + || true
rm -rf "$RUNTIME/lib/python3.12/test" "$RUNTIME/lib/python3.12/idlelib" "$RUNTIME/lib/python3.12/tkinter" "$RUNTIME/lib/tcl"* "$RUNTIME/lib/tk"* || true
"$PY" -m compileall -q -j 0 "$RUNTIME/lib/python3.12" >/dev/null || true

PYTHONNOUSERSITE=1 "$PY" -I -c "import nyxora, numpy, scipy, soundfile, fastapi, uvicorn, imageio_ffmpeg; print('runtime ok', nyxora.__version__, numpy.__version__)"
du -sh "$RUNTIME"
