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

# Cross build (e.g. Apple silicon runtime on an Intel Mac): the target Python cannot run here, so a host
# Python of the exact same CPython release installs target wheels with --platform and pre-compiles.
HOST_TRIPLE="$(uname -m | sed 's/arm64/aarch64/')-apple-darwin"
CROSS=0
if [ "$HOST_TRIPLE" != "$TRIPLE" ]; then
  CROSS=1
  HOST_ASSET="${ASSET/$TRIPLE/$HOST_TRIPLE}"
  echo "Cross build from $HOST_TRIPLE with $HOST_ASSET"
  rm -rf "$BUILD/hostpy"
  curl -fsSL "https://github.com/astral-sh/python-build-standalone/releases/download/$TAG/$HOST_ASSET" -o "$BUILD/hostpy.tar.gz"
  mkdir -p "$BUILD/hostpy" && tar -xzf "$BUILD/hostpy.tar.gz" -C "$BUILD/hostpy"
  HOSTPY="$BUILD/hostpy/python/bin/python3"
fi

# Intel Macs: the newest PyTorch for x86_64 macOS (2.2.x) is built against NumPy 1.x.
EXTRA=()
if [ "$TRIPLE" = "x86_64-apple-darwin" ]; then EXTRA=("numpy<2" "scipy<1.15"); fi

SITE="$RUNTIME/lib/python3.12/site-packages"
if [ "$CROSS" = 1 ]; then
  ARCH="${TRIPLE%%-*}"; [ "$ARCH" = aarch64 ] && ARCH=arm64
  PLATS=()
  for v in 15_0 14_0 13_0 12_0 11_0 10_15 10_13 10_12 10_9; do
    PLATS+=(--platform "macosx_${v}_${ARCH}" --platform "macosx_${v}_universal2")
  done
  "$HOSTPY" -m pip install --disable-pip-version-check --no-warn-script-location --upgrade \
    --target "$SITE" --only-binary=:all: --implementation cp --python-version 3.12 --abi cp312 --abi abi3 --abi none \
    "${PLATS[@]}" --platform any \
    numpy scipy soundfile imageio-ffmpeg fastapi "uvicorn[standard]" python-multipart ${EXTRA[@]+"${EXTRA[@]}"} \
    -c "$ROOT/engine/runtime-constraints.txt"
  rm -rf "$SITE/bin"
  PYC="$HOSTPY"
else
  "$PY" -m pip install --disable-pip-version-check --no-warn-script-location --upgrade pip
  "$PY" -m pip install --disable-pip-version-check --no-warn-script-location \
    numpy scipy soundfile imageio-ffmpeg fastapi "uvicorn[standard]" python-multipart ${EXTRA[@]+"${EXTRA[@]}"} \
    -c "$ROOT/engine/runtime-constraints.txt"
  PYC="$PY"
fi
cp -R "$ROOT/engine/nyxora" "$SITE/nyxora"

# Trim what the app never needs, then pre-compile so nothing is written inside the signed bundle later.
find "$RUNTIME" -type d \( -name "tests" -o -name "test" -o -name "idle_test" \) -path "*site-packages*" -prune -exec rm -rf {} + || true
rm -rf "$RUNTIME/lib/python3.12/test" "$RUNTIME/lib/python3.12/idlelib" "$RUNTIME/lib/python3.12/tkinter" "$RUNTIME/lib/tcl"* "$RUNTIME/lib/tk"* || true
"$PYC" -m compileall -q -j 0 "$RUNTIME/lib/python3.12" >/dev/null || true

if [ "$CROSS" = 1 ]; then
  # Cannot run the target Python here: check every native module is built for the target CPU instead.
  WANT="${TRIPLE%%-*}"; [ "$WANT" = aarch64 ] && WANT=arm64
  BAD=0
  while IFS= read -r -d "" lib; do
    if ! lipo -archs "$lib" 2>/dev/null | grep -qw "$WANT"; then echo "wrong arch: $lib"; BAD=$((BAD + 1)); fi
  done < <(find "$RUNTIME" \( -name "*.so" -o -name "*.dylib" \) -print0)
  echo "native modules not built for $WANT: $BAD"
  [ "$BAD" = 0 ] || exit 1
  ls "$SITE" | grep -E '^(numpy|scipy|soundfile|fastapi|uvicorn|imageio_ffmpeg|nyxora)$'
  du -sh "$RUNTIME"
  exit 0
fi

PYTHONNOUSERSITE=1 "$PY" -I -c "import nyxora, nyxora.mashup, nyxora.restore, numpy, scipy, soundfile, fastapi, uvicorn, imageio_ffmpeg; print('runtime ok', nyxora.__version__, numpy.__version__)"
du -sh "$RUNTIME"
