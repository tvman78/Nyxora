# Builds the self-contained engine runtime used by the installer:
#   build\runtime\python.exe            embeddable CPython 3.12 (same version as the dev venv)
#   build\runtime\Lib\site-packages      numpy, scipy, soundfile, ffmpeg, FastAPI, pip and the nyxora package
# The Quality Pack is NOT bundled; the app installs it on demand into %LOCALAPPDATA%\Nyxora\qp.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root "build"
$runtime = Join-Path $build "runtime"
$zip = Join-Path $build "python-embed.zip"
$py = Join-Path $root ".venv\Scripts\python.exe"
$pyVersion = "3.12.10"

if (-not (Test-Path $zip)) {
    Write-Host "Downloading embeddable Python $pyVersion..."
    Invoke-WebRequest "https://www.python.org/ftp/python/$pyVersion/python-$pyVersion-embed-amd64.zip" -OutFile $zip -UseBasicParsing
}
if (Test-Path $runtime) { Remove-Item -Recurse -Force $runtime }
Expand-Archive $zip -DestinationPath $runtime

# Enable site-packages in the embedded interpreter.
$pth = Get-ChildItem $runtime -Filter "python*._pth" | Select-Object -First 1
@("python312.zip", ".", "Lib\site-packages", "import site") | Set-Content $pth.FullName -Encoding ascii

$site = Join-Path $runtime "Lib\site-packages"
New-Item -ItemType Directory -Force $site | Out-Null
Write-Host "Installing engine dependencies..."
& $py -m pip install --disable-pip-version-check --no-warn-script-location --target $site `
    pip numpy scipy soundfile imageio-ffmpeg fastapi "uvicorn[standard]" python-multipart `
    -c (Join-Path $PSScriptRoot "..\engine\runtime-constraints.txt")
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
Write-Host "Copying the nyxora engine package..."
Copy-Item -Recurse (Join-Path $root "engine\nyxora") (Join-Path $site "nyxora")
# Drop the dev tree's bytecode: it can hold modules that no longer exist. compileall below rebuilds it from the sources.
Get-ChildItem (Join-Path $site "nyxora") -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force

# Trim files the app never needs at runtime.
Get-ChildItem $site -Recurse -Directory -Include "__pycache__", "tests" -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notmatch "\\nyxora\\" } | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem $site -Directory -Filter "bin" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force

# Pre-compile bytecode so the first launch does not spend ~20 s compiling.
& (Join-Path $runtime "python.exe") -I -m compileall -q -j 0 $site | Out-Null

# Smoke test the frozen runtime in isolation from the dev environment.
$env:PYTHONNOUSERSITE = "1"
& (Join-Path $runtime "python.exe") -I -c "import nyxora, nyxora.mashup, nyxora.restore, numpy, scipy, soundfile, fastapi, uvicorn, imageio_ffmpeg; print('runtime ok', nyxora.__version__)"
if ($LASTEXITCODE -ne 0) { throw "runtime smoke test failed" }
$size = (Get-ChildItem $runtime -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("Runtime ready: {0:N0} MB" -f $size)
