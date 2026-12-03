@echo off
chcp 65001 >nul
title Nyxora - Publishing update
cd /d "%~dp0"
rem One-click release: bumps the version, builds the engine runtime and the Windows installer,
rem pushes the code and publishes a GitHub release that installed apps update from.
rem Optional argument: an explicit version, e.g. Publish-Update.bat 0.2.0

set "NODE=%~dp0.tools\node\node.exe"
set "PATH=%~dp0.tools\node;%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
where gh >nul 2>nul || ( echo  [!] GitHub CLI not found. & pause & exit /b 1 )
where git >nul 2>nul || ( echo  [!] Git not found. & pause & exit /b 1 )
if not exist "%NODE%" ( echo  [!] .tools\node\node.exe not found. & pause & exit /b 1 )
gh auth status >nul 2>nul || ( echo  GitHub sign-in required, opening the browser... & gh auth login --hostname github.com --git-protocol https --web )

echo  [1/6] Running tests...
".venv\Scripts\python.exe" -m pytest -q engine || ( echo  [!] Tests failed, nothing was published. & pause & exit /b 1 )

echo  [2/6] Bumping the version number...
for /f "delims=" %%v in ('"%NODE%" scripts\bump.mjs %1') do set VER=%%v
echo        New version: %VER%

echo  [3/6] Building the engine runtime...
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-runtime.ps1 || ( echo  [!] Runtime build failed. & pause & exit /b 1 )

echo  [4/6] Pushing the code to GitHub...
git add -A
git commit -q -m "Nyxora v%VER%"
git tag v%VER%
git push -q origin HEAD --tags || ( echo  [!] Could not push the code. & pause & exit /b 1 )

echo  [5/6] Building the installer and publishing...
for /f "delims=" %%t in ('gh auth token') do set GH_TOKEN=%%t
set CSC_IDENTITY_AUTO_DISCOVERY=false
pushd app\desktop
"%NODE%" node_modules\electron-builder\cli.js --win nsis --x64 --publish always
set ERR=%errorlevel%
popd
set GH_TOKEN=
if not "%ERR%"=="0" ( echo  [!] Publishing failed. & pause & exit /b 1 )

echo  [6/6] Writing the release notes...
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\release-notes.ps1 -Tag v%VER% -Out build\release-notes.md
gh release edit v%VER% --repo tvman78/Nyxora --title "Nyxora v%VER%" --notes-file build\release-notes.md --draft=false --latest

echo.
echo  Nyxora v%VER% is live. Installed Windows apps will update automatically.
echo  https://github.com/tvman78/Nyxora/releases
pause
