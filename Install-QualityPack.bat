@echo off
rem Installs the optional neural models (Demucs, BS/MelBand RoFormer, MDX, de-reverb) into the Nyxora environment.
rem GTX 10xx / 16xx (Pascal/Turing) cards need the CUDA 12.6 build of PyTorch; newer cards can use it too.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" ( echo Run Start-Nyxora.bat once first. & pause & goto :eof )
nvidia-smi >nul 2>&1
if %errorlevel%==0 (
  echo NVIDIA GPU found: installing PyTorch with CUDA 12.6...
  "%PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126 || goto :err
) else (
  echo No NVIDIA GPU: installing CPU PyTorch...
  "%PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu || goto :err
)
"%PY%" -m pip install "demucs>=4.0.1" "audio-separator[gpu]>=0.30" || goto :err
"%PY%" -m nyxora info
echo Quality Pack installed. Models download automatically on first use.
pause
goto :eof
:err
echo Installation failed. Use the Logs button in Nyxora to copy details.
pause
