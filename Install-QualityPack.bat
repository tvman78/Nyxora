@echo off
rem Installs the optional neural models (Demucs, BS/MelBand RoFormer, MDX, de-reverb) into the Nyxora environment.
rem GTX 10xx / 16xx (Pascal/Turing) cards need the CUDA 12.6 build of PyTorch; newer cards can use it too.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" ( echo Run Start-Nyxora.bat once first. & pause & goto :eof )
set INDEX=https://download.pytorch.org/whl/cpu
nvidia-smi >nul 2>&1
if %errorlevel%==0 set INDEX=https://download.pytorch.org/whl/cu126
echo Installing PyTorch from %INDEX% (about 2.6 GB for the GPU build)...
"%PY%" -m pip install --resume-retries 20 --timeout 60 torch torchaudio --index-url %INDEX% || goto :err
rem Pin the installed torch so the model packages cannot replace it with a CPU-only build.
"%PY%" -m pip freeze | findstr /b /i "torch== torchaudio==" > "%TEMP%\nyxora-torch-pin.txt"
"%PY%" -m pip install -c "%TEMP%\nyxora-torch-pin.txt" --extra-index-url %INDEX% "demucs>=4.0.1" "audio-separator[gpu]>=0.30" audioread || goto :err
"%PY%" -m nyxora info
echo Quality Pack installed. Models download automatically on first use.
pause
goto :eof
:err
echo Installation failed. Use the Logs button in Nyxora to copy details.
pause
