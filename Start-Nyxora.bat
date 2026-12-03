@echo off
rem Starts the Nyxora engine and opens the UI in the default browser (development launcher).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating Python environment...
  python -m venv .venv || goto :err
  ".venv\Scripts\python.exe" -m pip install -e engine[dev] || goto :err
)
".venv\Scripts\python.exe" -m nyxora serve --open
goto :eof
:err
echo Setup failed. Install Python 3.10+ from python.org and try again.
pause
