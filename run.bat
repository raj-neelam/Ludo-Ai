@echo off
rem Double-click to open the Ludo AI Lab. The first run installs what it needs.
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto check

echo First run: setting up Python packages. This needs the internet once.
where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
if not exist ".venv\Scripts\python.exe" goto nopython

:check
".venv\Scripts\python.exe" -c "import numpy, gymnasium, pygame, numba" >nul 2>nul && goto start
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed

:start
".venv\Scripts\python.exe" -m lab
if errorlevel 1 goto failed
exit /b 0

:nopython
echo.
echo Python was not found. Install Python 3.10 or newer from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" during setup, then run this file again.
pause
exit /b 1

:failed
echo.
echo Something went wrong. The message above says what.
pause
exit /b 1
