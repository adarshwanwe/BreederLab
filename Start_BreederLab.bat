@echo off
REM ============================================================
REM  BreederLab launcher for Windows
REM  Double-click this file. The first run installs everything
REM  (needs internet, about 5 minutes); later runs start in seconds.
REM ============================================================
title BreederLab
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto run

echo.
echo  First run: setting up BreederLab (this happens only once)...
echo.
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY goto nopython

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if errorlevel 1 goto oldpython

%PY% -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo.
echo  Setup complete.

:run
echo.
echo  Starting BreederLab... your browser will open at http://localhost:8501
echo  Keep this window open while you work. Close it to stop BreederLab.
echo.
".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py
pause
exit /b 0

:nopython
echo  Python was not found.
echo  Install Python 3.11 or newer from https://www.python.org/downloads/
echo  and tick "Add python.exe to PATH" on the first installer screen.
echo  Then double-click this file again.
pause
exit /b 1

:oldpython
echo  Your Python is older than 3.11. Install Python 3.11 or newer from
echo  https://www.python.org/downloads/ and double-click this file again.
pause
exit /b 1

:failed
echo.
echo  Setup failed (see the messages above). Check your internet connection,
echo  delete the ".venv" folder inside BreederLab, and double-click this file again.
if exist ".venv" echo  (A partial ".venv" folder was left behind - delete it before retrying.)
pause
exit /b 1
