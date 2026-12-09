@echo off
rem Start the offline sentiment demo without leaving anything outside this folder.
setlocal
cd /d "%~dp0"

set "TMP=%~dp0_tmp"
set "TEMP=%~dp0_tmp"
set "GRADIO_TEMP_DIR=%~dp0_tmp"
set "HF_HOME=%~dp0_tmp\hf"
set "XDG_CACHE_HOME=%~dp0_tmp\cache"
set "MPLCONFIGDIR=%~dp0_tmp\mpl"
set "TORCH_HOME=%~dp0_tmp\torch"
set "PIP_CACHE_DIR=%~dp0_tmp\pip"
set "PYTHONIOENCODING=utf-8"

if not exist "%~dp0_tmp" mkdir "%~dp0_tmp" >nul 2>&1
if not exist "%~dp0logs" mkdir "%~dp0logs" >nul 2>&1

set "PYW="
if defined SENTIMENT_PYTHON set "PYW=%SENTIMENT_PYTHON%"
if exist "E:\mlenv\python311\pythonw.exe" set "PYW=E:\mlenv\python311\pythonw.exe"
if not defined PYW if exist "E:\mlenv\python311\python.exe" set "PYW=E:\mlenv\python311\python.exe"
if not defined PYW for /f "delims=" %%i in ('where pythonw 2^>nul') do if not defined PYW set "PYW=%%i"
if not defined PYW for /f "delims=" %%i in ('where python 2^>nul') do if not defined PYW set "PYW=%%i"
if not defined PYW (
    echo [demo] python not found. Install Python 3.11, then: pip install -r requirements.txt
    pause
    exit /b 1
)

start "" /min "%PYW%" "%~dp0app.py" --auto
exit /b 0