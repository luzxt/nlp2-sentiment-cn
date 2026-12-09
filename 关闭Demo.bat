@echo off
rem Stop the offline sentiment demo (taskkill first, then a PowerShell fallback).
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PS=powershell -NoProfile -ExecutionPolicy Bypass -Command"
set "ALIVE="

for %%P in (7860 7861 7862 7863 7864 7865 7866 7867 7868 7869 7870 7871 7872 7873 7874 7875 7876 7877 7878 7879 7880) do (
    for /f "tokens=1,2,4,5" %%a in ('netstat -ano ^| findstr /C:":%%P"') do (
        if /i "%%c"=="LISTENING" (
            echo [stop] port %%P pid %%d
            taskkill /F /PID %%d /T >nul 2>&1
            %PS% "Stop-Process -Id %%d -Force -ErrorAction SilentlyContinue" >nul 2>&1
        )
    )
)

if exist "logs\demo.pid" (
    set /p DPID=<"logs\demo.pid"
    if defined DPID (
        echo [stop] pid file !DPID!
        taskkill /F /PID !DPID! /T >nul 2>&1
        %PS% "Stop-Process -Id !DPID! -Force -ErrorAction SilentlyContinue" >nul 2>&1
    )
    del /q "logs\demo.pid" >nul 2>&1
)

if exist "%SystemRoot%\System32\wbem\wmic.exe" (
    for /f "skip=1 tokens=1" %%p in ('wmic process where "name='pythonw.exe' and commandline like '%%app.py%%'" get processid 2^>nul') do (
        if not "%%p"=="" taskkill /F /PID %%p /T >nul 2>&1
    )
    for /f "skip=1 tokens=1" %%p in ('wmic process where "name='python.exe' and commandline like '%%app.py%%'" get processid 2^>nul') do (
        if not "%%p"=="" taskkill /F /PID %%p /T >nul 2>&1
    )
)

timeout /t 1 /nobreak >nul 2>&1
for %%P in (7860 7861 7862 7863 7864 7865 7866 7867 7868 7869 7870 7871 7872 7873 7874 7875 7876 7877 7878 7879 7880) do (
    netstat -ano | findstr /C:":%%P" | findstr /I "LISTENING" >nul && set "ALIVE=%%P"
)
if defined ALIVE (echo stop FAILED - still listening on port %ALIVE%) else (echo demo stopped)
endlocal
exit /b 0
