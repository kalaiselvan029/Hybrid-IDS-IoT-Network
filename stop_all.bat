@echo off
setlocal

cd /d "%~dp0"

echo =========================================
echo STOPPING IDS SYSTEM
echo =========================================
echo.

taskkill /FI "WINDOWTITLE eq IDS_FLASK_UI" /T /F >nul 2>&1
taskkill /F /IM tshark.exe >nul 2>&1
taskkill /F /IM dumpcap.exe >nul 2>&1
taskkill /F /IM java.exe >nul 2>&1
taskkill /F /IM python.exe >nul 2>&1
taskkill /F /IM pythonw.exe >nul 2>&1

echo.
echo IDS system stopped successfully.
echo =========================================
pause