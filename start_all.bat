@echo off
setlocal

cd /d "%~dp0"

echo =========================================
echo STARTING IDS SYSTEM
echo =========================================
echo.

REM Clean old files
if exist cleanup.bat (
    call cleanup.bat >nul 2>&1
)

REM Start Flask UI only once
echo Starting Flask UI...
start "IDS_FLASK_UI" cmd /k python app.py

REM Wait for Flask
timeout /t 4 >nul

REM Open browser once
start "" http://127.0.0.1:5000

REM Run pipeline in SAME window
:loop
echo.
echo =========================================
echo RUNNING IDS PIPELINE
echo =========================================

python live_capture_to_csv.py
if errorlevel 1 (
    echo [ERROR] live_capture_to_csv.py failed
    timeout /t 5 >nul
    goto loop
)

python live_flow_to_nslkdd.py
if errorlevel 1 (
    echo [ERROR] live_flow_to_nslkdd.py failed
    timeout /t 5 >nul
    goto loop
)

python realtime_ids.py
if errorlevel 1 (
    echo [ERROR] realtime_ids.py failed
    timeout /t 5 >nul
    goto loop
)

echo.
echo [INFO] One cycle completed successfully.
echo [INFO] Waiting 5 seconds...
timeout /t 5 >nul
goto loop