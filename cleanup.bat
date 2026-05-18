@echo off
cd /d "%~dp0"

echo =========================================
echo CLEANING IDS FILES
echo =========================================

REM prediction files
if exist prediction_output.csv del /f /q prediction_output.csv >nul 2>&1
if exist attack_only.csv del /f /q attack_only.csv >nul 2>&1
if exist live_input.csv del /f /q live_input.csv >nul 2>&1

REM flow + pcap
if exist pcap_input del /f /q pcap_input\*.pcap >nul 2>&1
if exist flow_output del /f /q flow_output\*.csv >nul 2>&1

REM 🔥 IMPORTANT: reset state
if exist realtime_state.json del /f /q realtime_state.json >nul 2>&1

echo Cleanup done ✔