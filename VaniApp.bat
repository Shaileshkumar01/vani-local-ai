@echo off
title Vani Voice AI — Starting GPU Engine...
cd /d "%~dp0"
echo ============================================================
echo   VANI — Real-Time Local Edge Voice-to-Voice AI
echo   Warming up CUDA GPU models (VAD + Whisper + Qwen + Kokoro)
echo   The Vani Desktop Window will open in ~10 seconds...
echo ============================================================
call "%~dp0run.bat" app %*
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Vani exited with error code %ERRORLEVEL%.
    pause
)
