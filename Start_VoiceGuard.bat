@echo off
title VoiceGuard
cd /d "%~dp0"
python src\run_voiceguard.py --actions %*
echo.
pause
