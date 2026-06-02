@echo off
chcp 65001 >nul
title IA Inadimplencia - Treino Rapido
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo Execute setup.bat primeiro.
    call "%~dp0setup.bat"
    exit /b 1
)

venv\Scripts\python.exe train.py --rapido
pause
