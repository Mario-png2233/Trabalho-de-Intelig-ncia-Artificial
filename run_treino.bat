@echo off
chcp 65001 >nul
title IA Inadimplencia - Treino Completo
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    call "%~dp0setup.bat"
    exit /b 1
)

echo Treinamento completo (~12 minutos). Aguarde...
venv\Scripts\python.exe train.py
pause
