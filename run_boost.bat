@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
echo Treinamento intensivo (~7 minutos)...
python train_boost.py
pause
