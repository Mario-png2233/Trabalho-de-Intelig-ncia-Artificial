@echo off
chcp 65001 >nul
title Configurar IA - Trabalho_IA
cd /d "%~dp0"

echo.
echo ============================================
echo   CONFIGURACAO INICIAL DO PROJETO
echo ============================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Python nao encontrado.
    echo Instale Python 3.10+ em https://www.python.org/downloads/
    echo Marque a opcao "Add Python to PATH" na instalacao.
    pause
    exit /b 1
)

echo [1/3] Criando ambiente virtual...
if exist "venv" (
    echo       Pasta venv ja existe. Tentando usar...
) else (
    python -m venv venv
    if errorlevel 1 (
        echo [ERRO] Falha ao criar venv. Feche o OneDrive/antivirus e tente de novo.
        pause
        exit /b 1
    )
)

if not exist "venv\Scripts\python.exe" (
    echo [ERRO] venv\Scripts\python.exe nao encontrado.
    echo Exclua a pasta "venv" manualmente e rode setup.bat novamente.
    pause
    exit /b 1
)

echo [2/3] Instalando dependencias (pode demorar 2-5 min)...
venv\Scripts\python.exe -m pip install --upgrade pip -q
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERRO] Falha ao instalar dependencias.
    pause
    exit /b 1
)

echo [3/3] Treinando modelos (rapido, ~30 segundos)...
venv\Scripts\python.exe train.py --rapido
if errorlevel 1 (
    echo [ERRO] Falha no treinamento.
    pause
    exit /b 1
)

echo.
echo ============================================
echo   CONFIGURACAO CONCLUIDA!
echo   Agora use: run_app.bat
echo ============================================
pause
