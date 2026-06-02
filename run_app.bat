@echo off
chcp 65001 >nul
title IA Inadimplencia - Interface Web
cd /d "%~dp0"

echo.
echo Abrindo interface da IA...
echo.

REM Verifica Python do ambiente virtual
if not exist "venv\Scripts\python.exe" (
    echo [AVISO] Ambiente nao configurado. Executando setup...
    call "%~dp0setup.bat"
    if errorlevel 1 exit /b 1
)

REM Treina modelos se ainda nao existirem
if not exist "models\mlp_inadimplencia.pkl" (
    echo [AVISO] Modelos nao encontrados. Treinando...
    venv\Scripts\python.exe train.py --rapido
    if errorlevel 1 (
        echo [ERRO] Treinamento falhou.
        pause
        exit /b 1
    )
)

echo Interface: http://localhost:8501
echo Para fechar: pressione Ctrl+C nesta janela
echo.
start "" "http://localhost:8501"

venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.headless true
if errorlevel 1 (
    echo.
    echo [ERRO] Streamlit nao iniciou. Rode setup.bat primeiro.
    pause
    exit /b 1
)

pause
