@echo off
cd /d "%~dp0.."

echo >>> Iniciando configuracao do ambiente na raiz: %CD%

REM 1. Cria o ambiente virtual
IF NOT EXIST ".venv" (
    echo >>> Criando ambiente virtual .venv...
    python -m venv .venv
) ELSE (
    echo >>> Ambiente virtual ja existe.
)

REM 2. Ativa o ambiente
call .venv\Scripts\activate

REM 3. Atualiza ferramentas
echo >>> Atualizando pip...
python -m pip install --upgrade pip setuptools wheel

REM 4. Instala dependencias
IF EXIST "requirements.txt" (
    echo >>> Instalando dependencias...
    pip install -r requirements.txt
) ELSE (
    echo ERRO: Arquivo requirements.txt nao encontrado!
    pause
    exit /b 1
)

echo.
echo >>> Configuracao concluida!
echo >>> Para ativar o ambiente futuramente, use:
echo     .venv\Scripts\activate
echo.
pause