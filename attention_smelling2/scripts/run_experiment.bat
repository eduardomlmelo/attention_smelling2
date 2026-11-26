@echo off
setlocal enabledelayedexpansion

REM --- CORRECAO 1: Forcar UTF-8 para aceitar acentos (Cdigos -> Códigos) ---
chcp 65001 >NUL

REM --- CORRECAO 2: Navegar para a raiz do projeto ---
REM %~dp0 eh o caminho onde este script esta. O ".." sobe um nivel.
cd /d "%~dp0.."

REM ==============================================================================
REM Script de Execucao Reprodutivel (Windows) - VERSAO ACENTOS + CAMINHOS
REM Uso: scripts\run_experiment.bat [caminho_config] [seed]
REM ==============================================================================

REM --- 1. Parametros ---
set "CONFIG_PATH=%~1"
if "%CONFIG_PATH%"=="" set "CONFIG_PATH=configs\config.yaml"

set "SEED=%~2"
if "%SEED%"=="" set "SEED=42"

REM --- 2. Gera Timestamp ---
for /f "tokens=2 delims==" %%I in ('wmic os get localdatetime /value') do set datetime=%%I
set "TIMESTAMP=%datetime:~0,8%_%datetime:~8,6%"

set "RESULTS_DIR=results\%TIMESTAMP%"

echo ========================================================
echo RUN ID: %TIMESTAMP%
echo Config: %CONFIG_PATH%
echo Output: %RESULTS_DIR%
echo ========================================================

REM --- 3. Preparacao ---
if not exist "%RESULTS_DIR%" mkdir "%RESULTS_DIR%"

REM --- 4. Snapshots ---
echo [1/3] Criando snapshot do ambiente...

pip freeze > "%RESULTS_DIR%\requirements_snapshot.txt"
git rev-parse HEAD > "%RESULTS_DIR%\commit_hash.txt" 2>NUL
copy /Y "%CONFIG_PATH%" "%RESULTS_DIR%\config_snapshot.yaml" >NUL

REM --- 5. Execucao ---
echo [2/3] Executando main.py...
echo       (Aguarde... logs salvos em %RESULTS_DIR%\execution.log)

REM O python agora deve encontrar o main.py pois demos o CD para a raiz
python main.py --config "%CONFIG_PATH%" --seed "%SEED%" > "%RESULTS_DIR%\execution.log" 2>&1

REM --- 6. Organizacao ---
echo [3/3] Organizando resultados...

if exist "summary_table.csv" move /Y "summary_table.csv" "%RESULTS_DIR%\" >NUL
if exist "results\run_config.yaml" move /Y "results\run_config.yaml" "%RESULTS_DIR%\run_config_debug.yaml" >NUL

echo ========================================================
echo SUCESSO!
echo Verifique a pasta: %RESULTS_DIR%
echo ========================================================
pause
