@echo off
setlocal enabledelayedexpansion
chcp 65001 >NUL

cd /d "%~dp0..\.."

set "CONFIG_PATH=%~1"
if "%CONFIG_PATH%"=="" set "CONFIG_PATH=attention_smelling2\configs\config.yaml"

set "SEED=%~2"
if "%SEED%"=="" set "SEED=42"

for /f "tokens=2 delims==" %%I in ('wmic os get localdatetime /value') do set datetime=%%I
set "TIMESTAMP=%datetime:~0,8%_%datetime:~8,6%"

python -m attention_smelling2.main --config "%CONFIG_PATH%" --seed "%SEED%" --run-id "%TIMESTAMP%"
