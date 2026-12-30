@echo off
chcp 65001 >nul
setlocal

REM ========== 1. 检查运行环境 ==========
pushd "%~dp0.." || exit /b 1
set "PYTHONUTF8=1"
call "%~dp0_find_python.cmd"
if errorlevel 1 (
    popd
    if "%CI%"=="" if "%NO_PAUSE%"=="" pause
    exit /b 1
)

REM ========== 2. 启动内外参联合标定 ==========
"%PY%" -B -u "src\pipeline\run_all.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo [错误] 标定未完成，请查看上方提示。
popd
if "%~1"=="" if "%CI%"=="" if "%NO_PAUSE%"=="" pause
exit /b %RC%
