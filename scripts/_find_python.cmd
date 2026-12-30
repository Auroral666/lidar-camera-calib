@echo off
REM Locate a Python 3.10+ interpreter with numpy, opencv-python, and scipy without hardcoded paths.
set "PY="

if defined CALIB_PYTHON (
    if exist "%CALIB_PYTHON%" set "PY=%CALIB_PYTHON%"
)

if not defined PY (
    if exist "%~dp0..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
)

if not defined PY (
    for /f "delims=" %%I in ('where conda 2^>nul') do (
        if not defined PY (
            if exist "%%~dpI..\envs\test_env\python.exe" set "PY=%%~dpI..\envs\test_env\python.exe"
        )
    )
)

if not defined PY (
    for /f "delims=" %%P in ('powershell -NoProfile -Command "$c = @((Get-Command python -EA SilentlyContinue).Source) + (Get-ChildItem -Path C:\anaconda*,D:\anaconda*,E:\anaconda*,F:\anaconda* -Filter python.exe -Recurse -Depth 3 -EA SilentlyContinue | Select-Object -ExpandProperty FullName); foreach($p in $c){ if($p -and (Test-Path $p)){ & $p -B -c 'import cv2,numpy,scipy' 2>$null; if($LASTEXITCODE -eq 0){ Write-Output $p; break } } }"') do (
        if not defined PY set "PY=%%P"
    )
)

if not defined PY (
    echo [错误] 未找到包含 numpy、opencv-python、scipy 的 Python 环境。
    echo 请先执行 pip install -r requirements.txt，或设置环境变量 CALIB_PYTHON 指向对应的 python.exe。
    exit /b 1
)
exit /b 0
