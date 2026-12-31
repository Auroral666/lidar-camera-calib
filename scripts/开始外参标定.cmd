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

REM ========== 2. 依次运行相机-激光、双激光与毫米波-激光外参标定 ==========
echo ========== 1. 运行 EM4 - 相机外参标定（使用自标定内参） ==========
"%PY%" -B -u "src\extrinsic\lidar_camera\calibrate.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :fail

echo.
echo ========== 2. 运行 LARK2 - EM4 双激光雷达外参标定 ==========
"%PY%" -B -u "src\extrinsic\lidar_lidar\calibrate.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :fail

echo.
echo ========== 3. 汇总双激光雷达七包评测 ==========
"%PY%" -B -u "src\extrinsic\lidar_lidar\benchmark.py"
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :fail

echo.
echo ========== 4. 运行 ALTOS_V4 - EM4 毫米波与激光雷达外参标定 ==========
"%PY%" -B -u "src\extrinsic\radar_lidar\calibrate.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :fail

echo.
echo ========== 完成情况: 外参标定全部完成 ==========
popd
if "%~1"=="" if "%CI%"=="" if "%NO_PAUSE%"=="" pause
exit /b 0

:fail
echo [错误] 外参标定中止，退出码 %RC%。
popd
if "%~1"=="" if "%CI%"=="" if "%NO_PAUSE%"=="" pause
exit /b %RC%
