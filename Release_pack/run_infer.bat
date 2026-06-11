@echo off
setlocal

set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Missing local environment: %ROOT%.venv
    echo Please run setup_env.bat or setup_env_gpu.bat first.
    exit /b 1
)

if "%~1"=="" goto usage

set "INPUT_PATH=%~1"
set "OUTPUT_DIR=%~2"
if "%OUTPUT_DIR%"=="" set "OUTPUT_DIR=%ROOT%outputs"
set "DEVICE=%~3"
if "%DEVICE%"=="" set "DEVICE=cpu"
set "TILE_BATCH_SIZE=%~4"
if "%TILE_BATCH_SIZE%"=="" set "TILE_BATCH_SIZE=4"
set "MODEL=%ROOT%model\quality_15ms_best_batched.onnx"
if not exist "%MODEL%" set "MODEL=%ROOT%model\quality_15ms_best.onnx"

"%PY%" "%ROOT%app\infer_onnx.py" "%INPUT_PATH%" --output-dir "%OUTPUT_DIR%" --recursive --model "%MODEL%" --device "%DEVICE%" --tile-batch-size "%TILE_BATCH_SIZE%"
exit /b %ERRORLEVEL%

:usage
echo Usage:
echo   run_infer.bat INPUT_IMAGE_OR_DIR [OUTPUT_DIR] [cpu^|gpu] [TILE_BATCH_SIZE]
echo.
echo Examples:
echo   run_infer.bat test_data outputs
echo   run_infer.bat test_data outputs gpu 8
echo   run_infer.bat test_data\001_case\originals outputs
exit /b 1
