@echo off
setlocal

set "ROOT=%~dp0"
set "PYTHON=python"

%PYTHON% -m venv "%ROOT%.venv"
if errorlevel 1 exit /b %ERRORLEVEL%

"%ROOT%.venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b %ERRORLEVEL%

"%ROOT%.venv\Scripts\python.exe" -m pip uninstall -y onnxruntime onnxruntime-gpu
if errorlevel 1 exit /b %ERRORLEVEL%

"%ROOT%.venv\Scripts\python.exe" -m pip install -r "%ROOT%app\requirements-gpu.txt"
if errorlevel 1 exit /b %ERRORLEVEL%

"%ROOT%.venv\Scripts\python.exe" "%ROOT%app\check_gpu.py"
exit /b %ERRORLEVEL%
