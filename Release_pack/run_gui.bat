@echo off
setlocal

set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Missing local environment: %ROOT%.venv
    echo Please run setup_env.bat or setup_env_gpu.bat first.
    exit /b 1
)

"%PY%" "%ROOT%app\gui.py"
exit /b %ERRORLEVEL%
