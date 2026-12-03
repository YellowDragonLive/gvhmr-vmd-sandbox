@echo off
setlocal
set "ROOT=%~dp0.."
set "PY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [ERROR] Sandbox Python not found: %PY%
  exit /b 2
)
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH=%ROOT%;%ROOT%\src;%ROOT%\vendor\GVHMR"
"%PY%" "%ROOT%\src\gvhmr_vmd_cli.py" %*
exit /b %ERRORLEVEL%
