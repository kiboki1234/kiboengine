@echo off
rem Abre la aplicacion de escritorio. Sin consola: los errores quedan en app.log
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PY%" set "PY=pythonw.exe"
set "PYTHONPATH=%~dp0."
set "PYTHONUTF8=1"
start "" "%PY%" -B -m kiboengine.app %*
