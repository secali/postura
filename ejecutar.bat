@echo off
setlocal EnableExtensions
set "SCRIPT_DIR=%~dp0"
set "PYTHON_EXE=%SCRIPT_DIR%.venv\Scripts\python.exe"
set "PYTHONW_EXE=%SCRIPT_DIR%.venv\Scripts\pythonw.exe"

if not exist "%PYTHON_EXE%" (
    echo No se encontro el entorno virtual en "%SCRIPT_DIR%.venv".
    echo Crealo e instala las dependencias con:
    echo   py -m venv .venv
    echo   .venv\Scripts\pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

set "USE_CONSOLE=0"
for %%A in (%*) do (
    if /I "%%~A"=="--headless" set "USE_CONSOLE=1"
    if /I "%%~A"=="-h" set "USE_CONSOLE=1"
    if /I "%%~A"=="--help" set "USE_CONSOLE=1"
)

if "%USE_CONSOLE%"=="1" (
    "%PYTHON_EXE%" "%SCRIPT_DIR%postura.py" %*
    exit /b %ERRORLEVEL%
)

if exist "%PYTHONW_EXE%" (
    start "" "%PYTHONW_EXE%" "%SCRIPT_DIR%postura.py" %*
    exit /b 0
)

"%PYTHON_EXE%" "%SCRIPT_DIR%postura.py" %*
