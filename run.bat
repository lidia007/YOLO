@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo venv not found. Install dependencies first:
    echo   python -m venv venv
    echo   venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)
"venv\Scripts\python.exe" "%~dp0main.py" %*
echo.
pause
