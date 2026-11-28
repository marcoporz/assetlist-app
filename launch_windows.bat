@echo off
REM AssetList Launcher for Windows

cd /d "%~dp0"

REM Check for .venv
if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
)

REM Activate venv
call .venv\Scripts\activate.bat

REM Install/update deps
echo Checking dependencies...
pip install -q -r requirements.txt

REM Check ffmpeg
where ffmpeg >nul 2>nul
if %errorlevel% neq 0 (
    echo.
    echo ⚠️  ffmpeg non trovato nel PATH.
    echo    Installa da https://ffmpeg.org/download.html
    echo    Oppure con Chocolatey: choco install ffmpeg
    echo    Oppure con Scoop: scoop install ffmpeg
    echo.
    pause
    exit /b 1
)

REM Launch GUI
echo 🚀 Avvio AssetList GUI...
python run.py

pause