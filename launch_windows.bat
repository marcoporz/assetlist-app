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
    echo ⚠️  ffmpeg not found in PATH.
    echo    Install from https://ffmpeg.org/download.html
    echo    Or with Chocolatey: choco install ffmpeg
    echo    Or with Scoop: scoop install ffmpeg
    echo.
    pause
    exit /b 1
)

REM Launch GUI
echo 🚀 Starting AssetList GUI...
python run.py

pause