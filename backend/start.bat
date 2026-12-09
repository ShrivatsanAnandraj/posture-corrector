@echo off
echo ============================================================
echo   PostureGuard AI - Team 9's Posture Corrector (Python AI)
echo ============================================================
cd /d "%~dp0"

if not exist venv (
    echo Creating Python virtual environment...
    python -m venv venv
)

call venv\Scripts\activate.bat
echo Installing Python dependencies (first run may take 1-2 mins)...
pip install -r requirements.txt

echo.
echo Starting Python YOLOv8-Pose Tracking Server on http://localhost:8000 ...
echo Keep this window open while using the PostureGuard AI website!
uvicorn main:app --host 0.0.0.0 --port 8000
pause
