@echo off
REM Start the FloodVision dashboard at http://localhost:8000
cd /d %~dp0
pip install -q -r requirements.txt
python backend\server.py --port 8000
pause
