#!/usr/bin/env bash
# Start the FloodVision dashboard at http://localhost:8000
set -e
cd "$(dirname "$0")"
pip install -q -r requirements.txt
python3 backend/server.py --port 8000
