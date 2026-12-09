#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -d "venv" ]; then
  echo "Creating Python virtual environment..."
  python3 -m venv venv
fi

source venv/bin/activate
pip install -r requirements.txt

echo "Starting PostureGuard AI Python Server on http://localhost:8000 ..."
uvicorn main:app --host 0.0.0.0 --port 8000
