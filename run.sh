#!/usr/bin/env bash
# Start the LigandLab app. First run: ./run.sh --install
set -e
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "Creating virtual environment (.venv)..."
  python3 -m venv .venv
  ./.venv/bin/pip install --upgrade pip
  ./.venv/bin/pip install -r requirements.txt
fi

if [ "$1" == "--install" ]; then
  ./.venv/bin/pip install -r requirements.txt
  shift
fi

echo ""
echo "  Open your browser at:  http://127.0.0.1:8000"
echo ""
exec ./.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
