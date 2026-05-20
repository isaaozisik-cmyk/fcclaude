#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python3 -m pip install -r requirements.txt
python3 -m uvicorn portal_app:APP --host 0.0.0.0 --port "${PORT:-8000}" --proxy-headers
