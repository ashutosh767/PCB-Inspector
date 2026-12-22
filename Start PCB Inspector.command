#!/bin/bash
# Double-click to start the app (after the one-time setup in START_HERE.md).
cd "$(dirname "$0")"
source env/bin/activate 2>/dev/null || { echo "Run the one-time setup first (START_HERE.md, step 3)."; read -p "Press Enter to close"; exit 1; }
python aoi_app.py
