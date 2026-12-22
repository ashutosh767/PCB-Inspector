#!/bin/bash
# Double-click to open the PCB Inspector website with the live Inspect and Datasets pages.
cd "$(dirname "$0")"
source env/bin/activate 2>/dev/null || { echo "Run the one-time setup first (START_HERE.md, step 3)."; read -p "Press Enter to close"; exit 1; }
python showcase/server.py || read -p "Press Enter to close"
