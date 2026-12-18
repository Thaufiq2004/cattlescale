#!/usr/bin/env bash
# Mac/Linux one-click launcher. Run:  bash run_app.command
cd "$(dirname "$0")" || exit 1
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
streamlit run app.py
