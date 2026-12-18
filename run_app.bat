@echo off
REM Windows one-click launcher: double-click this file.
cd /d "%~dp0"
if not exist .venv ( py -m venv .venv )
call .venv\Scripts\activate
pip install -q -r requirements.txt
streamlit run app.py
pause
