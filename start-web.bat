@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:7860
".venv-svg-win\Scripts\python.exe" -X utf8 server.py
