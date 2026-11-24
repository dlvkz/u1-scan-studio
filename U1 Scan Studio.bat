@echo off
rem U1 Scan Studio: desktop window (pywebview) + local backend on 127.0.0.1:8765. Run setup.bat once first.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" ( echo Run setup.bat first. & pause & exit /b 1 )
start "" ".venv\Scripts\pythonw.exe" app\desktop.py
