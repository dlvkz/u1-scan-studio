@echo off
rem U1 Scan Studio setup: Python environment + packages (+ shortcuts from a git checkout). See setup.ps1.
title U1 Scan Studio setup
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
if errorlevel 1 pause
