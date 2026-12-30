@echo off
cd /d "%~dp0.."
.venv\Scripts\python.exe ui\server.py %*
if errorlevel 1 pause
