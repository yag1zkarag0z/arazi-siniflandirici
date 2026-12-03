@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto hata
)
".venv\Scripts\python.exe" -c "import streamlit, torch, PIL, pandas, altair, sklearn" >nul 2>&1
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto hata
)
".venv\Scripts\python.exe" -m streamlit run app.py
if not errorlevel 1 exit /b 0

:hata
pause
exit /b 1
