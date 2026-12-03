@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 exit /b 1
)

".venv\Scripts\python.exe" -c "import fastapi, rasterio, torch, uvicorn" >nul 2>&1
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r requirements-map.txt
  if errorlevel 1 exit /b 1
)

pushd web
if not exist "node_modules\vite\package.json" (
  call npm.cmd ci
  if errorlevel 1 (popd & exit /b 1)
)
call npm.cmd run build
if errorlevel 1 (popd & exit /b 1)
popd

echo Arazi Siniflandirici: http://127.0.0.1:8784
".venv\Scripts\python.exe" -m uvicorn geo_api:app --host 127.0.0.1 --port 8784
