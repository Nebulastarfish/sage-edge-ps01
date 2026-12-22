@echo off
setlocal
title SAGE-EDGE Mission Control (AICUXORA 2027 Defense PS-01)
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "run_sage_edge.py" %*
) else (
    python "run_sage_edge.py" --setup %*
)

if errorlevel 1 (
    echo.
    echo [SAGE-EDGE] Exited with an error. Press any key to close...
    pause >nul
)
endlocal
