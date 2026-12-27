@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_windows_production_voxel_package.ps1" -Play %*
if errorlevel 1 (
    echo.
    echo Could not open the Island. See README_PACKAGE.md for recovery steps.
    pause
    exit /b 1
)
