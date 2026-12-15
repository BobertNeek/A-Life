@echo off
setlocal
uv run --script "%~dp0colab\play.py" %*
if errorlevel 1 (
    echo Colab launch failed. Check the error above.
    pause
    exit /b 1
)
