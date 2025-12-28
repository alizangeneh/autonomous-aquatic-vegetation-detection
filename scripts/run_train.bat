@echo off
setlocal

REM ============================================
REM Training entry point for the project
REM ============================================

echo ============================================
echo Starting training pipeline
echo ============================================

REM Move to project root (one level up from scripts)
cd /d "%~dp0.."

REM Optional: activate virtual environment if exists
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

REM Run training module
python -m src.training.train

REM Deactivate venv if active
if defined VIRTUAL_ENV (
    deactivate
)

echo ============================================
echo Training finished
echo ============================================

endlocal
pause
