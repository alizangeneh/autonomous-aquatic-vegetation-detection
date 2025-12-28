@echo off
setlocal

REM ============================================
REM Evaluation and robustness testing entry point
REM ============================================

echo ============================================
echo Starting evaluation and robustness tests
echo ============================================

REM Move to project root (one level up from scripts)
cd /d "%~dp0.."

REM Optional: activate virtual environment if exists
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

REM Run robustness and evaluation tests
python -m src.evaluation.robustness_tests

REM Deactivate venv if active
if defined VIRTUAL_ENV (
    deactivate
)

echo ============================================
echo Evaluation finished
echo ============================================

endlocal
pause
