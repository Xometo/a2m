@echo off
rem Lance l'application A2M avec le Python du .venv (double-clic).
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Environnement .venv introuvable dans %CD%
    echo Le creer avec : py -3.13 -m venv .venv ^&^& .venv\Scripts\python -m pip install -e ".[dev]"
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m a2m
if errorlevel 1 (
    echo.
    echo L'application s'est arretee sur une erreur ^(voir ci-dessus^).
    pause
)
