@echo off
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 goto usepython
py -3 -m src.launcher %*
goto finished
:usepython
where python >nul 2>&1
if errorlevel 1 goto missing
python -m src.launcher %*
goto finished
:missing
echo Install Python 3.10 or newer, then open this launcher again.
:finished
if errorlevel 1 pause
