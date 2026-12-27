@echo off
cd /d "%~dp0"
where python >nul 2>&1
if errorlevel 1 goto usepy
python -c "import sys; sys.exit(not sys.version_info >= (3, 10))" >nul 2>&1
if errorlevel 1 goto usepy
python -m src.launcher %*
goto finished
:usepy
where py >nul 2>&1
if errorlevel 1 goto missing
py -3 -c "import sys; sys.exit(not sys.version_info >= (3, 10))" >nul 2>&1
if errorlevel 1 goto missing
py -3 -m src.launcher %*
goto finished
:missing
echo Install Python 3.10 or newer, then open this launcher again.
:finished
if errorlevel 1 pause
