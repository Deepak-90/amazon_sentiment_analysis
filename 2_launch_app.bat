@echo off
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

rem ---------------------------------------------------------------------------
rem  Find the interpreter directly.
rem  Activating a virtual environment is convenient but NOT required: calling
rem  venv\Scripts\python.exe runs everything inside the environment anyway.
rem  Looking for python.exe also survives a venv whose activate.bat is missing.
rem ---------------------------------------------------------------------------
set "PYEXE="

if exist "venv\Scripts\python.exe" set "PYEXE=%CD%\venv\Scripts\python.exe"
if not defined PYEXE if exist ".venv\Scripts\python.exe" set "PYEXE=%CD%\.venv\Scripts\python.exe"
if not defined PYEXE if exist "env\Scripts\python.exe" set "PYEXE=%CD%\env\Scripts\python.exe"
if not defined PYEXE if exist "..\venv\Scripts\python.exe" set "PYEXE=%CD%\..\venv\Scripts\python.exe"
if not defined PYEXE if exist "..\.venv\Scripts\python.exe" set "PYEXE=%CD%\..\.venv\Scripts\python.exe"

if not defined PYEXE (
    echo ============================================================================
    echo  [ERROR] No virtual environment found in %CD%
    echo ============================================================================
    echo.
    echo  There is no venv\Scripts\python.exe here.
    echo.
    echo  What to do:
    echo    - If you have a venv folder but no python.exe inside it, the
    echo      environment was created but never finished. Delete the venv folder
    echo      and run 1_setup_and_run.bat again.
    echo    - If there is no venv folder at all, run 1_setup_and_run.bat here.
    echo    - Run 0_check_venv.bat to see exactly what is inside venv.
    echo.
    pause
    exit /b 1
)

echo Interpreter : %PYEXE%
echo.

rem ---- confirm the app's dependencies are actually present -------------------
"%PYEXE%" -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Streamlit is not installed in this environment.
    echo         Run 1_setup_and_run.bat to install the requirements, or:
    echo             "%PYEXE%" -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

"%PYEXE%" -c "import sklearn, pandas, joblib" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] Some model libraries are missing; the app may fail on load.
    echo           Run 1_setup_and_run.bat to repair the environment.
    echo.
)

echo Launching Streamlit at http://localhost:8501
echo Close this window to stop the server.
echo.
"%PYEXE%" -m streamlit run streamlit_app.py
echo.
echo The server has stopped.
pause
