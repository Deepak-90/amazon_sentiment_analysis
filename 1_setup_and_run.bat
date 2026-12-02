@echo off
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

echo ============================================================================
echo  UWS MSc Project - Setup and Pipeline Runner
echo ============================================================================
echo.

rem ---------------------------------------------------------------- 0. python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] "python" is not on your PATH.
    echo         Install Python 3.10-3.12 from python.org and tick
    echo         "Add python.exe to PATH". Then run this file again.
    pause
    exit /b 1
)
echo [0/5] System Python:
python --version

rem --------------------------------------------------------------- 1. doctor
echo.
echo [1/5] Running environment checks ...
python doctor.py
if errorlevel 1 (
    echo.
    echo [ERROR] doctor.py found a blocking problem. Fix it, then run this again.
    pause
    exit /b 1
)

rem -------------------------------------------------------------- 2. the venv
echo.
echo [2/5] Preparing the virtual environment ...
set "VENV="
set "VENV_OK="

if exist "venv\Scripts\python.exe" (
    set "VENV=venv"
    if exist "venv\Scripts\pip.exe" set "VENV_OK=1"
)
if not defined VENV if exist ".venv\Scripts\python.exe" (
    set "VENV=.venv"
    if exist ".venv\Scripts\pip.exe" set "VENV_OK=1"
)

if defined VENV if not defined VENV_OK (
    echo       The %VENV% folder exists but pip is missing, so it was never
    echo       finished. Removing and rebuilding it.
    rmdir /s /q "%VENV%"
    set "VENV="
)

if not defined VENV (
    echo       Creating venv ...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] python -m venv failed.
        echo         If the venv folder ends up with only python.exe and
        echo         pythonw.exe, antivirus is probably deleting the rest.
        echo         Add an exclusion for this folder and try again.
        pause
        exit /b 1
    )
    set "VENV=venv"
)

if not exist "%VENV%\Scripts\pip.exe" (
    echo       pip is missing from the environment. Repairing with ensurepip ...
    "%VENV%\Scripts\python.exe" -m ensurepip --upgrade
)

if not exist "%VENV%\Scripts\pip.exe" (
    echo.
    echo [ERROR] The environment could not be completed.
    echo.
    echo         Common causes:
    echo           1. Antivirus removed the .exe files. Add an exclusion.
    echo           2. Python came from the Microsoft Store. Use python.org.
    echo           3. The folder is read-only or the disk is full.
    echo.
    echo         Run 0_check_venv.bat to see what is inside venv.
    pause
    exit /b 1
)

set "PYEXE=%CD%\%VENV%\Scripts\python.exe"
echo       Environment ready: %PYEXE%

rem ------------------------------------------------------------- 3. packages
echo.
echo [3/5] Installing pinned packages. This downloads about 2 GB the first
echo       time (PyTorch alone is ~250 MB) and can take 10-30 minutes.
"%PYEXE%" -m pip install --upgrade pip
"%PYEXE%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Package installation failed. Copy the last 20 lines above.
    echo         If it mentions "torch", see README_WINDOWS.md.
    pause
    exit /b 1
)
"%PYEXE%" -c "import sklearn, pandas, streamlit; print('       verified sklearn', sklearn.__version__)"
if errorlevel 1 (
    echo [ERROR] Packages installed but will not import. Delete venv and retry.
    pause
    exit /b 1
)

rem -------------------------------------------------------------- 4. pipeline
echo.
echo [4/5] Running the 9-stage pipeline (fast profile).
echo       Stage 3 downloads DistilBERT and BERT-base from Hugging Face.
"%PYEXE%" run_pipeline.py --profile fast
if errorlevel 1 (
    echo.
    echo [ERROR] The pipeline stopped. The last stage named above is the one
    echo         that failed; its message explains why.
    pause
    exit /b 1
)

rem ----------------------------------------------------------------- 5. tests
echo.
echo [5/5] Running the automated tests ...
"%PYEXE%" -m pytest -v inference_and_tests.py
if errorlevel 1 (
    echo [ERROR] Tests failed. See the assertions above.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo  DONE.
echo  Environment : %PYEXE%
echo  Figures     : artifacts\figures
echo  Next        : 2_launch_app.bat
echo ============================================================================
pause
