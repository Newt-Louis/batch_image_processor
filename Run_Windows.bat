@echo off
setlocal
cd /d "%~dp0"
title Field Photo Processor

rem ---------------------------------------------------------------- 1. Python environment
rem Marker is written only after a successful install, so a broken/partial install is repaired.
if exist ".venv\.fpp_installed" goto env_ready
echo [1/3] Dang cai dat moi truong Python (.venv) - chi lan dau...
where uv >nul 2>nul
if errorlevel 1 goto use_pip
uv sync --no-dev
if errorlevel 1 goto fail
goto install_ok

:use_pip
if exist ".venv\Scripts\python.exe" goto pip_install
set "PYBOOT="
where py >nul 2>nul
if not errorlevel 1 set "PYBOOT=py -3"
if not defined PYBOOT set "PYBOOT=python"
%PYBOOT% -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 goto need_python
%PYBOOT% -m venv .venv
if errorlevel 1 goto fail

:pip_install
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail

:install_ok
echo ok> ".venv\.fpp_installed"

:env_ready
call ".venv\Scripts\activate.bat"

rem ---------------------------------------------------------------- 2. Face model
python scripts\download_models.py --check >nul 2>nul
if not errorlevel 1 goto model_ready
echo [2/3] Dang tai model che mat - chi lan dau, can mang...
python scripts\download_models.py
if errorlevel 1 echo Chua tai duoc model. Ung dung van mo, nhung chuc nang che mat se bao loi.

:model_ready

rem ---------------------------------------------------------------- 3. Launch
echo [3/3] Dang mo ung dung trong trinh duyet... (dong cua so nay de tat)
python app.py
if errorlevel 1 goto fail
exit /b 0

:need_python
echo Can Python 3.12 tro len. Tai tai https://www.python.org/downloads/ hoac cai uv.

:fail
echo.
echo Co loi xay ra. Chup man hinh cua so nay de duoc ho tro.
pause
exit /b 1
