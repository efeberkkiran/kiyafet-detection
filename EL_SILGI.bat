@echo off
rem El silgisi demosu. Isaret parmagi = imlec, isaret + orta parmak = silgi.
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "BASE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist ".venv_el\Scripts\python.exe" (
  echo Ilk calistirma: el modeli icin MediaPipe ayri bir ortama kuruluyor, yaklasik 200 MB, birkac dakika surer...
  if exist "%BASE%" ( "%BASE%" -m venv .venv_el ) else ( py -3.12 -m venv .venv_el )
  ".venv_el\Scripts\python.exe" -m pip install --disable-pip-version-check mediapipe==0.10.21
)
echo Baslatiliyor...
"%PY%" el_silgi.py %*
if errorlevel 1 pause
