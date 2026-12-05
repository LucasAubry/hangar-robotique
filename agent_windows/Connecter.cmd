@echo off
setlocal
cd /d "%~dp0"
if exist "Hangar Robotique.exe" (
  start "" "Hangar Robotique.exe"
  exit /b 0
)
if not exist "agent_windows\windows_ui.py" if exist "windows_ui.py" cd ..
if exist ".venv\Scripts\pythonw.exe" goto start
py -3.12 -c "import tkinter" >nul 2>nul
if errorlevel 1 (
  echo Python 3.12 avec Tcl/Tk est requis sur ce PC.
  where winget >nul 2>nul
  if not errorlevel 1 (
    choice /C ON /M "Installer Python 3.12 depuis le catalogue Windows"
    if not errorlevel 2 winget install --id Python.Python.3.12 --exact --source winget
  ) else (
    echo Installez Python 3.12 64 bits depuis python.org avec le lanceur py et Tcl/Tk.
  )
  echo Puis fermez cette fenetre et rouvrez Connecter.cmd.
  pause
  exit /b 1
)
py -3.12 -m venv .venv
if errorlevel 1 (
  pause
  exit /b 1
)
:start
start "" ".venv\Scripts\pythonw.exe" -m agent_windows.windows_ui
