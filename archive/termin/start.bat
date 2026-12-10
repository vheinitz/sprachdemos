@echo off
rem Startet den Telefonassistenten: venv anlegen, ggf. Pakete installieren, Stimme laden, app.py starten.
rem Argumente werden an app.py durchgereicht, z.B.:  start.bat --no-mic -M base
setlocal
cd /d "%~dp0"

set VENV=.venv
set VOICE=de_DE-thorsten-medium

if not exist "%VENV%\Scripts\python.exe" (
    echo ^>^> Lege virtuelle Umgebung %VENV% an
    where py >nul 2>nul && (py -3 -m venv "%VENV%") || (python -m venv "%VENV%")
    if not exist "%VENV%\Scripts\python.exe" (
        echo !! Python 3 nicht gefunden - bitte von python.org installieren ^(mit tcl/tk^)
        pause & exit /b 1
    )
)
set VPY=%VENV%\Scripts\python.exe

rem Pakete nur installieren, wenn sich requirements.txt seit der letzten Installation geaendert hat
fc /b requirements.txt "%VENV%\requirements.installed" >nul 2>nul
if errorlevel 1 (
    echo ^>^> Installiere Pakete aus requirements.txt
    "%VPY%" -m pip install -q --upgrade pip
    "%VPY%" -m pip install -r requirements.txt || goto :fail
    copy /y requirements.txt "%VENV%\requirements.installed" >nul
)

rem Standardstimme nach .\voices laden, falls in keinem Suchpfad von tts.py vorhanden
if not exist "%USERPROFILE%\.greetmate\piper_voices\%VOICE%.onnx" ^
if not exist "%USERPROFILE%\.local\share\piper\%VOICE%.onnx" ^
if not exist "voices\%VOICE%.onnx" (
    echo ^>^> Lade Piper-Stimme %VOICE%
    if not exist voices mkdir voices
    "%VPY%" -m piper.download_voices --download-dir voices %VOICE% || goto :fail
)

"%VPY%" app.py %*
exit /b %errorlevel%

:fail
echo !! Fehler bei der Installation
pause
exit /b 1
