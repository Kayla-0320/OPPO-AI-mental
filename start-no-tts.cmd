@echo off
chcp 65001 >nul
rem One-click start: database + algorithm(8001) + api(3000) + web(5173), TTS excluded.
rem Double-click to run. Extra args are forwarded, e.g.  start-no-tts.cmd --status
node "%~dp0start-no-tts.mjs" %*
if errorlevel 1 pause
