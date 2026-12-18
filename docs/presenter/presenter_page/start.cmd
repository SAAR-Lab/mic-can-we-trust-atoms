@echo off
rem Opens the presenter page full screen (quit: Alt+F4).
start "" chrome --kiosk --new-window --user-data-dir="%TEMP%\atoms-presenter-profile" --no-first-run --disable-translate "%~dp0index.html"
