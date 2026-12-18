#!/usr/bin/env bash
# Opens the presenter page full screen (quit: Alt+F4).
cd "$(dirname "$0")"
exec google-chrome --kiosk --new-window --user-data-dir=/tmp/atoms-presenter-profile \
  --no-first-run --disable-translate "file://$PWD/Can_We_Trust_The_Atoms_Presenter.html"
