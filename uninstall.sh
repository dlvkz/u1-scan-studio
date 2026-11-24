#!/usr/bin/env bash
# U1 Scan Studio uninstaller (Linux): removes the program folder (this one), the menu entry and the command.
# Your scans and settings (~/.local/share/u1-scan-studio) stay unless you add --remove-data.
set -euo pipefail
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}/u1-scan-studio"
[ -f "$APP/app/desktop.py" ] && [ -f "$APP/setup.sh" ] || { echo "not a U1 Scan Studio folder: $APP"; exit 1; }
rm -f "${XDG_DATA_HOME:-$HOME/.local/share}/applications/u1-scan-studio.desktop"
[ "$(readlink -f "$HOME/.local/bin/u1-scan-studio" 2>/dev/null)" = "$APP/u1-scan-studio" ] && rm -f "$HOME/.local/bin/u1-scan-studio"
if [ "${1:-}" = "--remove-data" ]; then rm -rf "${DATA:?}"; echo "removed your scans and settings ($DATA)"; else echo "kept your scans and settings: $DATA"; fi
if [ -d "$APP/.git" ]; then echo "a git checkout: the folder itself is kept ($APP)"; exit 0; fi
cd /; rm -rf "${APP:?}"
echo "U1 Scan Studio removed."
