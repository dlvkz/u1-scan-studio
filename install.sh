#!/usr/bin/env bash
# U1 Scan Studio installer (Linux): copies the program to ~/.local/opt/u1-scan-studio (or the folder given), sets it
# up (setup.sh) and adds the menu entry and the `u1-scan-studio` command (~/.local/bin). No root needed.
#   ./install.sh [--prefix DIR] [--gpu auto|yes|no]
# Installing over an older version keeps its Python environment; your scans and settings live elsewhere
# (~/.local/share/u1-scan-studio) and are never touched. Uninstall: ~/.local/opt/u1-scan-studio/uninstall.sh
set -euo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$HOME/.local/opt/u1-scan-studio"; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) DEST="${2:?--prefix needs a folder}"; shift 2 ;;
    --prefix=*) DEST="${1#*=}"; shift ;;
    -h|--help) sed -n 2,6p "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
mkdir -p "$DEST"; DEST="$(cd "$DEST" && pwd)"
if [ "$SRC" != "$DEST" ]; then
  echo "Installing to $DEST"
  # replace the program files; keep the environment (.venv, .tools) so an update does not download it again
  for n in app tools hardware data; do rm -rf "${DEST:?}/$n"; done
  (cd "$SRC" && tar -cf - --exclude=./.venv --exclude=./.tools --exclude=./.git .) | (cd "$DEST" && tar -xf -)
fi
"$DEST/setup.sh" ${ARGS[@]+"${ARGS[@]}"}
mkdir -p "$HOME/.local/bin"; ln -sf "$DEST/u1-scan-studio" "$HOME/.local/bin/u1-scan-studio"
echo "Command: u1-scan-studio (in ~/.local/bin)"
