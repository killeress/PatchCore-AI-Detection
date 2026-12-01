#!/bin/bash
# Installer behavior from 2026.12.01.2. Keep the real on-disk backup layout,
# extraction and restart invocation independent of the changing current installer.
set -euo pipefail
APP_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$APP_ROOT"
PATCH_ZIP="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
VERSION_IN_ZIP="$(unzip -p "$PATCH_ZIP" VERSION)"
BACKUP_ROOT="${CAPI_PATCH_BACKUP_ROOT:-$APP_ROOT/.patch_backups}"
BACKUP_DIR="$BACKUP_ROOT/${VERSION_IN_ZIP}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP_DIR/files"
: > "$BACKUP_DIR/created_files.txt"
while IFS= read -r entry; do
    if [ -f "$entry" ]; then
        mkdir -p "$BACKUP_DIR/files/$(dirname "$entry")"
        cp -a "$entry" "$BACKUP_DIR/files/$entry"
    else
        echo "$entry" >> "$BACKUP_DIR/created_files.txt"
    fi
done < <(unzip -Z1 "$PATCH_ZIP")
echo "$PATCH_ZIP" > "$BACKUP_DIR/patch_zip.txt"
unzip -o "$PATCH_ZIP" -d "$APP_ROOT"
chmod +x install_patch.sh rollback_patch.sh start_server.sh
./start_server.sh restart --no-tail
echo "Legacy Web restart completed."
