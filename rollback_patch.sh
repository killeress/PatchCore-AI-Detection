#!/bin/bash
# Roll back files saved by install_patch.sh.
#
# Usage:
#   cd /root/Code/CAPI_AD
#   ./rollback_patch.sh .patch_backups/<version_timestamp>

set -euo pipefail

APP_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$APP_ROOT"

BACKUP_DIR="${1:-}"

if [ -z "$BACKUP_DIR" ]; then
    echo "Usage: $0 <backup-dir>"
    exit 1
fi

if [ ! -d "$BACKUP_DIR" ]; then
    echo "ERROR: backup dir not found: $BACKUP_DIR"
    exit 1
fi

BACKUP_DIR="$(cd "$BACKUP_DIR" && pwd)"

echo "============================================================"
echo "  CAPI AI Patch Rollback"
echo "============================================================"
echo "  App root : $APP_ROOT"
echo "  Backup   : $BACKUP_DIR"
echo "============================================================"

assistant_recovery_failed=0
if [ -f "$BACKUP_DIR/ai_assistant_runtime/update_installed.sh" ]; then
    if ! bash "$BACKUP_DIR/ai_assistant_runtime/update_installed.sh" rollback "$BACKUP_DIR"; then
        assistant_recovery_failed=1
        echo "WARNING: AI assistant rollback failed; continuing to restore the CAPI files." >&2
    fi
fi

nas_removal_safe=1
if [ -f "$BACKUP_DIR/created_files.txt" ] &&
   grep -Fxq 'capi_nas_worker.py' "$BACKUP_DIR/created_files.txt" &&
   [ ! -f "$BACKUP_DIR/files/capi_nas_worker.py" ]; then
    nas_python="${CAPI_PYTHON_BIN:-}"
    if [ -z "$nas_python" ]; then
        nas_python="$(command -v python3 || command -v python || true)"
    fi
    if [ -z "$nas_python" ] || ! "$nas_python" "$APP_ROOT/start_server.py" --nas-rollback-internal "$APP_ROOT"; then
        nas_removal_safe=0
        echo "WARNING: NAS worker may still be running; retaining NAS files and private state." >&2
    fi
fi

echo "[1/3] Removing files created by the patch..."
if [ -f "$BACKUP_DIR/created_files.txt" ]; then
    while IFS= read -r entry; do
        [ -z "$entry" ] && continue
        case "$entry" in
            /*|../*|*"/../"*|*".."*) echo "ERROR: unsafe path in backup: $entry"; exit 1 ;;
        esac
        case "$entry" in
            .capi-nas-state/*|*/.capi-nas-state/*) continue ;;
            capi_nas_*.py|install_nas_schedule.sh|templates/_nas_settings.html)
                [ "$nas_removal_safe" = 1 ] || continue ;;
        esac
        [ -f "$entry" ] && rm -f "$entry"
    done < "$BACKUP_DIR/created_files.txt"
fi

echo "[2/3] Restoring previous files..."
if [ -d "$BACKUP_DIR/files" ]; then
    (cd "$BACKUP_DIR/files" && find . -type f -print0) | while IFS= read -r -d '' rel; do
        rel="${rel#./}"
        case "$rel" in
            /*|../*|*"/../"*|*".."*) echo "ERROR: unsafe backup path: $rel"; exit 1 ;;
        esac
        mkdir -p "$(dirname "$APP_ROOT/$rel")"
        cp -a "$BACKUP_DIR/files/$rel" "$APP_ROOT/$rel"
    done
fi

chmod +x install_patch.sh rollback_patch.sh start_server.sh promote_update.sh setup_auto_update_client.sh 2>/dev/null || true

echo "[3/3] Restarting service..."
if [ -x "./start_server.sh" ]; then
    ./start_server.sh restart --no-tail
else
    echo "WARNING: start_server.sh not executable; please restart manually."
fi

mkdir -p "$APP_ROOT/update"
if [ "$assistant_recovery_failed" = 1 ]; then
    echo "$(date '+%F %T') restored CAPI; AI assistant rollback failed backup=$BACKUP_DIR" >> "$APP_ROOT/update/update.log"
    echo "Retry: bash \"$BACKUP_DIR/ai_assistant_runtime/update_installed.sh\" rollback \"$BACKUP_DIR\"" >&2
    exit 4
fi
echo "$(date '+%F %T') rolled back backup=$BACKUP_DIR" >> "$APP_ROOT/update/update.log"

echo "Rollback completed."
