#!/bin/bash
# Manage only this application's cron entry as the current service user.
set -eu
app_root=""
python_exe=""
config=""
mode=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --app-root) app_root="$2"; shift 2 ;;
        --python) python_exe="$2"; shift 2 ;;
        --config) config="$2"; shift 2 ;;
        --ensure|--remove) [ -z "$mode" ] || exit 2; mode="$1"; shift ;;
        *) echo "ERROR: invalid NAS schedule argument" >&2; exit 2 ;;
    esac
done
[ -n "$app_root" ] && [ -n "$python_exe" ] && [ -n "$config" ] && [ -n "$mode" ] || exit 2
exec "$python_exe" "$app_root/start_server.py" --nas-schedule-internal \
    --app-root "$app_root" --python "$python_exe" --config "$config" "$mode"
