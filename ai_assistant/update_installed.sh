#!/usr/bin/env bash
# Update the runtime already installed by the local Conda or central venv setup.
set -euo pipefail

[[ $# == 2 && ( $1 == apply || $1 == rollback || $1 == legacy-restart ) ]] || {
    echo "Usage: bash $0 {apply|rollback} <backup-directory>" >&2
    exit 1
}
action=$1
src=$(cd -- "$(dirname -- "$0")" && pwd -P)
runtime=${CAPI_ASSISTANT_INSTALL_ROOT:-/opt/capi-ai-assistant}/ai_assistant
unit=capi-ai-assistant.service

if [[ $action != rollback && ! -f $runtime/app.py ]]; then
    if [[ $action == apply ]]; then echo "AI assistant is not installed on this host; skipped."; fi
    exit 0
fi

# Older installers verify and unpack the ZIP, then invoke the newly unpacked
# launcher. They record the ZIP in their backup but do not export that path.
if [[ $action == legacy-restart ]]; then
    parent=$2
    app_root=$(cd -- "$src/.." && pwd -P)
    [[ $parent =~ ^[0-9]+$ && -r /proc/$parent/cmdline ]] || exit 0
    argv=()
    while IFS= read -r -d '' arg; do argv+=("$arg"); done < "/proc/$parent/cmdline"
    (( ${#argv[@]} >= 2 )) || exit 0
    installer=${argv[${#argv[@]}-2]}
    zip=${argv[${#argv[@]}-1]}
    [[ ${installer##*/} == install_patch.sh && $installer -ef $app_root/install_patch.sh ]] || exit 0
    if ! unzip -p "$zip" checksums.txt | cmp -s - "$app_root/checksums.txt"; then
        echo "Cannot match the running installer ZIP to the extracted release: $zip" >&2
        exit 1
    fi
    # A patch-only or older ZIP may leave a helper from a previous release on disk.
    grep -q '  ai_assistant/update_installed\.sh$' "$app_root/checksums.txt" || exit 0

    version=$(<"$app_root/VERSION")
    backup_root=${CAPI_PATCH_BACKUP_ROOT:-$app_root/.patch_backups}
    record=""
    for candidate in "$backup_root/${version}_"*/patch_zip.txt; do
        [[ -f $candidate ]] || continue
        IFS= read -r recorded_zip < "$candidate" || continue
        if [[ $recorded_zip -ef $zip && ( -z $record || $candidate -nt $record ) ]]; then
            record=$candidate
        fi
    done
    [[ -n $record ]] || { echo "Installer backup for $zip was not found." >&2; exit 1; }
    backup=${record%/patch_zip.txt}
    if ! bash "$src/update_installed.sh" apply "$backup"; then
        echo "AI assistant update failed. Rollback: ./rollback_patch.sh \"$backup\"" >&2
        if [[ ${CAPI_PATCH_AUTO_ROLLBACK:-0} == 1 ]]; then
            "$app_root/rollback_patch.sh" "$backup"
        fi
        exit 1
    fi
    exit 0
fi

backup=$2
state=$backup/ai_assistant_runtime
umask 077
exec 9>"${CAPI_ASSISTANT_LOCK_FILE:-/run/capi-ai-assistant-install.lock}"
flock -n 9 || { echo "Another AI assistant installation is in progress." >&2; exit 1; }

if [[ $action == rollback && -f $state/restored ]]; then exit 0; fi
service_state=$(systemctl show "$unit" --property=ActiveState --value)
case "$service_state" in
    active|reloading) running=1 ;;
    inactive|failed) running=0 ;;
    *) echo "Cannot update AI assistant while $unit is in state '$service_state'." >&2; exit 1 ;;
esac

restart_and_check() {
    local attempt pid address
    systemctl restart "$unit" || return 1
    for ((attempt=0; attempt<15; attempt++)); do
        pid=$(systemctl show "$unit" --property=MainPID --value) || return 1
        if [[ $pid =~ ^[1-9][0-9]*$ ]]; then
            # Local and central installations can listen on different addresses and ports.
            # Check only a listener owned by this systemd unit's uvicorn process.
            address=$(ss -H -lntp | awk -v owner="pid=$pid," '!found && index($0, owner) { print $4; found=1 }')
            case "$address" in
                '0.0.0.0:'*) address="127.0.0.1:${address##*:}" ;;
                '[::]:'*) address="[::1]:${address##*:}" ;;
                '*:'*) address="localhost:${address##*:}" ;;
            esac
            if [[ -n $address ]] && [[ $(curl -q --noproxy '*' -fsS --max-time 2 \
                    "http://$address/healthz" 2>/dev/null) == '{"status":"ok"}' ]]; then
                return 0
            fi
        fi
        sleep 1
    done
    echo "AI assistant health check failed for $unit." >&2
    return 1
}

restore_runtime() {
    local restart=$1 name
    while IFS= read -r name; do
        [[ $name =~ ^([[:alnum:]_]+\.py|requirements\.txt)$ ]] || {
            echo "Invalid AI assistant backup entry: $name" >&2
            return 1
        }
        if [[ -e $state/files/$name ]]; then
            cp -p --remove-destination -- "$state/files/$name" "$runtime/$name" || return 1
        else
            rm -f -- "$runtime/$name" || return 1
        fi
    done < "$state/changed"
    if [[ $restart == 1 ]]; then restart_and_check || return 1; fi
    touch "$state/restored"
}

if [[ $action == rollback ]]; then
    [[ -f $state/changed ]] || { echo "AI assistant backup missing: $state" >&2; exit 1; }
    if [[ -f $state/recover_running_service ]]; then running=1; fi
    restore_runtime "$running"
    exit 0
fi

mkdir -p -- "$backup"
stage=$(mktemp -d -- "$backup/.ai_assistant.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/backup/files" "$stage/new"
touch "$stage/backup/changed"
while read -r hash path; do
    [[ $path =~ ^ai_assistant/([[:alnum:]_]+\.py|requirements\.txt)$ ]] || continue
    name=${path#ai_assistant/}
    [[ $name != conftest.py ]] || continue
    install -m 0644 -- "$src/$name" "$stage/new/$name"
    (cd -- "$stage/new" && printf '%s  %s\n' "$hash" "$name" | sha256sum --quiet --check -)
    if ! cmp -s -- "$stage/new/$name" "$runtime/$name"; then
        if [[ -e $runtime/$name ]]; then cp -p -- "$runtime/$name" "$stage/backup/files/$name"; fi
        printf '%s\n' "$name" >> "$stage/backup/changed"
    fi
done < "$src/../checksums.txt"
[[ -f $stage/new/app.py ]] || { echo "AI assistant app.py missing from release checksums." >&2; exit 1; }
if [[ ! -s $stage/backup/changed ]]; then
    echo "Installed AI assistant code is already current."
    exit 0
fi
[[ ! -e $state ]] || { echo "AI assistant backup already exists: $state" >&2; exit 1; }
if [[ $running == 1 ]]; then
    command -v ss >/dev/null && command -v curl >/dev/null || {
        echo "The running AI assistant requires ss and curl for its health check." >&2
        exit 1
    }
    touch "$stage/backup/recover_running_service"
fi
cp -- "$src/update_installed.sh" "$stage/backup/update_installed.sh"
mv -T -- "$stage/backup" "$state"

apply_runtime() {
    local name
    while IFS= read -r name; do
        install -m 0644 -- "$stage/new/$name" "$runtime/$name" || return 1
    done < "$state/changed"
    if [[ $running == 1 ]]; then restart_and_check || return 1; fi
}

if ! apply_runtime; then
    echo "AI assistant update failed; restoring the previous code." >&2
    restore_runtime "$running" || { echo "AI assistant recovery failed; backup: $state" >&2; exit 1; }
    exit 1
fi
rm -f -- "$state/recover_running_service"
echo "Updated installed AI assistant. Backup: $state"
