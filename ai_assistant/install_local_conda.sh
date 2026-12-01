#!/usr/bin/env bash
# 以 root 在各站已啟用的 Conda 環境執行：bash ai_assistant/install_local_conda.sh
set -euo pipefail
umask 077

fail() { printf '錯誤：%s\n' "$*" >&2; exit 1; }
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
grep -Fq 'capi-ai-assistant.service.d/local.env' "$src/../start_server.sh" &&
    grep -Fq 'CAPI_ASSISTANT_PORT=' "$src/../start_server.sh" &&
    grep -Fq '/v1/records/' "$src/../capi_local_llm.py" &&
    grep -Fq 'capi_local_llm.explain_record(' "$src/../capi_web.py" ||
    fail '請先將本版完整 ai_assistant/、start_server.sh 及 CAPI Web 更新至同一份 CAPI_AD 目錄。'
[[ $(uname -s) == Linux && $EUID == 0 ]] || fail '請在 Linux 站點上以 root 執行。'
[[ -d /run/systemd/system ]] || fail '此主機需要使用 systemd。'
version=$(systemctl --version | awk 'NR == 1 {split($2, v, "."); print v[1]}')
[[ $version =~ ^[0-9]+$ ]] && ((version >= 233)) || fail '需要 systemd 233 以上。'
[[ -n ${CONDA_PREFIX:-} && -x $CONDA_PREFIX/bin/python && -d $CONDA_PREFIX/conda-meta ]] ||
    fail '請先在 root shell 啟用已裝好 Sidecar 套件的 Conda 環境。'
prefix=$(cd -- "$CONDA_PREFIX" && pwd -P)
# These characters have special meaning inside a systemd bind mount specification.
[[ $prefix != *[:%\"\\]* && $prefix != *$'\n'* && $prefix != *$'\r'* ]] ||
    fail 'Conda 目錄名稱無法用於 systemd 唯讀掛載。'

root=/opt/capi-ai-assistant
unit=capi-ai-assistant.service
units=/etc/systemd/system
drop=$units/$unit.d
bind_env=$drop/local.env
model_env=/etc/capi-ai-assistant.env
bind_setting='CAPI_ASSISTANT_BIND_IP=127.0.0.1'
local_port=8766
python=$prefix/bin/python

# local.env is read by the Web launcher. Never make a file containing credentials public.
if [[ -e $bind_env ]] && grep -Eqv '^(CAPI_ASSISTANT_BIND_IP=[0-9.]+|CAPI_ASSISTANT_PORT=[0-9]+|[[:space:]]*)$' "$bind_env"; then
    fail "$bind_env 含有其他設定，請先將模型設定移至 $model_env。"
fi
[[ ! -L $root/.venv ]] || fail "$root/.venv 是符號連結；唯讀掛載需要實體目錄。"
for tool in systemd-run curl flock ss; do command -v "$tool" >/dev/null || fail "缺少 $tool。"; done
exec 9>/run/capi-ai-assistant-install.lock
flock -n 9 || fail '另一個 Sidecar 安裝程序正在執行。'

# A wildcard listener or an unrelated process can also answer a localhost health check.
owns_loopback_listener() {
    local pid
    pid=$(systemctl show "$unit" --property=MainPID --value 2>/dev/null) || return 1
    [[ $pid =~ ^[1-9][0-9]*$ ]] || return 1
    ss -H -lntp "sport = :$local_port" | awk -v owner="pid=$pid," -v socket="127.0.0.1:$local_port" '
        index($0, owner) { if ($4 == socket) local_socket=1; else other_socket=1 }
        END { exit !(local_socket && !other_socket) }'
}
if ! owns_loopback_listener && ! "$python" - "$local_port" <<'PY'
import socket
import sys

with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind(("127.0.0.1", int(sys.argv[1])))
    except OSError as exc:
        sys.exit(str(exc))
PY
then
    fail "無法使用 127.0.0.1:$local_port；請用 ss -lntp 'sport = :$local_port' 確認占用程序後再安裝。"
fi

stage=$(mktemp -d /run/capi-ai-assistant-install.XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
chmod 0755 "$stage"
install -d -m 0755 "$stage/ai_assistant"
modules=(__init__.py app.py evidence_builder.py gateway.py prompts.py schemas.py)
for name in "${modules[@]}"; do install -m 0644 "$src/$name" "$stage/ai_assistant/$name"; done
[[ -f $src/$unit ]] || fail "缺少服務範本 $src/$unit。"

# Keep existing model overrides, including those from the earlier onsite drop-in.
conf=$stage/conda.conf
bind_line="BindReadOnlyPaths=\"$prefix\":$root/.venv"
cd -- "$src/.."
"$python" -B - "$drop/conda.conf" "$bind_line" "$root/.venv" "$model_env" "$bind_env" "$src/$unit" >"$conf" <<'PY'
from pathlib import Path
import sys

if sys.version_info < (3, 10):
    sys.exit("Sidecar 需要 Python 3.10 以上的 Conda 環境。")
from capi_local_llm import CHAT_COMPLETIONS_URL, PROBE_REQUEST

source, binding, mount, model, local, template = sys.argv[1:]
starts = [s for s in Path(template).read_text().splitlines() if s.startswith("ExecStart=")]
if len(starts) != 1 or " --port 8765 " not in starts[0]:
    sys.exit("服務範本缺少預期的中央服務啟動指令。")
local_start = starts[0].replace(" --port 8765 ", " --port ${CAPI_ASSISTANT_PORT} ")
old = Path(source).read_text().splitlines() if Path(source).exists() else []
# Restore our known settings in canonical order. Keep other directives as supplied.
env_files = []
preserved = []
for line in old:
    setting = line.strip()
    if setting in ("[Service]", "ExecStart=", local_start) or (
        setting.startswith("BindReadOnlyPaths=") and setting.rstrip('"').endswith(":" + mount)
    ):
        continue
    if setting.startswith("EnvironmentFile="):
        path = setting.partition("=")[2].strip('"').lstrip("-")
        if path and path not in (model, local):
            env_files.append(line)
    else:
        preserved.append(line)
print("[Service]")
for key, value in (("BASE_URL", CHAT_COMPLETIONS_URL.removesuffix("/chat/completions")),
                   ("MODEL", PROBE_REQUEST["model"])):
    name = "CAPI_ASSISTANT_LLM_" + key
    if not any(s.strip().startswith("Environment=") and name + "=" in s for s in preserved):
        value = value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
        print(f'Environment="{name}={value}"')
for setting in [*preserved, binding, "EnvironmentFile=", f"EnvironmentFile=-{model}",
                *env_files, f"EnvironmentFile={local}", "ExecStart=", local_start]:
    print(setting)
PY
printf '%s\n' "$bind_setting" "CAPI_ASSISTANT_PORT=$local_port" > "$stage/local.env"

# Verify the real interpreter and app inside the same DynamicUser mount namespace
# before replacing the station's running Sidecar. No network/model calls are needed.
[[ -d $root/.venv ]] || install -d -m 0755 "$root/.venv"
systemd-run --wait --quiet -p DynamicUser=yes -p "WorkingDirectory=$stage" \
    -p "$bind_line" /usr/bin/env "$root/.venv/bin/python" -B -c \
    'import sys; assert sys.version_info >= (3, 10); import uvicorn; from ai_assistant.app import app' ||
    fail 'Conda 執行環境未通過服務身分的載入檢查，請檢查套件、讀取權限與 systemd 日誌。'

install -d -m 0755 "$root/ai_assistant" "$drop"
for name in "${modules[@]}"; do
    install -m 0644 "$stage/ai_assistant/$name" "$root/ai_assistant/$name"
done
[[ -e $units/$unit ]] || install -m 0644 "$src/$unit" "$units/$unit"
install -m 0600 "$conf" "$drop/conda.conf"
install -m 0644 "$stage/local.env" "$bind_env"
systemctl daemon-reload
systemctl enable "$unit"
systemctl restart "$unit"

for ((attempt=0; attempt<15; attempt++)); do
    if owns_loopback_listener &&
       [[ $(curl -q --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$local_port/healthz" 2>/dev/null) == '{"status":"ok"}' ]]; then
        echo "本站 Sidecar 已啟動於 127.0.0.1:$local_port。下次執行 ./start_server.sh 時，Web 將使用本站的解讀服務。"
        exit 0
    fi
    sleep 1
done
fail "Sidecar 未通過健康檢查，請執行 journalctl -u $unit -n 50 --no-pager。"
