"""CAPI/AAPI AI 推論伺服器啟動腳本 (Python 版).

為什麼用 Python：bash script 在 Windows -> Linux 透過 FTP 傳輸時容易帶
CRLF 行尾，導致 `/bin/bash^M: bad interpreter`。Python 對 CRLF 完全免疫。

使用方式 (在產線執行):
    python start_server.py                 # 重啟 (預設, stop 舊的 + start 新的)
    python start_server.py start           # 啟動 (若已在跑會拒絕)
    python start_server.py stop            # 只停止
    python start_server.py status          # 看狀態
    python start_server.py -c xxx.yaml     # 配合任一動作指定 config
"""
import argparse
import hashlib
import os
import posixpath
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from capi_station_adapter import resolve_station_profile_from_hostname

SCRIPT_DIR = Path(__file__).resolve().parent
PID_FILE = Path("/tmp/capi_server.pid")
LOG_DIR = Path("/data/capi_ai/logs")
HEATMAP_DIR = Path("/data/capi_ai/heatmaps")
DEFAULT_CONFIG = "server_config.yaml"
SERVER_SCRIPT = "capi_server.py"


def _cron_username():
    import pwd
    return pwd.getpwuid(os.geteuid()).pw_name


def _manage_nas_schedule(app_root, python_exe, config_file, ensure):
    """Update only this app's marker in the invoking user's crontab."""
    for value in (app_root, python_exe, config_file):
        if not posixpath.isabs(value) or any(c in value for c in "\r\n\x00\\"):
            raise ValueError("NAS schedule requires safe absolute paths")
    app_root = posixpath.normpath(app_root)
    marker = "# CAPI_NAS_" + hashlib.sha256(app_root.encode()).hexdigest()
    env = dict(os.environ, LC_ALL="C")
    listing = subprocess.run(["crontab", "-l"], text=True, capture_output=True, env=env, timeout=3)
    if listing.returncode:
        if (listing.returncode != 1 or not listing.stderr.startswith("no crontab for ")
                or listing.stderr.strip() != f"no crontab for {_cron_username()}"):
            raise RuntimeError("could not read current user's crontab")
        old = ""
    else:
        old = listing.stdout
    lines = [line for line in old.splitlines() if not line.endswith(" " + marker)]
    if ensure:
        args = [python_exe, posixpath.join(app_root, "capi_nas_worker.py"),
                "tick", "--config", config_file]
        command = ("cd " + shlex.quote(app_root) + " && exec " +
                   " ".join(shlex.quote(arg) for arg in args)).replace("%", r"\%")
        lines.append("* * * * * " + command + " " + marker)
    new = "\n".join(lines) + ("\n" if lines else "")
    if new != old:
        result = subprocess.run(["crontab", "-"], input=new, text=True,
                                capture_output=True, env=env, timeout=3)
        if result.returncode:
            raise RuntimeError("could not update current user's crontab")


def _register_nas_schedule(app_root, python_exe, config_file, ensure):
    _manage_nas_schedule(app_root, python_exe, config_file, ensure)
    if ensure:
        result = subprocess.run(
            [python_exe, posixpath.join(app_root, "capi_nas_worker.py"),
             "resume", "--config", config_file], check=False, cwd=app_root, timeout=3,
        )
        if result.returncode:
            raise RuntimeError("NAS worker resume failed")


def _remove_and_quiesce_nas(app_root):
    app_root = posixpath.normpath(app_root)
    marker = "# CAPI_NAS_" + hashlib.sha256(app_root.encode()).hexdigest()
    result = subprocess.run(["crontab", "-l"], text=True, capture_output=True,
                            env=dict(os.environ, LC_ALL="C"), timeout=3)
    if result.returncode:
        raise RuntimeError("cannot determine registered NAS configuration")
    entries = [line for line in result.stdout.splitlines() if line.endswith(" " + marker)]
    if len(entries) != 1 or not entries[0].startswith("* * * * * "):
        raise RuntimeError("cannot identify exactly one NAS schedule")
    command = entries[0][len("* * * * * "):-len(" " + marker)].replace(r"\%", "%")
    words = shlex.split(command)
    if words[:4] != ["cd", app_root, "&&", "exec"]:
        raise RuntimeError("unexpected NAS schedule working directory")
    args = words[4:]
    if (len(args) != 5 or args[1] != posixpath.join(app_root, "capi_nas_worker.py")
            or args[2:4] != ["tick", "--config"]):
        raise RuntimeError("unexpected NAS schedule command")
    python_exe, config_file = args[0], args[4]
    _manage_nas_schedule(app_root, python_exe, config_file, False)
    result = subprocess.run([python_exe, args[1], "quiesce", "--config", config_file,
                             "--timeout", "30"], check=False, cwd=app_root, timeout=35)
    if result.returncode:
        raise RuntimeError("NAS worker did not quiesce; retain NAS files")


def _ensure_nas_schedule(config_file):
    try:
        result = subprocess.run(
            ["bash", str(SCRIPT_DIR / "install_nas_schedule.sh"),
             "--app-root", str(SCRIPT_DIR), "--python", os.path.abspath(sys.executable),
             "--config", str(Path(config_file).resolve()), "--ensure"],
            check=False, timeout=10,
        )
        if result.returncode:
            raise RuntimeError(f"registrar exited {result.returncode}")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"WARNING: NAS schedule registration failed: {exc}", file=sys.stderr)


def _station_name() -> str:
    return resolve_station_profile_from_hostname(
        socket.gethostname(),
        default_if_unknown="capi" if os.name == "nt" else None,
    ).upper()


def _is_capi_server(pid: int) -> bool:
    """Verify the given pid is actually a capi_server.py process."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_text(errors="ignore")
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False
    return SERVER_SCRIPT in cmdline


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _find_running_pid():
    """Find the current capi_server pid via PID_FILE first, pgrep fallback."""
    if PID_FILE.exists():
        try:
            pid = int(PID_FILE.read_text().strip())
            if _alive(pid) and _is_capi_server(pid):
                return pid
        except (ValueError, OSError):
            pass
    # Fallback: pgrep
    try:
        out = subprocess.run(
            ["pgrep", "-f", SERVER_SCRIPT],
            capture_output=True, text=True, check=False,
        )
        for line in out.stdout.splitlines():
            pid = int(line.strip())
            if _is_capi_server(pid):
                return pid
    except (FileNotFoundError, ValueError):
        pass
    return None


def cmd_status() -> int:
    pid = _find_running_pid()
    if pid is None:
        print("  Status: NOT RUNNING")
        return 1
    print(f"  Status: RUNNING (pid={pid})")
    return 0


def cmd_stop() -> int:
    print("Stopping server...")
    pid = _find_running_pid()
    if pid is None:
        print("  No running server found.")
        if PID_FILE.exists():
            PID_FILE.unlink()
        return 0

    print(f"  Sending SIGTERM to pid {pid}...")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass

    # Wait up to 10 seconds
    for _ in range(10):
        if not _alive(pid):
            break
        time.sleep(1)

    if _alive(pid):
        print("  Still alive after 10s -- sending SIGKILL")
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        time.sleep(1)

    if _alive(pid):
        print(f"  ERROR: cannot stop pid {pid}")
        return 1
    print(f"  Stopped (pid {pid}).")
    if PID_FILE.exists():
        PID_FILE.unlink()
    return 0


def _check_dependencies(python_exe: str) -> None:
    for mod in ("yaml", "cv2", "numpy"):
        rc = subprocess.call(
            [python_exe, "-c", f"import {mod}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if rc != 0:
            print(f"ERROR: Python module not installed: {mod}")
            sys.exit(1)
    print("Dependencies OK")


def _clear_pyc(root: Path) -> int:
    """Remove __pycache__ dirs (defensive: avoid stale .pyc loading old modules)."""
    removed = 0
    for cache in root.rglob("__pycache__"):
        if cache.is_dir():
            shutil.rmtree(cache, ignore_errors=True)
            removed += 1
    return removed


def cmd_start(config_file: str) -> int:
    print("=" * 60)
    print(f"  {_station_name()} AI Inference Server")
    print("=" * 60)
    print(f"  Working dir : {SCRIPT_DIR}")
    print(f"  Config      : {config_file}")
    print(f"  PID file    : {PID_FILE}")
    print("=" * 60)

    config_path = SCRIPT_DIR / config_file
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}")
        return 1

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

    python_exe = sys.executable
    print(f"  Python      : {python_exe}")

    print()
    print("Checking dependencies...")
    _check_dependencies(python_exe)

    n = _clear_pyc(SCRIPT_DIR)
    if n:
        print(f"Cleared {n} __pycache__ dirs (avoid stale .pyc)")

    if sys.platform.startswith("linux"):
        _ensure_nas_schedule(config_path)

    print()
    print("Starting server...")
    # Use os.execv to replace this Python process with capi_server.py.
    # That way, the running capi_server.py inherits our PID -> matches PID_FILE.
    PID_FILE.write_text(str(os.getpid()))
    server_path = SCRIPT_DIR / SERVER_SCRIPT
    os.chdir(SCRIPT_DIR)
    os.execv(python_exe, [python_exe, str(server_path), "--config", config_file])
    # not reached
    return 0


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--nas-rollback-internal":
        try:
            _remove_and_quiesce_nas(sys.argv[2])
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            print(f"WARNING: NAS rollback: {exc}", file=sys.stderr)
            return 1
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "--nas-schedule-internal":
        parser = argparse.ArgumentParser()
        parser.add_argument("--app-root", required=True)
        parser.add_argument("--python", required=True)
        parser.add_argument("--config", required=True)
        mode = parser.add_mutually_exclusive_group(required=True)
        mode.add_argument("--ensure", action="store_true")
        mode.add_argument("--remove", action="store_true")
        args = parser.parse_args(sys.argv[2:])
        try:
            _register_nas_schedule(args.app_root, args.python, args.config, args.ensure)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            print(f"ERROR: NAS schedule: {exc}", file=sys.stderr)
            return 1
        return 0
    parser = argparse.ArgumentParser(
        description="CAPI/AAPI AI server launcher (Python, CRLF-immune)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "action", nargs="?", default="restart",
        choices=["start", "stop", "restart", "status"],
        help="What to do (default: restart)",
    )
    parser.add_argument(
        "-c", "--config", default=DEFAULT_CONFIG,
        help=f"Config file path (default: {DEFAULT_CONFIG})",
    )
    args = parser.parse_args()

    if args.action == "status":
        return cmd_status()
    if args.action == "stop":
        return cmd_stop()
    if args.action == "start":
        if _find_running_pid() is not None:
            print("Server already running. Use 'restart' or 'stop' first.")
            cmd_status()
            return 1
        return cmd_start(args.config)
    if args.action == "restart":
        print("Stopping existing server (if any)...")
        cmd_stop()
        time.sleep(1)
        return cmd_start(args.config)
    return 1


if __name__ == "__main__":
    sys.exit(main())
