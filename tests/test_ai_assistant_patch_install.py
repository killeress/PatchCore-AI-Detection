"""Exercise the station installer with a small ZIP and a simulated systemd unit."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def _script(path, content):
    path.write_text(content, encoding="utf-8", newline="\n")
    path.chmod(0o755)


def _make_station(tmp_path):
    app = tmp_path / "station"
    app.mkdir()
    for name in ("install_patch.sh", "rollback_patch.sh"):
        _script(app / name, (ROOT / name).read_text(encoding="utf-8"))
    _script(app / "start_server.sh", "#!/bin/bash\nexit 0\n")
    (app / "ai_assistant").mkdir()
    (app / "ai_assistant/app.py").write_text("# station source\n", encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _script(bin_dir / "systemctl", """#!/bin/bash
case "$1" in
    show)
        case "$*" in
            *ActiveState*) echo "$TEST_ACTIVE_STATE" ;;
            *MainPID*) echo 123 ;;
            *) exit 31 ;;
        esac ;;
    restart)
        echo restart >> "$TEST_STATE/restarts"
        if [ -f "$TEST_STATE/fail-next-restart" ]; then
            rm "$TEST_STATE/fail-next-restart"
            exit 1
        fi ;;
    *) exit 31 ;;
esac
""")
    _script(bin_dir / "ss", """#!/bin/bash
echo 'LISTEN 0 128 127.0.0.1:8766 0.0.0.0:* users:(("python",pid=123,fd=3))'
""")
    _script(bin_dir / "curl", """#!/bin/bash
case "${!#}" in
    http://127.0.0.1:8766/healthz|http://127.0.0.1/api/version) ;;
    *) exit 7 ;;
esac
echo '{"status":"ok"}'
""")
    # Git for Windows does not ship flock.
    if os.name == "nt":
        _script(bin_dir / "flock", "#!/bin/bash\nexit 0\n")
    return app


def _test_archive(station, *, include_assistant=True, include_launchers=False):
    # Old patches only carried the evidence reader. A helper left on disk by a
    # newer release must not cause one of these archives to update the service.
    files = {"VERSION": b"2099.01.01.1\n", "ai_assistant/evidence_builder.py": b"# new evidence\n"}
    if include_assistant:
        source = ROOT / "ai_assistant"
        for name in ("app.py", "gateway.py"):
            files[f"ai_assistant/{name}"] = b"# new service\n"
        for name in ("update_installed.sh", "requirements.txt"):
            files[f"ai_assistant/{name}"] = (source / name).read_text(encoding="utf-8").encode()
    if include_launchers:
        for name in ("install_patch.sh", "rollback_patch.sh"):
            files[name] = (ROOT / name).read_text(encoding="utf-8").encode()
        launcher = (ROOT / "start_server.sh").read_text(encoding="utf-8")
        # Retain argument handling and actual restart/installer dispatch. Substitute
        # the Web process functions before dispatch so the test never stops CAPI.
        marker = "# ----- main -----"
        assert launcher.count(marker) == 1
        fake_web = """
start_server() { echo started >> "$TEST_STATE/web-starts"; }
stop_server() { :; }
check_status() { :; }
"""
        files["start_server.sh"] = launcher.replace(marker, fake_web + marker).encode()
    with zipfile.ZipFile(station / "test.zip", "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("checksums.txt", "".join(
            f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
        ))


def _run(station, *args, state="active", auto_rollback=False):
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    bash = str(git_bash) if os.name == "nt" and git_bash.exists() else shutil.which("bash")
    if not bash:
        raise unittest.SkipTest("bash is not installed")
    # Resolve paths inside Bash for native POSIX and Windows Git Bash alike.
    wrapper = """
export TEST_STATE="$(cd .. && pwd)"
export PATH="$TEST_STATE/bin:$PATH"
export CAPI_ASSISTANT_INSTALL_ROOT="$TEST_STATE/sidecar"
export CAPI_ASSISTANT_LOCK_FILE="$TEST_STATE/install.lock"
export CAPI_PATCH_BACKUP_ROOT="$TEST_STATE/backups"
export MARK_SHADOW_TARGET_ROOT="$TEST_STATE/absent-worker"
export CAPI_HEALTH_URL=http://127.0.0.1/api/version
export CAPI_HEALTH_TIMEOUT_SECONDS=1
exec bash "$@"
"""
    return subprocess.run(
        [bash, "-c", wrapper, "test", *args], cwd=station, text=True, encoding="utf-8",
        errors="replace", capture_output=True, timeout=240 if os.name == "nt" else 30,
        env={**os.environ, "CAPI_PYTHON_BIN": Path(sys.executable).as_posix(),
             "TEST_ACTIVE_STATE": state, "CAPI_PATCH_AUTO_ROLLBACK": str(int(auto_rollback))},
    )


class TestAssistantPatchInstall(unittest.TestCase):
    def setUp(self):
        if os.name != "nt" and not shutil.which("unzip"):
            self.skipTest("the station installer requires Info-ZIP unzip")
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.station = _make_station(Path(temp.name))

    def test_patch_and_rollback_restart_active_unit(self):
        self._check_patch_and_rollback("active")

    def test_patch_and_rollback_keep_inactive_unit_stopped(self):
        self._check_patch_and_rollback("inactive")

    def _check_patch_and_rollback(self, state):
        station = self.station
        installed = station.parent / "sidecar/ai_assistant"
        installed.mkdir(parents=True)
        (installed / "app.py").write_bytes(b"# previously running sidecar\n")
        local_env = installed.parent / ".env"
        local_env.write_bytes(b"site-specific settings\n")
        _test_archive(station)

        applied = _run(station, "install_patch.sh", "test.zip", state=state)
        assert applied.returncode == 0, applied.stdout + applied.stderr
        assert (installed / "app.py").read_bytes() == b"# new service\n"
        assert (installed / "gateway.py").is_file()
        assert local_env.read_bytes() == b"site-specific settings\n"

        backup, = (station.parent / "backups").iterdir()
        restored = _run(station, "rollback_patch.sh", f"../backups/{backup.name}", state=state)
        assert restored.returncode == 0, restored.stdout + restored.stderr
        assert (installed / "app.py").read_bytes() == b"# previously running sidecar\n"
        assert not (installed / "gateway.py").exists()
        assert (station / "ai_assistant/app.py").read_text() == "# station source\n"
        assert local_env.read_bytes() == b"site-specific settings\n"
        restarts = station.parent / "restarts"
        assert (restarts.read_text().splitlines() if restarts.exists() else []) == (
            ["restart", "restart"] if state == "active" else []
        )

    def test_station_using_central_service_skips_local_install(self):
        station = self.station
        _test_archive(station)
        result = _run(station, "install_patch.sh", "test.zip")
        assert result.returncode == 0, result.stdout + result.stderr
        assert (station / "ai_assistant/app.py").read_bytes() == b"# new service\n"
        assert not (station.parent / "sidecar").exists()
        assert not (station.parent / "restarts").exists()

    def test_failed_assistant_restart_restores_previous_runtime(self):
        station = self.station
        installed = station.parent / "sidecar/ai_assistant"
        installed.mkdir(parents=True)
        (installed / "app.py").write_bytes(b"# previously running sidecar\n")
        (station.parent / "fail-next-restart").touch()
        _test_archive(station)

        result = _run(station, "install_patch.sh", "test.zip")
        assert result.returncode == 4, result.stdout + result.stderr
        assert (installed / "app.py").read_bytes() == b"# previously running sidecar\n"
        assert not (installed / "gateway.py").exists()
        assert (station.parent / "restarts").read_text().splitlines() == ["restart", "restart"]

    def test_old_patch_does_not_invoke_leftover_assistant_helper(self):
        station = self.station
        _script(station / "ai_assistant/update_installed.sh", "#!/bin/bash\nexit 91\n")
        _test_archive(station, include_assistant=False)
        result = _run(station, "install_patch.sh", "test.zip")
        assert result.returncode == 0, result.stdout + result.stderr

    @unittest.skipUnless(sys.platform.startswith("linux"), "legacy migration reads Linux /proc")
    def test_first_update_from_legacy_installer(self):
        self._check_launcher_update(legacy=True)

    def test_current_installer_updates_service_once(self):
        self._check_launcher_update(legacy=False)

    @unittest.skipUnless(sys.platform.startswith("linux"), "legacy migration reads Linux /proc")
    def test_legacy_update_failure_auto_rolls_back_station_and_service(self):
        station = self.station
        fixture = ROOT / "tests/fixtures/legacy_assistant_install_patch.sh"
        _script(station / "install_patch.sh", fixture.read_text(encoding="utf-8"))
        (station / "VERSION").write_bytes(b"2026.12.01.2\n")
        previous_launcher = (station / "start_server.sh").read_bytes()
        installed = station.parent / "sidecar/ai_assistant"
        installed.mkdir(parents=True)
        (installed / "app.py").write_bytes(b"# old installed version\n")
        (station.parent / "fail-next-restart").touch()
        _test_archive(station, include_launchers=True)

        # A second archive can declare the same version. Its backup has a newer
        # timestamp and must not be selected by the old installer's launch hook.
        other_zip = station / "other.zip"
        shutil.copyfile(station / "test.zip", other_zip)
        unrelated = station.parent / "backups/2099.01.01.1_20990101_010000"
        unrelated.mkdir(parents=True)
        record = unrelated / "patch_zip.txt"
        record.write_text(str(other_zip) + "\n", encoding="utf-8")
        os.utime(record, (2_000_000_000, 2_000_000_000))

        failed = _run(station, "./install_patch.sh", "test.zip", auto_rollback=True)
        assert failed.returncode != 0, failed.stdout + failed.stderr
        assert (station / "VERSION").read_bytes() == b"2026.12.01.2\n"
        assert (station / "start_server.sh").read_bytes() == previous_launcher
        assert (station / "ai_assistant/app.py").read_text() == "# station source\n"
        assert (installed / "app.py").read_bytes() == b"# old installed version\n"
        assert not (installed / "gateway.py").exists()
        assert (station.parent / "restarts").read_text().splitlines() == ["restart", "restart"]
        assert list(unrelated.iterdir()) == [record]

    def _check_launcher_update(self, *, legacy):
        station = self.station
        if legacy:
            old_installer = ROOT / "tests/fixtures/legacy_assistant_install_patch.sh"
            _script(station / "install_patch.sh", old_installer.read_text(encoding="utf-8"))
        installed = station.parent / "sidecar/ai_assistant"
        installed.mkdir(parents=True)
        (installed / "app.py").write_bytes(b"# old installed version\n")
        _test_archive(station, include_launchers=True)
        result = _run(station, "./install_patch.sh", "test.zip")
        assert result.returncode == 0, result.stdout + result.stderr
        assert (installed / "app.py").read_bytes() == b"# new service\n"
        assert (station.parent / "restarts").read_text().splitlines() == ["restart"]
        assert (station.parent / "web-starts").read_text().splitlines() == ["started"]

        # An ordinary Web restart can see both the extracted payload and its backup.
        # It must still leave the installed AI process and code alone.
        (installed / "app.py").write_bytes(b"# independent update\n")
        manual = _run(station, "./start_server.sh", "restart", "--no-tail")
        assert manual.returncode == 0, manual.stdout + manual.stderr
        assert (installed / "app.py").read_bytes() == b"# independent update\n"
        assert (station.parent / "restarts").read_text().splitlines() == ["restart"]

        backup, = (station.parent / "backups").iterdir()
        restored = _run(station, "./rollback_patch.sh", f"../backups/{backup.name}")
        assert restored.returncode == 0, restored.stdout + restored.stderr
        assert (installed / "app.py").read_bytes() == b"# old installed version\n"
        assert not (installed / "gateway.py").exists()
        assert (station.parent / "restarts").read_text().splitlines() == ["restart", "restart"]
