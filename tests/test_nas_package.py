"""Deployment contracts; fixtures must never use real site credentials."""
from unittest.mock import patch
import subprocess
import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import start_server

from scripts import build_deploy_zip as deploy


def test_unrelated_patch_still_contains_complete_nas_payload():
    # A delta received by a station without NAS must be self-contained.
    with patch.object(deploy.Path, "is_file", return_value=True):
        files, _ = deploy._patch_files(["capi_server.py"])
    assert {
        "capi_nas_state.py", "capi_nas_discovery.py", "capi_nas_config.py",
        "capi_nas_smb.py", "capi_nas_worker.py", "capi_nas_web.py",
        "templates/_nas_settings.html", "install_nas_schedule.sh",
        "start_server.sh", "start_server.py", "capi_database.py", "capi_heatmap.py",
        "capi_side_white.py", "capi_web.py", "templates/settings.html",
    } <= set(files)


def test_schedule_preserves_other_jobs_and_escapes_special_paths(monkeypatch):
    calls = []
    def run(args, **kw):
        calls.append((args, kw))
        if args == ["crontab", "-l"]:
            return subprocess.CompletedProcess(args, 0, "0 1 * * * other\n", "")
        return subprocess.CompletedProcess(args, 0, "", "")
    monkeypatch.setattr(start_server.subprocess, "run", run)
    start_server._manage_nas_schedule("/app test%/x", "/python dir/python", "/app test%/c.yaml", True)
    installed = calls[-1][1]["input"]
    assert installed.startswith("0 1 * * * other\n")
    assert "* * * * *" in installed
    assert "tick --config" in installed
    assert r"test\%" in installed
    assert "cd '/app test\\%/x' && exec " in installed
    assert "flock" not in installed


def test_schedule_read_error_never_overwrites_crontab(monkeypatch):
    calls = []
    def run(args, **kw):
        calls.append(args)
        return subprocess.CompletedProcess(args, 1, "", "permission denied\n")
    monkeypatch.setattr(start_server.subprocess, "run", run)
    with pytest.raises(RuntimeError):
        start_server._manage_nas_schedule("/app", "/python", "/app/config", True)
    assert calls == [["crontab", "-l"]]


def test_missing_crontab_is_created_for_current_user(monkeypatch):
    calls = []
    monkeypatch.setattr(start_server, "_cron_username", lambda: "service")
    def run(args, **kw):
        calls.append(args)
        if args == ["crontab", "-l"]:
            return subprocess.CompletedProcess(args, 1, "", "no crontab for service\n")
        return subprocess.CompletedProcess(args, 0, "", "")
    monkeypatch.setattr(start_server.subprocess, "run", run)
    start_server._manage_nas_schedule("/app", "/python", "/app/config", True)
    assert calls == [["crontab", "-l"], ["crontab", "-"]]


def test_schedule_is_idempotent_and_removes_only_own_entry(monkeypatch):
    state = {"text": "0 1 * * * other\n"}
    def run(args, **kw):
        if args == ["crontab", "-l"]:
            return subprocess.CompletedProcess(args, 0, state["text"], "")
        state["text"] = kw["input"]
        return subprocess.CompletedProcess(args, 0, "", "")
    monkeypatch.setattr(start_server.subprocess, "run", run)
    start_server._manage_nas_schedule("/app", "/python", "/app/config", True)
    once = state["text"]
    start_server._manage_nas_schedule("/app", "/python", "/app/config", True)
    assert state["text"] == once
    start_server._manage_nas_schedule("/another", "/python", "/another/config", True)
    other_app = state["text"].splitlines()[-1]
    start_server._manage_nas_schedule("/app", "/python", "/app/config", False)
    assert state["text"] == "0 1 * * * other\n" + other_app + "\n"


def test_launcher_reports_schedule_failure_without_aborting(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise OSError("fake unavailable")
    monkeypatch.setattr(start_server.subprocess, "run", fail)
    start_server._ensure_nas_schedule("/some/config")
    assert "NAS" in capsys.readouterr().err


def test_launcher_bounds_schedule_registration_time(monkeypatch, capsys):
    def timeout(args, *, timeout, **kwargs):
        assert 0 < timeout <= 10
        raise subprocess.TimeoutExpired(args, timeout)

    monkeypatch.setattr(start_server.subprocess, "run", timeout)
    start_server._ensure_nas_schedule("/some/config")
    assert "NAS" in capsys.readouterr().err


def test_packager_excludes_private_files_even_from_changed_git_paths():
    with patch.object(deploy.Path, "is_file", return_value=True):
        files, _ = deploy._patch_files([
            "capi_server.py", ".capi-nas-state/config-1.json",
            "templates/.capi-nas-state/config-2.json", "templates/nas.json",
            "templates/.nas-auth",
        ])
    assert not any(".capi-nas-state" in name or name.endswith(("nas.json", ".nas-auth"))
                   for name in files)


def test_ensure_resumes_worker_only_after_successful_cron_update(monkeypatch):
    calls = []
    def run(args, **kw):
        calls.append(args)
        if args == ["crontab", "-l"]:
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.CompletedProcess(args, 0, "", "")
    monkeypatch.setattr(start_server.subprocess, "run", run)
    start_server._register_nas_schedule("/app", "/python", "/app/config", True)
    assert calls == [["crontab", "-l"], ["crontab", "-"],
                     ["/python", "/app/capi_nas_worker.py", "resume", "--config", "/app/config"]]


def test_rollback_removes_cron_then_quiesces_registered_configuration(monkeypatch):
    state = {"text": "", "calls": []}
    def run(args, **kw):
        state["calls"].append(args)
        if args == ["crontab", "-l"]:
            return subprocess.CompletedProcess(args, 0, state["text"], "")
        if args == ["crontab", "-"]:
            state["text"] = kw["input"]
        return subprocess.CompletedProcess(args, 0, "", "")
    monkeypatch.setattr(start_server.subprocess, "run", run)
    start_server._manage_nas_schedule("/app", "/python", "/conf dir/a%file", True)
    state["calls"].clear()
    start_server._remove_and_quiesce_nas("/app")
    assert state["text"] == ""
    assert state["calls"][-1] == ["/python", "/app/capi_nas_worker.py", "quiesce",
                                   "--config", "/conf dir/a%file", "--timeout", "30"]


def test_rollback_fails_closed_when_worker_does_not_quiesce(monkeypatch):
    state = {"text": ""}
    def run(args, **kw):
        if args == ["crontab", "-l"]:
            return subprocess.CompletedProcess(args, 0, state["text"], "")
        if args == ["crontab", "-"]:
            state["text"] = kw["input"]
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.CompletedProcess(args, 1, "", "")
    monkeypatch.setattr(start_server.subprocess, "run", run)
    start_server._manage_nas_schedule("/app", "/python", "/app/config", True)
    with pytest.raises(RuntimeError, match="retain NAS files"):
        start_server._remove_and_quiesce_nas("/app")


def test_archive_rejects_private_state_at_final_write_boundary():
    with zipfile.ZipFile(io.BytesIO(), "w") as archive:
        with pytest.raises(ValueError, match="private"):
            deploy._add_file(archive, Path("dummy"), "deployment/torch_hub_cache/.capi-nas-state/config.json", [])


@pytest.mark.parametrize("mode", [[], ["--no-backbone"], ["--patch-only"]])
def test_build_modes_write_fake_complete_archive_without_nas_private_state(monkeypatch, mode):
    # All archive input is synthetic; never touch actual MES credentials or package files.
    buffer = io.BytesIO()
    real_zip = zipfile.ZipFile
    original_write = real_zip.write
    def fake_write(zf, src, arcname=None, **kwargs):
        zf.writestr(arcname, "fixture-content")
    monkeypatch.setattr(real_zip, "write", fake_write)
    monkeypatch.setattr(deploy.zipfile, "ZipFile", lambda *a, **k: real_zip(buffer, "w"))
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    monkeypatch.setattr(Path, "exists", lambda self: False)
    monkeypatch.setattr(Path, "mkdir", lambda self, *a, **k: None)
    monkeypatch.setattr(Path, "stat", lambda self, *a, **k: SimpleNamespace(st_size=1))
    monkeypatch.setattr(Path, "resolve", lambda self: self)
    monkeypatch.setattr(deploy, "MES_CREDENTIALS_FILE", Path("fixture/capi_mes_credentials.py"))
    monkeypatch.setattr(deploy, "_git_changed_files", lambda: ["capi_server.py", "templates/.capi-nas-state/nas.json"])
    monkeypatch.setattr(deploy, "_git_managed_asset_files", lambda: [])
    monkeypatch.setattr(deploy, "_git_commit", lambda: "fake")
    monkeypatch.setattr(deploy, "_git_commit_full", lambda: "fake")
    assert deploy.main(["--version", "fixture", "--output-dir", "fake", "--allow-dirty", *mode]) == 0
    monkeypatch.setattr(real_zip, "write", original_write)
    with real_zip(io.BytesIO(buffer.getvalue())) as archive:
        names = archive.namelist()
        assert {"capi_mes_credentials.py", "capi_nas_worker.py", "capi_nas_smb.py",
                "install_nas_schedule.sh", "templates/_nas_settings.html"} <= set(names)
        assert not any(".capi-nas-state" in name or name.endswith(("nas.json", ".nas-auth")) for name in names)
        assert archive.read("capi_mes_credentials.py") == b"fixture-content"


@pytest.mark.parametrize("present,size,error", [(False, 0, FileNotFoundError), (True, 0, ValueError)])
def test_missing_or_empty_fixture_mes_credentials_fail_before_build(monkeypatch, present, size, error):
    monkeypatch.setattr(deploy, "MES_CREDENTIALS_FILE", Path("fixture/capi_mes_credentials.py"))
    monkeypatch.setattr(Path, "is_file", lambda self: present)
    monkeypatch.setattr(Path, "stat", lambda self: SimpleNamespace(st_size=size))
    with pytest.raises(error):
        deploy.main(["--version", "fixture", "--patch-only"])
