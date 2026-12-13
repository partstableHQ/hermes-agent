"""Tests for venv_sync finish-update systemd gateway auto-restart and dry-run/receipt modes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import venv_sync

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_checkout(tmp_path: Path, name: str = "checkout") -> Path:
    root = tmp_path / name
    (root / ".git").mkdir(parents=True)
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname='hermes'\n", encoding="utf-8")
    (root / "uv.lock").write_text("lock-v2\n", encoding="utf-8")
    launcher = root / ".hermes" / "bin" / "hermes"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    return root


class FakeSystemd:
    """In-memory systemd simulator supporting list-units, show, reset-failed, and systemd-run."""

    def __init__(
        self,
        units: dict[tuple[str, str], dict],
        *,
        fail_restart: set[str] | None = None,
        stale_after_restart: set[str] | None = None,
        sudo_ok: bool = True,
        new_epoch: int = 2_000_000_500,
    ) -> None:
        self.units = {k: dict(v) for k, v in units.items()}
        self.fail_restart = set(fail_restart or ())
        self.stale_after_restart = set(stale_after_restart or ())
        self.sudo_ok = sudo_ok
        self.new_epoch = new_epoch
        self.calls: list[list[str]] = []
        self.restarted_order: list[tuple[str, str, bool]] = []  # (scope, unit, detached)

    def run(self, argv: list[str], **kwargs):
        self.calls.append(list(argv))
        cmd = list(argv)
        if cmd[:2] == ["sudo", "-n"]:
            if not self.sudo_ok:
                return SimpleNamespace(returncode=1, stdout="", stderr="sudo: a password is required")
            if cmd[2:] == ["true"]:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            cmd = cmd[2:]

        exe = Path(cmd[0]).name
        if exe == "systemd-run":
            detached = "--no-block" in cmd
            sep = cmd.index("--")
            inner = cmd[sep + 1 :]
            return self._handle_systemctl(inner, detached=detached)
        if exe == "systemctl":
            return self._handle_systemctl(cmd, detached=False)
        return SimpleNamespace(returncode=1, stdout="", stderr=f"unexpected cmd: {cmd}")

    def _handle_systemctl(self, cmd: list[str], *, detached: bool):
        args = cmd[1:]
        scope = "system"
        if args and args[0] == "--user":
            scope = "user"
            args = args[1:]
        args = [a for a in args if a != "--no-ask-password"]
        if not args:
            return SimpleNamespace(returncode=1, stdout="", stderr="missing verb")
        verb = args[0]

        if verb == "list-units":
            lines = []
            for (u_scope, unit), info in sorted(self.units.items()):
                if u_scope != scope:
                    continue
                lines.append(
                    f"  {unit} loaded {info.get('active', 'active')} {info.get('sub', 'running')} Hermes Gateway"
                )
            return SimpleNamespace(returncode=0, stdout="\n".join(lines) + ("\n" if lines else ""), stderr="")

        if verb == "show":
            unit = args[1]
            info = self.units.get((scope, unit))
            if not info:
                return SimpleNamespace(returncode=1, stdout="", stderr="not found")
            out = "\n".join(
                [
                    f"Id={unit}",
                    f"ActiveState={info.get('active', 'active')}",
                    f"SubState={info.get('sub', 'running')}",
                    f"MainPID={info.get('pid', 1000)}",
                    f"ActiveEnterTimestamp=@{info.get('epoch', 1_000_000_000)}",
                    f"ActiveEnterTimestampMonotonic={info.get('mono', 1000)}",
                    f"ExecStart={info.get('exec_start', '')}",
                    f"WorkingDirectory={info.get('workdir', '')}",
                ]
            )
            return SimpleNamespace(returncode=0, stdout=out + "\n", stderr="")

        if verb == "reset-failed":
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        if verb == "restart":
            unit = args[1]
            self.restarted_order.append((scope, unit, detached))
            if unit in self.fail_restart:
                return SimpleNamespace(returncode=1, stdout="", stderr=f"Failed to restart {unit}")
            info = self.units.get((scope, unit))
            if info is not None and unit not in self.stale_after_restart:
                info["pid"] = int(info.get("pid", 1000)) + 500
                info["epoch"] = self.new_epoch
                info["mono"] = int(info.get("mono", 1000)) + 10_000_000
                info["active"] = "active"
                info["sub"] = "running"
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        return SimpleNamespace(returncode=1, stdout="", stderr=f"unknown verb: {verb}")


def _exec_for(root: Path) -> str:
    bin_path = root / ".hermes" / "bin" / "hermes"
    return f"{{ path={bin_path} ; argv[]={bin_path} gateway run ; }}"


def _set_tree_mtime(root: Path, epoch: int) -> None:
    for rel in (".git/HEAD", "pyproject.toml", "uv.lock", ".hermes/bin/hermes"):
        os.utime(root / rel, (epoch, epoch))


def test_discover_gateway_units_filters_by_project_root_and_state(tmp_path):
    root = _make_checkout(tmp_path, "main-checkout")
    other = _make_checkout(tmp_path, "other-checkout")
    tree_ts = 2_000_000_000
    _set_tree_mtime(root, tree_ts)

    fake = FakeSystemd(
        {
            ("system", "hermes-gateway.service"): {
                "active": "active",
                "pid": 101,
                "epoch": tree_ts - 600,
                "mono": 100,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-gateway-ripley.service"): {
                "active": "active",
                "pid": 102,
                "epoch": tree_ts + 60,
                "mono": 200,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-gateway-stopped.service"): {
                "active": "inactive",
                "sub": "dead",
                "pid": 0,
                "epoch": tree_ts - 600,
                "mono": 0,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-gatewayd.service"): {
                "active": "active",
                "pid": 103,
                "epoch": tree_ts - 600,
                "mono": 300,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-gateway-foreign.service"): {
                "active": "active",
                "pid": 104,
                "epoch": tree_ts - 600,
                "mono": 400,
                "exec_start": _exec_for(other),
            },
            ("user", "hermes-gateway-susy.service"): {
                "active": "active",
                "pid": 201,
                "epoch": tree_ts - 3600,
                "mono": 50,
                "exec_start": _exec_for(root),
            },
        }
    )

    units = venv_sync.discover_gateway_units(root, run=fake.run, systemctl="/usr/bin/systemctl")
    names = [(u["scope"], u["unit"], u["stale"]) for u in units]
    assert names == [
        ("system", "hermes-gateway-ripley.service", False),
        ("system", "hermes-gateway.service", True),
        ("user", "hermes-gateway-susy.service", True),
    ]


def test_finish_update_auto_restarts_all_via_systemd_run_and_verifies_fresh_timestamp(
    tmp_path, monkeypatch
):
    root = _make_checkout(tmp_path)
    tree_ts = 2_000_000_000
    _set_tree_mtime(root, tree_ts)
    monkeypatch.setattr(venv_sync, "sync", lambda r, *, check=False: {"state": "synced", "ok": True})
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)

    fake = FakeSystemd(
        {
            ("system", "hermes-gateway.service"): {
                "pid": 101,
                "epoch": tree_ts - 500,
                "mono": 100,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-gateway-ripley.service"): {
                "pid": 102,
                "epoch": tree_ts - 500,
                "mono": 200,
                "exec_start": _exec_for(root),
            },
            ("user", "hermes-gateway-susy.service"): {
                "pid": 201,
                "epoch": tree_ts - 500,
                "mono": 300,
                "exec_start": _exec_for(root),
            },
        },
        new_epoch=tree_ts + 10,
    )

    result = venv_sync.finish_update(
        root,
        run=fake.run,
        systemctl="/usr/bin/systemctl",
        systemd_run="/usr/bin/systemd-run",
        own_unit=None,
        out_stream=False,
        sleep=lambda _: None,
    )

    assert result["ok"] is True
    assert result["state"] == "finished"
    gw = result["gateways"]
    assert gw["failed"] == []
    assert gw["needs_restart"] == []
    assert gw["receipt"] is None
    assert {r["unit"] for r in gw["restarted"]} == {
        "hermes-gateway.service",
        "hermes-gateway-ripley.service",
        "hermes-gateway-susy.service",
    }
    for row in gw["restarted"]:
        assert row["active_enter_epoch"] >= tree_ts
        assert row["transient_unit"].startswith("hermes-venv-sync-restart-")

    systemd_run_calls = [c for c in fake.calls if Path(c[0]).name == "systemd-run"]
    assert len(systemd_run_calls) == 3
    assert all("--wait" in c and "--collect" in c for c in systemd_run_calls)
    assert any("--user" in c and "hermes-gateway-susy.service" in c for c in systemd_run_calls)


def test_own_cgroup_unit_is_ordered_last_and_uses_detached_no_block(tmp_path, monkeypatch):
    root = _make_checkout(tmp_path)
    tree_ts = 2_000_000_000
    _set_tree_mtime(root, tree_ts)
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)

    fake = FakeSystemd(
        {
            ("system", "hermes-gateway-devops.service"): {
                "pid": 101,
                "epoch": tree_ts - 100,
                "mono": 10,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-gateway-ripley.service"): {
                "pid": 102,
                "epoch": tree_ts - 100,
                "mono": 20,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-gateway-tony-lean.service"): {
                "pid": 103,
                "epoch": tree_ts - 100,
                "mono": 30,
                "exec_start": _exec_for(root),
            },
        },
        new_epoch=tree_ts + 5,
    )

    gw = venv_sync.restart_gateway_services(
        root,
        run=fake.run,
        systemctl="/usr/bin/systemctl",
        systemd_run="/usr/bin/systemd-run",
        own_unit="hermes-gateway-ripley.service",
        out_stream=False,
        sleep=lambda _: None,
    )

    assert gw["ok"] is True
    assert fake.restarted_order == [
        ("system", "hermes-gateway-devops.service", False),
        ("system", "hermes-gateway-tony-lean.service", False),
        ("system", "hermes-gateway-ripley.service", True),
    ]
    assert [u["unit"] for u in gw["restarted"]] == [
        "hermes-gateway-devops.service",
        "hermes-gateway-tony-lean.service",
    ]
    assert len(gw["scheduled_self_restart"]) == 1
    assert gw["scheduled_self_restart"][0]["unit"] == "hermes-gateway-ripley.service"


def test_dry_run_makes_no_changes_prints_planned_commands_and_receipt(
    tmp_path, monkeypatch, capsys
):
    root = _make_checkout(tmp_path)
    tree_ts = 2_000_000_000
    _set_tree_mtime(root, tree_ts)
    sync_calls: list[bool] = []

    def fake_sync(r, *, check=False):
        sync_calls.append(check)
        return {"state": "would-sync" if check else "synced", "ok": True}

    monkeypatch.setattr(venv_sync, "sync", fake_sync)
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)

    fake = FakeSystemd(
        {
            ("system", "hermes-gateway.service"): {
                "pid": 101,
                "epoch": tree_ts - 500,
                "mono": 100,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-gateway-ripley.service"): {
                "pid": 102,
                "epoch": tree_ts - 500,
                "mono": 200,
                "exec_start": _exec_for(root),
            },
        }
    )
    monkeypatch.setattr(venv_sync, "subprocess", SimpleNamespace(run=fake.run, TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(venv_sync, "_own_systemd_unit", lambda: None)
    monkeypatch.setattr(venv_sync.shutil, "which", lambda name: f"/usr/bin/{name}")

    rc = venv_sync.main(["finish-update", "--project-root", str(root), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert sync_calls == [True]
    assert fake.restarted_order == []
    assert "[dry-run]" in out
    assert "/usr/bin/systemd-run" in out
    assert "gateways need restart: hermes-gateway-ripley.service, hermes-gateway.service" in out

    # JSON dry-run contract
    rc_json = venv_sync.main(["finish-update", "--project-root", str(root), "--dry-run", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc_json == 0
    assert payload["ok"] is True
    assert payload["dry_run"] is True
    assert payload["state"] == "dry-run"
    assert payload["gateways"]["receipt"] == (
        "gateways need restart: hermes-gateway-ripley.service, hermes-gateway.service"
    )
    assert len(payload["gateways"]["planned_commands"]) == 2


def test_receipt_only_flag_and_env_var_emit_receipt_without_restarting(tmp_path, monkeypatch, capsys):
    root = _make_checkout(tmp_path)
    tree_ts = 2_000_000_000
    _set_tree_mtime(root, tree_ts)
    fake = FakeSystemd(
        {
            ("system", "hermes-gateway-ripley.service"): {
                "pid": 102,
                "epoch": tree_ts - 500,
                "mono": 200,
                "exec_start": _exec_for(root),
            }
        }
    )

    # Explicit restart=False (maps to --receipt-only / --no-restart)
    gw = venv_sync.restart_gateway_services(
        root,
        restart=False,
        run=fake.run,
        systemctl="/usr/bin/systemctl",
        systemd_run="/usr/bin/systemd-run",
        own_unit=None,
    )
    out = capsys.readouterr().out
    assert gw["ok"] is True
    assert gw["mode"] == "receipt-only"
    assert gw["receipt"] == "gateways need restart: hermes-gateway-ripley.service"
    assert "gateways need restart: hermes-gateway-ripley.service" in out
    assert fake.restarted_order == []

    # Env var opt-out
    monkeypatch.setenv(venv_sync.NO_RESTART_ENV, "1")
    gw_env = venv_sync.restart_gateway_services(
        root,
        run=fake.run,
        systemctl="/usr/bin/systemctl",
        systemd_run="/usr/bin/systemd-run",
        own_unit=None,
        out_stream=False,
    )
    assert gw_env["ok"] is True
    assert gw_env["mode"] == "receipt-only"
    assert gw_env["receipt"] == "gateways need restart: hermes-gateway-ripley.service"
    assert fake.restarted_order == []


def test_partial_failure_continues_remaining_units_and_emits_receipt(tmp_path, monkeypatch):
    root = _make_checkout(tmp_path)
    tree_ts = 2_000_000_000
    _set_tree_mtime(root, tree_ts)
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)

    fake = FakeSystemd(
        {
            ("system", "hermes-gateway-devops.service"): {
                "pid": 101,
                "epoch": tree_ts - 100,
                "mono": 10,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-gateway-ripley.service"): {
                "pid": 102,
                "epoch": tree_ts - 100,
                "mono": 20,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-gateway-tony-lean.service"): {
                "pid": 103,
                "epoch": tree_ts - 100,
                "mono": 30,
                "exec_start": _exec_for(root),
            },
        },
        fail_restart={"hermes-gateway-ripley.service"},
        new_epoch=tree_ts + 20,
    )

    gw = venv_sync.restart_gateway_services(
        root,
        run=fake.run,
        systemctl="/usr/bin/systemctl",
        systemd_run="/usr/bin/systemd-run",
        own_unit=None,
        out_stream=False,
        sleep=lambda _: None,
    )

    assert gw["ok"] is False
    assert [u["unit"] for u in gw["restarted"]] == [
        "hermes-gateway-devops.service",
        "hermes-gateway-tony-lean.service",
    ]
    assert gw["needs_restart"] == ["hermes-gateway-ripley.service"]
    assert gw["receipt"] == "gateways need restart: hermes-gateway-ripley.service"


def test_missing_system_privileges_emits_receipt_and_still_restarts_user_units(
    tmp_path, monkeypatch
):
    root = _make_checkout(tmp_path)
    tree_ts = 2_000_000_000
    _set_tree_mtime(root, tree_ts)
    monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)

    fake = FakeSystemd(
        {
            ("system", "hermes-gateway-ripley.service"): {
                "pid": 102,
                "epoch": tree_ts - 100,
                "mono": 20,
                "exec_start": _exec_for(root),
            },
            ("user", "hermes-gateway-susy.service"): {
                "pid": 201,
                "epoch": tree_ts - 100,
                "mono": 30,
                "exec_start": _exec_for(root),
            },
        },
        sudo_ok=False,
        new_epoch=tree_ts + 20,
    )

    gw = venv_sync.restart_gateway_services(
        root,
        run=fake.run,
        systemctl="/usr/bin/systemctl",
        systemd_run="/usr/bin/systemd-run",
        own_unit=None,
        out_stream=False,
        sleep=lambda _: None,
    )

    assert gw["ok"] is False
    assert [u["unit"] for u in gw["restarted"]] == ["hermes-gateway-susy.service"]
    assert gw["needs_restart"] == ["hermes-gateway-ripley.service"]
    assert gw["receipt"] == "gateways need restart: hermes-gateway-ripley.service"


def test_self_unit_without_systemd_run_refuses_in_cgroup_restart(tmp_path, monkeypatch):
    root = _make_checkout(tmp_path)
    tree_ts = 2_000_000_000
    _set_tree_mtime(root, tree_ts)
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)

    fake = FakeSystemd(
        {
            ("system", "hermes-gateway-devops.service"): {
                "pid": 101,
                "epoch": tree_ts - 100,
                "mono": 10,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-gateway-ripley.service"): {
                "pid": 102,
                "epoch": tree_ts - 100,
                "mono": 20,
                "exec_start": _exec_for(root),
            },
        },
        new_epoch=tree_ts + 20,
    )

    gw = venv_sync.restart_gateway_services(
        root,
        run=fake.run,
        systemctl="/usr/bin/systemctl",
        systemd_run="",
        own_unit="hermes-gateway-ripley.service",
        out_stream=False,
        sleep=lambda _: None,
    )

    assert gw["ok"] is False
    assert [u["unit"] for u in gw["restarted"]] == ["hermes-gateway-devops.service"]
    assert gw["needs_restart"] == ["hermes-gateway-ripley.service"]
    assert gw["receipt"] == "gateways need restart: hermes-gateway-ripley.service"
    assert ("system", "hermes-gateway-ripley.service", False) not in fake.restarted_order


def test_finish_source_update_invokes_gateway_restart_hook(tmp_path, monkeypatch):
    import pm.environments

    root = _make_checkout(tmp_path)
    (root / "hermes_cli").mkdir(parents=True)
    (root / "hermes_cli" / "source_completion.py").write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(venv_sync, "_tree_matches_completed_stamp", lambda r: False)
    monkeypatch.setattr(pm.environments, "activation_environment", lambda r: None)

    hook_calls: list[Path] = []
    monkeypatch.setattr(
        venv_sync,
        "restart_gateway_services",
        lambda r, **kw: hook_calls.append(Path(r)) or {"ok": True},
    )

    venv_sync._finish_source_update(root, current=True, pending=venv_sync.completion_pending_path(root))
    assert hook_calls == [root]


def test_default_patterns_include_standalone_kanban_dispatcher_units(tmp_path, monkeypatch):
    """Default GATEWAY_UNIT_PATTERNS restarts standalone kanban dispatcher units automatically."""
    root = _make_checkout(tmp_path)
    tree_ts = 2_000_000_000
    _set_tree_mtime(root, tree_ts)
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)

    assert "hermes-kanban-dispatcher.service" in venv_sync.GATEWAY_UNIT_PATTERNS
    assert "hermes-kanban-dispatcher-*.service" in venv_sync.GATEWAY_UNIT_PATTERNS

    fake = FakeSystemd(
        {
            ("system", "hermes-gateway-devops.service"): {
                "pid": 101,
                "epoch": tree_ts - 100,
                "mono": 10,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-kanban-dispatcher.service"): {
                "pid": 300,
                "epoch": tree_ts - 100,
                "mono": 40,
                "exec_start": _exec_for(root),
            },
            ("user", "hermes-kanban-dispatcher-prod.service"): {
                "pid": 301,
                "epoch": tree_ts - 100,
                "mono": 50,
                "exec_start": _exec_for(root),
            },
        },
        new_epoch=tree_ts + 25,
    )

    gw = venv_sync.restart_gateway_services(
        root,
        run=fake.run,
        systemctl="/usr/bin/systemctl",
        systemd_run="/usr/bin/systemd-run",
        own_unit=None,
        out_stream=False,
        sleep=lambda _: None,
    )

    assert gw["ok"] is True
    assert {u["unit"] for u in gw["restarted"]} == {
        "hermes-gateway-devops.service",
        "hermes-kanban-dispatcher.service",
        "hermes-kanban-dispatcher-prod.service",
    }
    assert all(u["active_enter_epoch"] >= tree_ts for u in gw["restarted"])


def test_wrapper_script_matches_project_root(tmp_path):
    """Shebang wrappers like ~/.local/bin/hermes exec'ing the install launcher match."""
    root = _make_checkout(tmp_path, "main-checkout")
    other = _make_checkout(tmp_path, "other-checkout")
    wrapper = tmp_path / "hermes-wrapper"
    wrapper.write_text(f"#!/bin/sh\nexec {root / '.hermes' / 'bin' / 'hermes'} \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)

    props = {"ExecStart": f"{{ path={wrapper} ; argv[]={wrapper} kanban daemon --force ; }}"}
    assert venv_sync._unit_matches_project_root(props, root) is True
    assert venv_sync._unit_matches_project_root(props, other) is False


def test_cgroup_parser_and_read_only_dispatcher_lock_probe(tmp_path):
    import fcntl

    assert venv_sync._systemd_unit_from_cgroup_text(
        "0::/system.slice/hermes-gateway-devops.service\n"
    ) == ("system", "hermes-gateway-devops.service")
    assert venv_sync._systemd_unit_from_cgroup_text(
        "0::/user.slice/user-0.slice/user@0.service/app.slice/hermes-kanban-dispatcher.service\n"
    ) == ("user", "hermes-kanban-dispatcher.service")

    lock_file = tmp_path / ".dispatcher.lock"
    lock_file.write_text("", encoding="utf-8")
    with open(lock_file, "r+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            owner = venv_sync.discover_dispatcher_lock_owner(lock_file)
            assert owner is not None
            assert owner["pid"] == os.getpid()
            assert owner["lock_path"] == str(lock_file)
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    assert venv_sync.discover_dispatcher_lock_owner(lock_file) is None


def test_custom_unit_patterns_extensibility(tmp_path, monkeypatch):
    """Downstream guards (e.g. custom daemon unit) can extend unit_patterns seamlessly."""
    root = _make_checkout(tmp_path)
    tree_ts = 2_000_000_000
    _set_tree_mtime(root, tree_ts)
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)

    fake = FakeSystemd(
        {
            ("system", "hermes-gateway-ripley.service"): {
                "pid": 102,
                "epoch": tree_ts - 100,
                "mono": 20,
                "exec_start": _exec_for(root),
            },
            ("system", "hermes-custom-dispatcher.service"): {
                "pid": 300,
                "epoch": tree_ts - 100,
                "mono": 40,
                "exec_start": _exec_for(root),
            },
        },
        new_epoch=tree_ts + 20,
    )

    gw = venv_sync.restart_gateway_services(
        root,
        unit_patterns=(*venv_sync.GATEWAY_UNIT_PATTERNS, "hermes-custom-dispatcher.service"),
        run=fake.run,
        systemctl="/usr/bin/systemctl",
        systemd_run="/usr/bin/systemd-run",
        own_unit=None,
        out_stream=False,
        sleep=lambda _: None,
    )

    assert gw["ok"] is True
    assert {u["unit"] for u in gw["restarted"]} == {
        "hermes-gateway-ripley.service",
        "hermes-custom-dispatcher.service",
    }


def test_sync_failure_aborts_before_restarting_gateways(tmp_path, monkeypatch):
    root = _make_checkout(tmp_path)
    monkeypatch.setattr(
        venv_sync, "sync", lambda r, *, check=False: {"state": "failed", "ok": False, "detail": "boom"}
    )
    called = []
    monkeypatch.setattr(venv_sync, "restart_gateway_services", lambda *a, **kw: called.append(1))

    res = venv_sync.finish_update(root)
    assert res["ok"] is False
    assert res["state"] == "sync-failed"
    assert called == []


def test_direct_script_invocation_finish_update_dry_run(tmp_path):
    root = tmp_path / "sealed"
    root.mkdir()
    (root / "install-stamp.json").write_text(
        json.dumps({"commit": "x", "updateMechanism": "electron-updater"}),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "hermes_cli" / "venv_sync.py"),
            "finish-update",
            "--project-root",
            str(root),
            "--dry-run",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["dry_run"] is True
    assert data["sync"] == {"state": "sealed", "ok": True}
    assert data["gateways"]["discovered_units"] == []
