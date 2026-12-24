"""An update pause that cannot settle must not take the fleet down with it (t_20bd0d93).

Field case: gateways Hermes auto-starts for named profiles read as not running, and replaying their
recorded command line died on import, so the restart debt of a finished update stayed open for hours
while every client was told ``draining: update_paused`` and Kanban workers were booked as crashes.
Real processes and a real record; only the checkout the replay runs in is a stand-in.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from hermes_cli import update_lock, update_pause_record as pause_record

pytestmark = pytest.mark.platforms("posix")

# A stand-in ``hermes_cli.main``: publishes the runtime record a gateway publishes, then serves.
_STAND_IN = """
import json, os, time
from pathlib import Path
home = Path(os.environ["HERMES_HOME"])
(home / "gateway_state.json").write_text(json.dumps({
    "pid": os.getpid(), "kind": "hermes-gateway", "gateway_state": "running", "hermes_home": str(home)}))
time.sleep(120)
"""
_AUTO_START = ["-m", "hermes_cli.main", "gateway", "run", "--quiet", "--idle-exit"]
_GONE = 4194000  # above the default pid_max: a paused process that has exited


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout"
    (root / "hermes_cli").mkdir(parents=True)
    (root / "hermes_cli" / "__init__.py").touch()
    (root / "hermes_cli" / "main.py").write_text(_STAND_IN, encoding="utf-8")
    return root


@pytest.fixture
def root_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    for name in ("ops", "ops2"):
        (home / "profiles" / name).mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _serving_pid(home: Path) -> int:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if (home / "gateway_state.json").exists():
            try:
                return json.loads((home / "gateway_state.json").read_text(encoding="utf-8"))["pid"]
            except ValueError:
                pass  # half written
        time.sleep(0.05)
    raise AssertionError("premise: the stand-in gateway never came up")


def _marker(home: Path, age_s: int) -> None:
    """A LIVE update claim (this process) that started *age_s* ago."""
    (home / update_lock.MARKER_NAME).write_text(
        f"{os.getpid()}\n{int(time.time()) - age_s}\nct:{update_lock.process_create_time():.3f}\n", encoding="utf-8")


@pytest.mark.live_system_guard_bypass
def test_an_auto_started_profile_gateway_is_recognized_as_its_own_homes_only(root_home, checkout):
    """``spawn_unmanaged_gateway`` names a profile home by environment alone: argv says nothing."""
    from gateway.status import live_gateway_pid_for_home
    ops, ops2 = root_home / "profiles" / "ops", root_home / "profiles" / "ops2"
    gateway = subprocess.Popen([sys.executable, *_AUTO_START], cwd=checkout, env={**os.environ, "HERMES_HOME": str(ops)},
                               stdin=subprocess.DEVNULL)
    try:
        assert _serving_pid(ops) == gateway.pid
        assert live_gateway_pid_for_home(ops) == gateway.pid
        # A stale record of another profile whose PID now belongs to this gateway (no home stamp).
        (ops2 / "gateway_state.json").write_text(json.dumps(
            {"pid": gateway.pid, "kind": "hermes-gateway", "gateway_state": "running"}), encoding="utf-8")
        assert live_gateway_pid_for_home(ops2) is None
    finally:
        gateway.kill()
        gateway.wait(timeout=10)


@pytest.mark.live_system_guard_bypass
def test_a_replayed_module_gateway_comes_up_wherever_the_updater_runs(root_home, checkout, tmp_path, monkeypatch):
    from hermes_cli import update_cmd_posix_pause as pause
    monkeypatch.setattr(pause_record, "install_root", lambda: checkout)
    monkeypatch.chdir(tmp_path)
    ops = root_home / "profiles" / "ops"
    pid = None
    try:
        pid = pause._relaunch_bare({"pid": _GONE, "argv": [sys.executable, *_AUTO_START], "home": str(ops)})
        assert pid == _serving_pid(ops)
    finally:
        if pid:
            os.kill(pid, 9)
            os.waitpid(pid, 0)


@pytest.mark.parametrize("overdue", [False, True])
def test_an_overdue_update_no_longer_hides_a_serving_gateway(tmp_path, monkeypatch, overdue):
    """Inside the limit a ready owner stays withheld; past it clients attach. Nothing is ever
    started while the update holds the install, so one version runs the profile throughout."""
    from hermes_cli.gateway_runtime import ensure_gateway_runtime
    from tests.hermes_cli.test_gateway_runtime import control_peer
    home = tmp_path / "profile"
    monkeypatch.setenv("HERMES_HOME", str(home))
    identity = str(home.resolve())
    payload = {"protocol": 1, "runtime_protocol": 1, "instance_id": "owner", "authority_epoch": 1,
               "hermes_home": identity, "state": "ready", "api_origin": "http://127.0.0.1:41817",
               "supervisor": "none", "served_profiles": [{"profile_id": identity, "home": identity}],
               "capabilities": ["session-authority-v1"]}

    async def probe():
        async with control_peer(home, payload):
            _marker(home, update_lock.PAUSE_OVERDUE_SECONDS + 60 if overdue else 5)
            serving = await asyncio.to_thread(ensure_gateway_runtime, home, timeout=5)
            payload["state"] = "draining"
            draining = await asyncio.to_thread(ensure_gateway_runtime, home, timeout=5)
        return serving, draining, await asyncio.to_thread(ensure_gateway_runtime, home, timeout=5)

    serving, draining, absent = asyncio.run(probe())
    withheld = ("draining", "update_paused")
    assert (serving.state, serving.reason_code) == (("ready", serving.reason_code) if overdue else withheld)
    assert (serving.endpoint is not None) is overdue
    for verdict in (draining, absent):
        assert (verdict.state, verdict.reason_code) == withheld
        assert ("--pause-status" in (verdict.detail or "")) is overdue
    assert not (home / "logs").exists(), "a gateway was started while the update held the install"


def _owe(home: Path, *, paused_ago: int, pid: int = _GONE, **token) -> None:
    entry = {"pid": pid, "argv": [sys.executable, "-c", "raise SystemExit(3)"], "home": str(home)}
    pause_record.write({"platform": "posix", "resume_needed": True, "pause_id": "stuck", "unmapped": [entry],
                        "paused_at": int(time.time()) - paused_ago, **token}, owner=pause_record.UNOWNED)


def _command(capsys, *flags: str) -> tuple[int, dict]:
    """``hermes update <flags> --json`` through the real parser and its metadata dispatch."""
    import argparse
    from hermes_cli.subcommands.update import build_update_parser
    from hermes_cli.update_channel import handle_metadata_args
    parser = argparse.ArgumentParser()
    build_update_parser(parser.add_subparsers(), cmd_update=lambda args: None)
    capsys.readouterr()
    with pytest.raises(SystemExit) as exited:
        handle_metadata_args(parser.parse_args(["update", *flags, "--json"]), pause_record.install_root())
    return exited.value.code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


@pytest.mark.live_system_guard_bypass
def test_a_stuck_pause_is_shown_and_settled(root_home, capsys):
    ops = root_home / "profiles" / "ops"
    assert _command(capsys, "--pause-status")[0] == 0
    _owe(ops, paused_ago=60)
    code, shown = _command(capsys, "--pause-status")
    assert (code, shown["state"], shown["alert"]) == (0, "paused", False)
    _owe(ops, paused_ago=7200)
    code, shown = _command(capsys, "--pause-status")
    assert (code, shown["state"], shown["alert"]) == (1, "paused", True)
    assert str(ops) in shown["owed"][0]
    assert pause_record.record_path().exists(), "the status command changed the record"

    # Its replay always fails: a launch keeps it owed (and says so), the operator's settle ends it.
    pause_record.recover(["chat"])
    assert "Update pause overdue" in capsys.readouterr().err
    code, settled = _command(capsys, "--settle-pause")
    assert (code, settled["state"], settled["owed"], settled["refused"]) == (0, "clear", [], None)
    assert pause_record.orphans() == []


def test_settling_never_overrides_a_running_update_or_a_draining_gateway(root_home, capsys):
    ops = root_home / "profiles" / "ops"
    gateway = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], stdin=subprocess.DEVNULL)
    try:
        ident = pause_record.identity(gateway.pid)
        _owe(ops, paused_ago=7200, pid=gateway.pid, identities={str(gateway.pid): ident["ct"]},
             stop_requested=[str(gateway.pid)], stop_sent=[str(gateway.pid)])
        _marker(root_home, 7200)
        code, refused = _command(capsys, "--settle-pause")
        assert (code, refused["state"], len(refused["owed"])) == (1, "updating", 1)
        assert refused["refused"]

        (root_home / update_lock.MARKER_NAME).unlink()
        code, held = _command(capsys, "--settle-pause")
        assert (code, held["state"], len(held["owed"])) == (1, "paused", 1), "a draining gateway's restart was dropped"
        assert gateway.poll() is None
    finally:
        gateway.kill()
        gateway.wait(timeout=10)


@pytest.mark.parametrize("state, code", [("draining", 80), ("starting", 1)])
def test_a_worker_whose_owner_never_stops_draining_hands_the_card_back(monkeypatch, tmp_path, capsys, state, code):
    """Only a draining owner is the host's condition; any other silence stays a failed worker."""
    from hermes_cli import gateway_client, kanban_worker_client

    def refuse():
        raise gateway_client.GatewayUnavailableError(f"Gateway {state}: update_paused", state, "update_paused")

    monkeypatch.setattr(gateway_client, "connect_gateway", refuse)
    monkeypatch.setattr(kanban_worker_client, "OWNER_WAIT_S", 0.0)
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    for key, value in {"BOARD": "default", "TASK": "t1", "RUN_ID": "1", "CLAIM_LOCK": "l",
                       "DB": str(tmp_path / "kanban.db")}.items():
        monkeypatch.setenv(f"HERMES_KANBAN_{key}", value)
    assert kanban_worker_client.main() == code
    assert f"[kanban-worker-exit] rc={code}" in capsys.readouterr().err


def test_a_handed_back_card_is_neither_a_crash_nor_charged(root_home, monkeypatch):
    """A host-wide pause hits every card at once: three identical deaths must not trip the breaker."""
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_dispatch as kbd
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    kb.init_db()
    with kbc.connect() as conn:
        cards = []
        for n in range(3):
            tid = kb.create_task(conn, title=f"card {n}", assignee="ops")
            kb.claim_task(conn, tid)
            kbd._set_worker_pid(conn, tid, _GONE + n)
            kbd._record_worker_exit(_GONE + n, 80 << 8)
            cards.append(tid)
        assert kbd.detect_crashed_workers(conn) == []
        assert kbd.detect_crashed_workers._last_auto_blocked == []
        for tid in cards:
            row = conn.execute("SELECT status, consecutive_failures, claim_lock FROM tasks WHERE id = ?", (tid,)).fetchone()
            assert tuple(row) == ("ready", 0, None)
            assert kbd.check_respawn_guard(conn, tid) == "infrastructure_cooldown"
