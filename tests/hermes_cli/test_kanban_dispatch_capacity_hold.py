"""Sentinel capacity hold: the dispatcher must gate admission on
``<kanban home>/kanban/dispatch-hold.json`` (board card t_f637778f).

Sentinel's Temporal capacity guard (ns ``sentinel``, schedule
``sentinel-capacity-guard``) rewrites the hold file every 5 min while the box
is overloaded (disk >=85% or load15 >= 1.5x cores). While ``held`` is true the
dispatcher must admit ONLY ``priority >= 80`` rows; everything below stays
``ready`` -- deferred, never failed, blocked or re-ordered.

Degraded-guard contract (Tony scope addendum on t_f637778f):

- a stale (>15 min), missing or invalid hold file falls back to the host
  sensor ``/run/agent-capacity-status.json`` (2-min cron); a fresh
  ``status=critical`` there still holds;
- when BOTH files are unusable the tick runs UNGATED (never hold forever on a
  dead guard) but is never silent: ``capacity_guard_stale`` lets the box
  watchdog raise ``KanbanCapacityGuardStale`` (severity=high).

Freshness is judged by file mtime: the guard rewrites the file every cycle
even when the held state is unchanged, so ``since`` (the state-start stamp)
must not be used to detect a dead guard.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_capacity_hold as kch
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

HOLD_BACKDATE_S = kch.CAPACITY_HOLD_STALE_SECONDS + 60


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB (house dispatch-test fixture)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _write_hold(
    home: Path, held: bool, *, reason: str = "test hold", backdate_s: float | None = None,
) -> Path:
    path = home / "kanban" / "dispatch-hold.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({
            "held": held,
            "reason": reason,
            "since": "2026-12-09T00:00:00+00:00",
            "metrics": {"disk_pct": 91, "load15_ratio": 1.7},
        }),
        encoding="utf-8",
    )
    if backdate_s is not None:
        stamp = time.time() - backdate_s
        os.utime(path, (stamp, stamp))
    return path


def _write_fallback(
    tmp_path: Path, monkeypatch, *, status: str = "critical", backdate_s: float | None = None,
) -> Path:
    path = tmp_path / "agent-capacity-status.json"
    path.write_text(
        json.dumps({"status": status, "ts": "2026-12-09T00:00:00Z", "reasons": ["disk 91%"]}),
        encoding="utf-8",
    )
    if backdate_s is not None:
        stamp = time.time() - backdate_s
        os.utime(path, (stamp, stamp))
    monkeypatch.setattr(kch, "CAPACITY_FALLBACK_FILE", path)
    return path


def _make_pair(conn):
    """A sub-floor (p40) and an admitted (p90) ready card; returns both ids."""
    low = kb.create_task(conn, title="p40 card", assignee="alice", priority=40)
    high = kb.create_task(conn, title="p80 card", assignee="alice", priority=80)
    return low, high


def test_fresh_held_file_admits_p80_only(kanban_home, all_assignees_spawnable):
    """The headline admission rule: with a fresh ``held:true`` file the p90 card
    is admitted (dry-run: reported as would-spawn) and the p40 card is deferred
    into ``capacity_hold_deferred`` -- queued, not failed, not blocked."""
    _write_hold(kanban_home, held=True, reason="disk 91% >= 85%")
    with kbc.connect() as conn:
        low, high = _make_pair(conn)
        res = kbd.dispatch_once(conn, dry_run=True)
        low_task = kb.get_task(conn, low)
    assert res.capacity_hold == "source=hold_file: disk 91% >= 85%"
    assert res.capacity_guard_stale is False
    assert res.capacity_hold_deferred == [low]
    assert res.spawned == [(high, "alice", "")]
    # Deferred, never failed/blocked: still an unclaimed ``ready`` row.
    assert low_task is not None and low_task.status == "ready"
    assert low_task.claim_lock is None


def test_fresh_clear_file_dispatches_normally(kanban_home, all_assignees_spawnable):
    """A fresh ``held:false`` file is a no-op: both cards are admitted."""
    _write_hold(kanban_home, held=False)
    with kbc.connect() as conn:
        low, high = _make_pair(conn)
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.capacity_hold is None
    assert res.capacity_hold_deferred == []
    assert {tid for (tid, _who, _ws) in res.spawned} == {low, high}


def test_stale_hold_file_critical_fallback_still_holds(
    tmp_path, kanban_home, monkeypatch, all_assignees_spawnable,
):
    """Tony addendum case 3: a stale hold file plus a fresh ``status=critical``
    /run sensor is treated as held (source=fallback) -- the box must not start
    spawning just because the primary guard's mtime went quiet."""
    _write_hold(kanban_home, held=True, backdate_s=HOLD_BACKDATE_S)
    _write_fallback(tmp_path, monkeypatch, status="critical")
    with kbc.connect() as conn:
        low, high = _make_pair(conn)
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.capacity_hold is not None
    assert res.capacity_hold.startswith("source=fallback:")
    assert res.capacity_guard_stale is True
    assert res.capacity_hold_deferred == [low]
    assert res.spawned == [(high, "alice", "")]


def test_stale_hold_file_ok_fallback_releases_hold(
    tmp_path, kanban_home, monkeypatch, all_assignees_spawnable,
):
    """A stale hold file with a fresh non-critical sensor must NOT hold: never
    hold forever on a dead guard. The degraded chain is flagged so the box
    watchdog raises ``KanbanCapacityGuardDegraded`` (never silent)."""
    _write_hold(kanban_home, held=True, backdate_s=HOLD_BACKDATE_S)
    _write_fallback(tmp_path, monkeypatch, status="ok")
    with kbc.connect() as conn:
        low, high = _make_pair(conn)
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.capacity_hold is None
    assert res.capacity_guard_stale is True
    assert res.capacity_hold_deferred == []
    assert {tid for (tid, _who, _ws) in res.spawned} == {low, high}


def test_both_files_stale_never_holds_but_flags_stale(
    tmp_path, kanban_home, monkeypatch, all_assignees_spawnable, caplog,
):
    """Both files stale -> the tick runs UNGATED (never hold forever) but is
    never silent: one WARNING per tick flags the dead guard chain."""
    _write_hold(kanban_home, held=True, backdate_s=HOLD_BACKDATE_S)
    _write_fallback(tmp_path, monkeypatch, status="critical", backdate_s=HOLD_BACKDATE_S)
    with kbc.connect() as conn:
        low, high = _make_pair(conn)
        with caplog.at_level(logging.WARNING):
            res = kbd.dispatch_once(conn, dry_run=True)
    assert res.capacity_hold is None
    assert res.capacity_guard_stale is True
    assert res.capacity_hold_deferred == []
    assert {tid for (tid, _who, _ws) in res.spawned} == {low, high}
    warns = [r for r in caplog.records
             if r.levelno == logging.WARNING and "continuing ungated" in r.getMessage()]
    assert len(warns) == 1, warns


def test_missing_files_behave_as_not_held(
    tmp_path, kanban_home, monkeypatch, all_assignees_spawnable, caplog,
):
    """Missing hold file (and no fallback) -> not held, flagged stale; missing
    hold file with a fresh ok sensor -> not held too."""
    # No hold file, no fallback at all.
    monkeypatch.setattr(
        kch, "CAPACITY_FALLBACK_FILE", tmp_path / "does-not-exist.json")
    with kbc.connect() as conn:
        low, high = _make_pair(conn)
        with caplog.at_level(logging.WARNING):
            res = kbd.dispatch_once(conn, dry_run=True)
    assert res.capacity_hold is None
    assert res.capacity_guard_stale is True
    assert {tid for (tid, _who, _ws) in res.spawned} == {low, high}
    assert res.capacity_hold_deferred == []


def test_invalid_hold_json_behaves_as_not_held(
    tmp_path, kanban_home, monkeypatch, all_assignees_spawnable,
):
    """An invalid hold file (bad JSON / wrong shape) is treated like a missing
    one: fall back to the sensor, never crash the tick, never hold on garbage."""
    path = kanban_home / "kanban" / "dispatch-hold.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json at all", encoding="utf-8")
    _write_fallback(tmp_path, monkeypatch, status="ok")
    with kbc.connect() as conn:
        low, high = _make_pair(conn)
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.capacity_hold is None
    assert res.capacity_guard_stale is True
    assert {tid for (tid, _who, _ws) in res.spawned} == {low, high}


def test_held_real_tick_defers_without_failing_or_blocking(
    kanban_home, all_assignees_spawnable,
):
    """A REAL (non-dry-run) tick while held must leave the sub-floor card
    exactly as it was: still ``ready``, unclaimed, no failure counter, no
    blocked/failed event of any kind."""
    _write_hold(kanban_home, held=True, reason="LOAD WARN 1.74x")
    with kbc.connect() as conn:
        low, _high = _make_pair(conn)
        res = kbd.dispatch_once(conn, dry_run=False)
        task = kb.get_task(conn, low)
        events = [e.kind for e in kb.list_events(conn, low)]
    assert res.capacity_hold_deferred == [low]
    assert task.status == "ready"
    assert task.claim_lock is None
    # The only event ever written to this card is its own creation — the tick
    # added no dispatcher event (no claim, no skip, no block, no failure).
    assert events == ["created"]


def test_one_hold_log_line_per_tick_not_per_task(
    kanban_home, all_assignees_spawnable, caplog,
):
    """While held the dispatcher logs ONE INFO line per tick describing the
    hold -- not one per deferred task (a 30-card backlog must not spam the
    journal)."""
    _write_hold(kanban_home, held=True, reason="disk 91% >= 85%")
    with kbc.connect() as conn:
        for prio in (10, 20, 30, 40):
            kb.create_task(conn, title=f"p{prio}", assignee="alice", priority=prio)
        with caplog.at_level(logging.INFO):
            res = kbd.dispatch_once(conn, dry_run=True)
    assert len(res.capacity_hold_deferred) == 4
    infos = [r for r in caplog.records
             if r.levelno == logging.INFO and "capacity hold ACTIVE" in r.getMessage()]
    assert len(infos) == 1, [r.getMessage() for r in infos]
    assert f"priority >= {kch.CAPACITY_HOLD_MIN_PRIORITY}" in infos[0].getMessage()


def test_review_lane_is_gated_too(kanban_home, all_assignees_spawnable):
    """The hold filters the review lane with the same p80 floor -- a held box
    must not admit review-lane spawns below the priority floor either."""
    _write_hold(kanban_home, held=True)
    with kbc.connect() as conn:
        low = kb.create_task(conn, title="review p40", assignee="alice", priority=40)
        high = kb.create_task(conn, title="review p90", assignee="alice", priority=90)
        conn.execute("UPDATE tasks SET status='review' WHERE id IN (?, ?)", (low, high))
        conn.commit()
        res = kbd.dispatch_once(conn, dry_run=True)
    assert res.capacity_hold_deferred == [low]
    assert res.spawned == [(high, "alice", "")]


def test_describe_suppression_carries_hold_summary(kanban_home, all_assignees_spawnable):
    """The aggregate tick telemetry (``describe_suppression`` -> the gateway's
    ``kanban dispatcher stuck: ...`` line) must name an active hold, so a held
    box is distinguishable from a stuck one in gateway logs."""
    _write_hold(kanban_home, held=True, reason="disk 91% >= 85%")
    with kbc.connect() as conn:
        kb.create_task(conn, title="p10", assignee="alice", priority=10)
        res = kbd.dispatch_once(conn, dry_run=True)
    line = kbd.describe_suppression([res])
    assert "capacity_hold=source=hold_file: disk 91% >= 85%" in line


def test_review_reservation_skips_held_review_rows(kanban_home, all_assignees_spawnable):
    """Budget 1 while held: a sub-floor review card (which the hold defers) must
    not reserve the only slot, or the admitted p80 ready card never spawns."""
    _write_hold(kanban_home, held=True)
    with kbc.connect() as conn:
        high = kb.create_task(conn, title="ready p80", assignee="alice", priority=80)
        low = kb.create_task(conn, title="review p40", assignee="bob", priority=40)
        conn.execute("UPDATE tasks SET status='review' WHERE id=?", (low,))
        conn.commit()
        res = kbd.dispatch_once(conn, dry_run=True, max_spawn=1)
        low_status = kb.get_task(conn, low).status
    assert res.spawned == [(high, "alice", "")]
    assert low_status == "review"  # deferred, untouched
