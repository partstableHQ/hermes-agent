"""Audit coverage for unblock_task / assign_task / reassign_task (t_d9e6ea2e).

Before this change neither function recorded who performed the action: 316
``unblocked`` and 143 ``assigned`` events on the live board carried no actor
and no run_id, so a Tony action was byte-identical to a Jo action. These
tests pin the fix — ``actor``/``run_id`` are optional kwargs, stamped into
the event payload exactly like ``promoted_manual`` already does (kanban_db.py
:3522) — and pin that omitting them reproduces the old payload shape exactly
(no behavior change for every existing caller that doesn't pass them).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    with kbc.connect() as c:
        yield c


def _last_event_payload(conn, task_id, kind) -> dict:
    """The newest ``kind`` event's payload for ``task_id``, asserted non-None."""
    events = [e for e in kb.list_events(conn, task_id) if e.kind == kind]
    assert events, f"no {kind!r} event recorded for {task_id}"
    payload = events[-1].payload
    assert payload is not None, f"{kind!r} event for {task_id} has no payload"
    return payload


# ---------------------------------------------------------------------------
# unblock_task
# ---------------------------------------------------------------------------

def test_unblock_task_stamps_actor_and_run_id(conn):
    tid = kb.create_task(conn, title="blocked", assignee="worker")
    kb.block_task(conn, tid, reason="waiting")

    assert kb.unblock_task(conn, tid, actor="tony-lean", run_id=4242) is True

    payload = _last_event_payload(conn, tid, "unblocked")
    assert payload["actor"] == "tony-lean"
    assert payload["run_id"] == 4242


def test_unblock_task_omitted_actor_run_id_matches_pre_fix_shape(conn):
    """No actor/run_id passed: a clean ready->ready unblock still records a
    bare ``None`` payload (the exact pre-fix behavior) — no regression for
    every caller that doesn't know about the new kwargs yet."""
    tid = kb.create_task(conn, title="blocked", assignee="worker")
    kb.block_task(conn, tid, reason="waiting")

    assert kb.unblock_task(conn, tid) is True

    events = [e for e in kb.list_events(conn, tid) if e.kind == "unblocked"]
    assert events and events[-1].payload is None


def test_unblock_task_actor_only_stamped_even_on_clean_ready_transition(conn):
    """A clean ready->ready unblock normally records payload=None; passing an
    actor must still surface it (the whole point of the audit fix), not get
    swallowed by the 'nothing interesting happened' shortcut."""
    tid = kb.create_task(conn, title="blocked", assignee="worker")
    kb.block_task(conn, tid, reason="waiting")

    assert kb.unblock_task(conn, tid, actor="marketing") is True

    payload = _last_event_payload(conn, tid, "unblocked")
    assert payload["actor"] == "marketing"
    assert "run_id" not in payload


def test_unblock_task_with_pending_parents_still_stamps_actor(conn):
    parent = kb.create_task(conn, title="parent", assignee="worker")
    child = kb.create_task(conn, title="child", assignee="worker", parents=[parent])
    conn.execute("UPDATE tasks SET status='blocked' WHERE id=?", (child,))
    conn.commit()

    assert kb.unblock_task(conn, child, actor="tony-lean", run_id=1) is True
    task = kb.get_task(conn, child)
    assert task is not None and task.status == "todo"

    payload = _last_event_payload(conn, child, "unblocked")
    assert payload["status"] == "todo"
    assert payload["actor"] == "tony-lean"
    assert payload["run_id"] == 1


# ---------------------------------------------------------------------------
# assign_task
# ---------------------------------------------------------------------------

def test_assign_task_stamps_actor_and_run_id(conn):
    tid = kb.create_task(conn, title="t", assignee="go-dev")

    assert kb.assign_task(conn, tid, "data-agent", actor="tony-lean", run_id=99) is True

    payload = _last_event_payload(conn, tid, "assigned")
    assert payload["assignee"] == "data-agent"
    assert payload["from"] == "go-dev"
    assert payload["actor"] == "tony-lean"
    assert payload["run_id"] == 99


def test_assign_task_omitted_actor_run_id_matches_pre_fix_shape(conn):
    tid = kb.create_task(conn, title="t", assignee="go-dev")

    assert kb.assign_task(conn, tid, "data-agent") is True

    payload = _last_event_payload(conn, tid, "assigned")
    assert payload == {"assignee": "data-agent", "from": "go-dev"}


def test_assign_task_still_refuses_running_claim_unchanged(conn):
    """The still-running guard (active_pr-adjacent respawn protection) must be
    byte-for-byte unaffected by the new kwargs."""
    tid = kb.create_task(conn, title="t", assignee="go-dev")
    kb.claim_task(conn, tid)
    with pytest.raises(RuntimeError):
        kb.assign_task(conn, tid, "data-agent", actor="tony-lean", run_id=7)
    task = kb.get_task(conn, tid)
    assert task is not None and task.assignee == "go-dev"


# ---------------------------------------------------------------------------
# reassign_task — passes actor/run_id straight through to assign_task
# ---------------------------------------------------------------------------

def test_reassign_task_passes_actor_run_id_through(conn):
    tid = kb.create_task(conn, title="t", assignee="go-dev")

    assert kb.reassign_task(conn, tid, "data-agent", actor="tony-lean", run_id=55) is True

    payload = _last_event_payload(conn, tid, "assigned")
    assert payload["actor"] == "tony-lean"
    assert payload["run_id"] == 55


def test_reassign_task_with_reclaim_first_still_stamps_actor(conn):
    tid = kb.create_task(conn, title="t", assignee="go-dev")
    kb.claim_task(conn, tid)

    assert kb.reassign_task(
        conn, tid, "data-agent", reclaim_first=True, reason="model broken",
        actor="tony-lean", run_id=3,
    ) is True

    payload = _last_event_payload(conn, tid, "assigned")
    assert payload["assignee"] == "data-agent"
    assert payload["actor"] == "tony-lean"
    assert payload["run_id"] == 3
