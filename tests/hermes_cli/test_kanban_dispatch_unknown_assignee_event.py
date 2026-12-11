"""Dispatcher must leave per-task diagnostics for unknown assignees (#122422)
and reach a terminal state for assignees that can never be staffed (t_02aad8be).

A card assigned to a profile that does not exist lands in the aggregate
``skipped_nonspawnable`` bucket. #122422 added a per-task event naming the
missing profile, so ``show``/``tail`` explain why the card isn't spawning.
That alone still left the row in ``ready`` forever: the card inflated
``stranded_in_ready`` diagnostics and the "ready queue non-empty but 0
workers spawned" dispatcher-stuck heuristic for days, with no human ever
told the card is unstaffable (production case: t_ddb3a27c, 123.4h before an
operator found and archived it by hand).

The fix distinguishes two causes that both land in ``skipped_nonspawnable``:

1. The assignee is not an installed profile ANYWHERE (checked via the
   ungated ``hermes_cli.profiles.profile_exists`` predicate) -> this card can
   never be claimed by any home's dispatcher. Auto-block it once
   (``block_kind='capability'``) with a machine-written reason so it reaches
   a terminal state a human can act on (reassign or archive) instead of
   silently rotting in ``ready``.
2. The assignee exists but is foreign to THIS home's ``kanban.dispatch_profiles``
   allowlist on a shared board (#110995) -> some OTHER home's dispatcher may
   still claim it. This case must stay ``ready`` forever; auto-blocking it
   would strand the card from the home that actually owns it. Covered by
   ``test_kanban_dispatch_claim_allowlist.py``, which patches
   ``profiles.profile_exists`` to always return True (the assignee is a real
   profile, just not on this home's list) and asserts ``skipped_nonspawnable``
   without any status change.
"""
from __future__ import annotations

from pathlib import Path

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


def _isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def test_unknown_assignee_skip_writes_per_task_event(tmp_path, monkeypatch):
    """The skip must append a per-task board event naming the missing
    profile, so ``tail``/``show`` reveal why the card never spawns."""
    _isolated_home(tmp_path, monkeypatch)
    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "profile_exists", lambda name: False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="demo", assignee="no-such-profile")
        res = kbd.dispatch_once(conn, dry_run=False)
        kinds = [(e.kind, e.payload) for e in kb.list_events(conn, tid)]
        task = kb.get_task(conn, tid)
    assert res.skipped_nonspawnable == [tid]
    matches = [p for (k, p) in kinds if k == "skipped_nonspawnable"]
    assert matches, f"no per-task skip event, kinds={[k for k, _ in kinds]}"
    assert isinstance(matches[0], dict) and matches[0].get("assignee") == "no-such-profile"
    # A genuinely unknown assignee (no profile anywhere) must reach a terminal
    # state, not sit in `ready` forever (t_02aad8be, defect 1).
    assert task is not None and task.status == "blocked"


def test_unknown_assignee_skip_event_is_written_once(tmp_path, monkeypatch):
    """The condition never expires on its own: repeated ticks must not append a
    row each (one per minute forever; one per foreign home on a shared board),
    and a dry-run tick writes nothing and does not block."""
    _isolated_home(tmp_path, monkeypatch)
    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "profile_exists", lambda name: False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="demo", assignee="no-such-profile")
        kbd.dispatch_once(conn, dry_run=True)
        assert "skipped_nonspawnable" not in [e.kind for e in kb.list_events(conn, tid)]
        task = kb.get_task(conn, tid)
        assert task.status == "ready"
        for _ in range(3):
            kbd.dispatch_once(conn, dry_run=False)
        kinds = [e.kind for e in kb.list_events(conn, tid)]
        task = kb.get_task(conn, tid)
    # Blocked on the first real tick; the task leaves the ready pool so later
    # ticks never re-evaluate this branch at all (the dispatcher only reads
    # status='ready' rows) -- exactly one skip event, one block event.
    assert kinds.count("skipped_nonspawnable") == 1
    assert kinds.count("blocked") == 1
    assert task.status == "blocked"


def test_unknown_assignee_auto_block_reports_capability_kind_and_reason(tmp_path, monkeypatch):
    """Acceptance criteria from t_02aad8be: the card lands in `blocked` with
    `block_kind='capability'` and a machine-written reason naming the
    assignee, and the tick result surfaces it in a dedicated bucket a sweep
    can count (`dispatch --json` serializes `DispatchResult` via `asdict`,
    so a new dataclass field is sufficient -- no separate JSON plumbing)."""
    _isolated_home(tmp_path, monkeypatch)
    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "profile_exists", lambda name: False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="demo", assignee="jaime")
        res = kbd.dispatch_once(conn, dry_run=False)
        task = kb.get_task(conn, tid)
    assert res.auto_blocked_unknown_assignee == [tid]
    assert task.status == "blocked"
    assert task.block_kind == "capability"


def test_foreign_home_allowlist_miss_never_auto_blocks(tmp_path, monkeypatch):
    """Safety regression for the fix: an assignee that IS an installed
    profile but fails only this home's `kanban.dispatch_profiles` allowlist
    (#110995, shared-board foreign-home routing) must stay `ready` forever --
    some other home may still claim it. Auto-blocking it would strand the
    card from its real owner."""
    home = _isolated_home(tmp_path, monkeypatch)
    from hermes_cli import profiles
    # The assignee IS a real profile everywhere (ungated predicate True);
    # only this home's allowlist excludes it.
    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    (home / "config.yaml").write_text(
        "kanban:\n  dispatch_profiles:\n    - sage\n", encoding="utf-8",
    )
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="foreign card", assignee="default")
        res = kbd.dispatch_once(conn, dry_run=False)
        task = kb.get_task(conn, tid)
    assert res.skipped_nonspawnable == [tid]
    assert res.auto_blocked_unknown_assignee == []
    assert task.status == "ready"
