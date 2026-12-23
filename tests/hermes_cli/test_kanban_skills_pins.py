"""Skills pins the assignee profile cannot resolve must fail closed, loudly, once (t_650419a5).

Fault: a card pinned ``agy-wo-lane-handoff`` on a profile without it crash-looped 4x — the
worker preloads pins before its first turn (gateway/session_kanban._run_task_turns),
missing-all raised ``kanban_skills_unavailable``, rc=1 was booked as a generic crash, and
the dispatcher requeued into the same wall. Contracts under test:

- creation of an all-missing-pins card warns loudly but stays legal (pin-now/skill-later
  is a real pattern); the dispatcher gate is the refusal surface;
- the dispatcher refuses the spawn with write-once per-task evidence, and the card stays
  ``ready`` (auto-recovers without an unblock once a pin resolves);
- one resolvable pin still spawns — the gate is missing-ALL, never any-missing;
- a worker that still hits the condition (pins changed under it, non-lane spawn) exits
  ``KANBAN_SKILLS_UNAVAILABLE_EXIT_CODE`` and the FIRST occurrence parks the card with a
  truthful, self-describing crash.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from gateway import session_kanban

SKILLS_EXIT = getattr(kb, "KANBAN_SKILLS_UNAVAILABLE_EXIT_CODE", 79)


def _isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _live_profile(tmp_path, monkeypatch, name="alice", skills=()):
    """A live assignee profile dir under the isolated home, the skills subsystem pointed at
    a scratch skills dir with *skills* present, disabled names patched empty, and the
    dispatcher's profile gate passing. Returns the skills dir so a test can re-point the
    subsystem elsewhere mid-test (the pin-went-stale shape)."""
    home = tmp_path / ".hermes"
    (home / "profiles" / name).mkdir(parents=True, exist_ok=True)
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir(exist_ok=True)
    for skill in skills:
        skill_dir = skills_dir / skill
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {skill}\ndescription: Description for {skill}.\n---\n\n# {skill}\n",
            encoding="utf-8",
        )
    _point_skills_at(monkeypatch, skills_dir)
    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "profile_exists", lambda _: True)
    return skills_dir


def _point_skills_at(monkeypatch, skills_dir):
    from tools import skills_tool
    monkeypatch.setattr(skills_tool, "SKILLS_DIR", skills_dir)
    monkeypatch.setattr(skills_tool, "_SKILLS_CACHE", {})
    import agent.skill_utils as su
    monkeypatch.setattr(su, "get_disabled_skill_names", lambda platform=None: set())


def _no_spawn(*_a, **_k):
    raise AssertionError("dispatcher spawned a card with unresolvable pins")


def test_create_task_warns_on_all_missing_pins(tmp_path, monkeypatch, caplog):
    _isolated_home(tmp_path, monkeypatch)
    _live_profile(tmp_path, monkeypatch, skills=("real-skill",))

    import logging
    with kbc.connect() as conn, caplog.at_level(logging.WARNING,
                                                logger="hermes_cli.kanban_db_skills"):
        # all-missing pins: the card IS created (pin-now/skill-lands-later is legal),
        # but the creation warns loudly about the coming spawn-gate refusals
        tid = kb.create_task(conn, title="demo", assignee="alice", skills=["ghost-skill"])
        task = kb.get_task(conn, tid)
        assert task is not None and task.skills == ["ghost-skill"]
        assert any("ghost-skill" in rec.message and "ALL unavailable" in rec.message
                   for rec in caplog.records), [r.message for r in caplog.records]
        # a PARTIAL pin set warns too (the worker runs with the resolved pins only)
        caplog.clear()
        tid = kb.create_task(conn, title="demo2", assignee="alice",
                             skills=["real-skill", "ghost-skill"])
        assert kb.get_task(conn, tid) is not None
        assert any("partly unavailable" in rec.message for rec in caplog.records), \
            [r.message for r in caplog.records]
        # clean pins: no warning at all
        caplog.clear()
        kb.create_task(conn, title="demo3", assignee="alice", skills=["real-skill"])
        assert not [r for r in caplog.records if "unavailable" in r.message]


def test_dispatch_refuses_card_whose_pins_are_all_missing(tmp_path, monkeypatch):
    _isolated_home(tmp_path, monkeypatch)
    _live_profile(tmp_path, monkeypatch, skills=("real-skill",))
    # the pin was resolvable at creation (the creating profile had the skill), then the
    # assignee's profile lost it — the reassignment shape behind the crash-loop:
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="demo", assignee="alice", skills=["real-skill"])
    empty = tmp_path / "empty-skills"
    empty.mkdir()
    _point_skills_at(monkeypatch, empty)
    with kbc.connect() as conn:
        res = kbd.dispatch_once(conn, dry_run=False, spawn_fn=_no_spawn)
        events = [(e.kind, e.payload) for e in kb.list_events(conn, tid)]
        task = kb.get_task(conn, tid)
    assert res.skipped_skills_unavailable == [tid]
    assert task is not None and task.status == "ready"
    matches = [p for (k, p) in events if k == "skipped_skills_unavailable"]
    assert matches, f"no per-task skip event, kinds={[k for k, _ in events]}"
    assert matches[0]["assignee"] == "alice"
    assert matches[0]["missing"] == ["real-skill"]


def test_skills_skip_evidence_is_written_once_and_dry_run_writes_nothing(tmp_path, monkeypatch):
    _isolated_home(tmp_path, monkeypatch)
    _live_profile(tmp_path, monkeypatch, skills=("real-skill",))
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="demo", assignee="alice", skills=["real-skill"])
    empty = tmp_path / "empty-skills"
    empty.mkdir()
    _point_skills_at(monkeypatch, empty)
    with kbc.connect() as conn:
        kbd.dispatch_once(conn, dry_run=True, spawn_fn=_no_spawn)
        assert "skipped_skills_unavailable" not in [e.kind for e in kb.list_events(conn, tid)]
        for _ in range(3):
            res = kbd.dispatch_once(conn, dry_run=False, spawn_fn=_no_spawn)
        kinds = [e.kind for e in kb.list_events(conn, tid)]
    assert kinds.count("skipped_skills_unavailable") == 1
    assert res.skipped_skills_unavailable == [tid]


def test_card_with_one_resolvable_pin_still_spawns(tmp_path, monkeypatch):
    _isolated_home(tmp_path, monkeypatch)
    _live_profile(tmp_path, monkeypatch, skills=("real-skill",))
    spawned = []

    def _spawn(task, _workspace, board=None):
        spawned.append(task.id)
        return 0

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="demo", assignee="alice",
                             skills=["real-skill", "ghost-skill"])
        res = kbd.dispatch_once(conn, dry_run=False, spawn_fn=_spawn)
        kinds = [e.kind for e in kb.list_events(conn, tid)]
    assert spawned == [tid]
    assert res.skipped_skills_unavailable == []
    assert "skipped_skills_unavailable" not in kinds


def test_worker_books_skills_exit_code_before_crashing(tmp_path, monkeypatch):
    """The worker records its own truthful exit on the board BEFORE the crash leaves the
    process, so the dispatcher's death accounting can park the card on this first
    occurrence instead of requeueing into the same wall."""
    _isolated_home(tmp_path, monkeypatch)
    monkeypatch.delenv("HERMES_KANBAN_TURN_RECOVERY", raising=False)
    kb.init_db()
    path = kb.kanban_db_path()
    exc_type = getattr(session_kanban, "KanbanSkillsUnavailable", ValueError)
    # this test's subject is the exit booking + first-occurrence parking, not the
    # receipt-ambiguity guard (a live bound interpreter) or pid liveness — separate
    # subsystems with their own tests; isolate them here.
    from hermes_cli import kanban_owner_recovery as kor
    monkeypatch.setattr(kor, "owner_reclaim_blocked", lambda *a, **k: False)
    monkeypatch.setattr(kbd, "_worker_alive", lambda *a, **k: False)
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="demo", assignee="alice", skills=["ghost-skill"])
        # default claimer: the lock must carry THIS host's prefix for the reclaim sweep
        # to even consider the row, and the launch-window crash grace needs backdating.
        import time as _time
        task = kb.claim_task(conn, task_id)
        assert task is not None
        with kb.write_txn(conn):
            kb._append_event(conn, task_id, "worker_bound",
                             {"pid": os.getpid(), "claim_lock": task.claim_lock},
                             run_id=task.current_run_id)
        context = {"db": str(path), "task_id": task_id, "run_id": task.current_run_id,
                   "claim_lock": task.claim_lock, "skills": ["ghost-skill"], "context": "",
                   "goal_mode": False, "goal_text": "g", "goal_max_turns": 2}
        frame = {"text": "work", "policy": {"kanban_json": json.dumps(context)}}

        class _Agent:
            session_id = "s1"

        with pytest.raises(exc_type):
            session_kanban.run_worker_turns(_Agent(), frame, [])
        assert session_kanban.worker_exit_code(path, context) == SKILLS_EXIT
        # and the dispatcher does park it on this FIRST occurrence (crash grace backdated):
        conn.execute("UPDATE tasks SET worker_pid = 424242, started_at = ? WHERE id = ?",
                     (_time.time() - 120, task_id))
        crashed = kbd.detect_crashed_workers(conn)
        parked = kb.get_task(conn, task_id)
    assert crashed == [task_id]
    assert parked is not None and parked.status == "blocked"
    assert "unavailable pinned skills" in (parked.last_failure_error or "")


def _profile_with_own_skill(tmp_path, name, skill=None):
    """A profile dir under the isolated home, with *skill* installed in ITS OWN skills dir."""
    prof = tmp_path / ".hermes" / "profiles" / name
    prof.mkdir(parents=True, exist_ok=True)
    if skill:
        sdir = prof / "skills" / skill
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "SKILL.md").write_text(
            f"---\nname: {skill}\ndescription: Description for {skill}.\n---\n\n# {skill}\n",
            encoding="utf-8")
    return prof


def test_pin_probe_resolves_against_the_assignee_profile_home(tmp_path, monkeypatch):
    """The probe must read the ASSIGNEE's skills, not the prober's (t_650419a5 / HX016
    bind_profile_scope swap). SKILLS_DIR is deliberately NOT patched here: resolution has
    to go through the bound profile home, or the dispatcher would judge every card by its
    own profile's skills and strand cards whose pins exist only on the assignee."""
    _isolated_home(tmp_path, monkeypatch)
    from tools import skills_tool
    monkeypatch.setattr(skills_tool, "_SKILLS_CACHE", {})
    import agent.skill_utils as su
    monkeypatch.setattr(su, "get_disabled_skill_names", lambda platform=None: set())
    _profile_with_own_skill(tmp_path, "alice", "alice-only")
    _profile_with_own_skill(tmp_path, "bob")
    from agent.skill_commands import fatal_missing_skill_pins
    assert fatal_missing_skill_pins(["alice-only"], profile="alice") == (["alice-only"], [])
    assert fatal_missing_skill_pins(["alice-only"], profile="bob") == ([], ["alice-only"])
    # the prober's own home does not carry the skill either: only the bind can find it
    assert fatal_missing_skill_pins(["alice-only"]) == ([], ["alice-only"])

    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "profile_exists", lambda _: True)
    with kbc.connect() as conn:
        ok = kb.create_task(conn, title="alice card", assignee="alice", skills=["alice-only"])
        bad = kb.create_task(conn, title="bob card", assignee="bob", skills=["alice-only"])
        res = kbd.dispatch_once(conn, dry_run=True, spawn_fn=_no_spawn)
    assert bad in res.skipped_skills_unavailable
    assert ok not in res.skipped_skills_unavailable


def test_pin_probe_fails_open_inside_a_hosted_scope(tmp_path, monkeypatch):
    """bind_profile_scope refuses inside a hosted scope; the probe must turn that into
    "cannot determine" (None) so the gate fails open instead of raising into the tick."""
    _isolated_home(tmp_path, monkeypatch)
    _profile_with_own_skill(tmp_path, "alice", "alice-only")
    from agent.skill_commands import fatal_missing_skill_pins
    from hermes_scope import Principal, Scope, push_state
    hosted = Scope("acme", "agent-7", Principal("u1"), owner=Principal("u1"), can_administer=False)
    with push_state(scope=hosted):
        assert fatal_missing_skill_pins(["alice-only"], profile="alice") is None
