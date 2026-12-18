"""Dispatcher-side skills-pin spawn gate (t_650419a5).

Behavior sibling of ``hermes_cli.kanban_db_dispatch``: a card whose pins are ALL
unresolvable on the assignee profile is refused BEFORE a worker spawns — the cheap twin
of the worker's own ``KANBAN_SKILLS_UNAVAILABLE_EXIT_CODE`` booking (which remains the
backstop for non-lane spawns). The refusal leaves write-once per-task evidence, the same
pattern as ``skipped_nonspawnable`` (#122422); the card stays ``ready`` and auto-recovers
on a later tick once the pins resolve — no unblock needed.
"""
from __future__ import annotations

import logging

from sqlite3 import Connection
from typing import Optional

logger = logging.getLogger(__name__)


def unspawnable_skill_pins(
    conn: Connection, task_id: str, assignee: str,
) -> Optional[tuple[list[str], list[str]]]:
    """``(pins, missing)`` when ALL of the card's skills pins are unresolvable on
    *assignee*'s profile — the exact missing-all/loaded-none condition that raises
    ``kanban_skills_unavailable`` in every spawned worker. ``None`` when the card should
    spawn: no pins, a pin resolves, or availability cannot be determined (fail-open)."""
    from hermes_cli.kanban_db_skills import task_skill_pins
    try:
        pins = task_skill_pins(conn, task_id)
    except Exception:
        logger.debug("skills-pin lookup failed for %s — failing open", task_id, exc_info=True)
        return None
    if not pins:
        return None
    try:
        from agent.skill_commands import fatal_missing_skill_pins
        verdict = fatal_missing_skill_pins(pins, profile=assignee)
    except Exception:
        logger.debug("skills-pin resolution failed for %s on %s — failing open",
                     task_id, assignee, exc_info=True)
        return None
    if verdict is None:
        return None
    loaded, missing = verdict
    return (pins, missing) if missing and not loaded else None


def refuse_if_unspawnable(
    conn: Connection, result, task_id: str, assignee: str, dry_run: bool,
) -> bool:
    """One dispatch-lane gate call: ``True`` when the card must not spawn this tick —
    all pins unresolvable — with the ``skipped_skills_unavailable`` bucket entry and
    write-once per-task evidence appended (dry runs write nothing)."""
    fatal = unspawnable_skill_pins(conn, task_id, assignee)
    if fatal is None:
        return False
    result.skipped_skills_unavailable.append(task_id)
    if not dry_run:
        pins, missing = fatal
        from hermes_cli import kanban_db as kb
        payload = {"assignee": assignee, "skills": list(pins), "missing": list(missing)}
        last = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1", (task_id,)).fetchone()
        if (last is None or last["kind"] != "skipped_skills_unavailable"
                or last["payload"] != kb._json_or_null(payload)):
            kb._append_event(conn, task_id, "skipped_skills_unavailable", payload)
    return True
