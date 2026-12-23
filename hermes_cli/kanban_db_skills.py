"""Kanban skills pins: normalization and unspawnable-pin guards (t_650419a5).

Behavior sibling of the ``hermes_cli.kanban_db`` facade: everything about the
``tasks.skills`` column that is not row I/O. A card whose pins are ALL unresolvable on its
assignee profile is refused at the dispatcher's spawn gate
(``hermes_cli/kanban_db_dispatch_skills.py``) and a spawned worker that still hits the
condition books the truthful ``KANBAN_SKILLS_UNAVAILABLE_EXIT_CODE``; ``create_task`` only
warns loudly (pin-now/skill-lands-later is a legitimate pattern). Facade seam: late
imports inside functions only, never a module-level cycle.
"""
from __future__ import annotations

import logging
import sqlite3
from typing import Iterable, Optional

from tools.toolsets import get_toolset_names

logger = logging.getLogger(__name__)

KNOWN_TOOLSET_NAMES = frozenset(name.casefold() for name in get_toolset_names())


def _normalize_task_skills(skills: Optional[Iterable[str]]) -> Optional[list[str]]:
    """Strip/dedupe a skills list. Commas are refused (a comma-joined string must
    not land in one argv slot); toolset names are rejected all at once because
    agents that confuse the two usually pass several."""
    if skills is None:
        return None
    cleaned: list[str] = []
    seen: set[str] = set()
    toolset_typos: list[str] = []
    for s in skills:
        if not s:
            continue
        name = str(s).strip()
        if not name:
            continue
        if "," in name:
            raise ValueError(
                f"skill name cannot contain comma: {name!r} "
                f"(pass a list of separate names instead of a comma-joined string)"
            )
        if name.casefold() in KNOWN_TOOLSET_NAMES:
            toolset_typos.append(name)
            continue
        if name in seen:
            continue
        seen.add(name)
        cleaned.append(name)
    if toolset_typos:
        quoted = ", ".join(repr(n) for n in toolset_typos)
        noun = "is a toolset name" if len(toolset_typos) == 1 else "are toolset names"
        raise ValueError(
            f"{quoted} {noun}, not skill name(s). "
            "Put toolsets in the assignee profile's `toolsets:` config "
            "instead of per-task skills. Skills are named skill bundles "
            "(e.g. `blogwatcher`, `github-code-review`); toolsets are runtime "
            "capabilities (e.g. `web`, `browser`, `terminal`)."
        )
    return cleaned


def task_skill_pins(conn: sqlite3.Connection, task_id: str) -> list[str]:
    """The card's pinned skill identifiers (``[]`` when none or unreadable)."""
    try:
        row = conn.execute("SELECT skills FROM tasks WHERE id = ?", (task_id,)).fetchone()
    except sqlite3.Error:
        return []
    if row is None:
        return []
    from hermes_cli.kanban_db import _json_or
    parsed = _json_or(row["skills"])
    if not isinstance(parsed, list):
        return []
    return [str(s).strip() for s in parsed if isinstance(s, str) and s.strip()]


def warn_on_unspawnable_skill_pins(assignee: Optional[str], skills: list[str]) -> None:
    """Warn loudly when a card is created with skills pins that are ALL unresolvable on
    the assignee profile: every dispatch of it will be refused at the spawn gate (and a
    spawned worker would crash with ``kanban_skills_unavailable`` before its first turn).

    Deliberately NOT a rejection: pinning a skill that lands on the profile later is a
    legitimate pattern, and the dispatcher's spawn gate (``skipped_skills_unavailable``
    evidence, auto-recovery) is the loud, self-healing surface for pins that never
    resolve. Partial misses are warned too (the worker will run with the resolved pins
    only). Fail-open: an undeterminable probe logs at debug and creates the card."""
    if not skills or not assignee:
        return
    try:
        from agent.skill_commands import fatal_missing_skill_pins
        verdict = fatal_missing_skill_pins(list(skills), profile=assignee)
    except Exception:
        logger.debug("skills-pin availability probe failed for %s — failing open",
                     assignee, exc_info=True)
        return
    if verdict is None:
        return
    loaded, missing = verdict
    if missing and not loaded:
        from hermes_cli.kanban_db import KANBAN_SKILLS_UNAVAILABLE_EXIT_CODE
        logger.warning(
            "kanban card created with skills pins that are ALL unavailable on profile "
            "'%s': missing=%s. Every dispatch will be refused at the spawn gate "
            "(skipped_skills_unavailable) until the skill(s) are installed on that "
            "profile, the pins change, or the card is reassigned; a spawned worker would "
            "exit %s (kanban_skills_unavailable).",
            assignee, ', '.join(missing), KANBAN_SKILLS_UNAVAILABLE_EXIT_CODE,
        )
    elif missing:
        logger.warning(
            "kanban card created with partly unavailable skills pins on profile %s: "
            "missing=%s resolved=%s (the worker will run with the resolved pins only)",
            assignee, ', '.join(missing), ', '.join(loaded),
        )
