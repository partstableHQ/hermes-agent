"""Capacity hold: Sentinel's dispatch-hold.json admission gate (board card
t_f637778f), plus the per-tick suppression summary that reports it.

Split out of ``hermes_cli.kanban_db_dispatch``, which re-imports
:func:`capacity_hold_for_tick` and :func:`describe_suppression` at the bottom of
its module. ``kanban_db`` is reached late-bound inside functions (import-cycle
breaking), like ``kanban_db_respawn_guard``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Iterable
from typing import Optional

if TYPE_CHECKING:
    from hermes_cli.kanban_db_dispatch import DispatchResult

# Sentinel's Temporal capacity guard (ns ``sentinel``, schedule
# ``sentinel-capacity-guard``) rewrites ``<kanban home>/kanban/dispatch-hold.json``
# every 5 min (disk >=85% or load15 >= 1.5x cores -> held:true, auto-clears).
# While held, only ``priority >= CAPACITY_HOLD_MIN_PRIORITY`` tasks are admitted;
# everything below stays ``ready`` — deferred, never failed or blocked. A stale,
# missing or invalid hold file falls back to the host sensor
# ``/run/agent-capacity-status.json`` (cron, every 2 min; fresh ``status=critical``
# == held). When the primary guard is unusable the tick still runs after fallback
# evaluation — never hold forever on a dead guard — and ``guard_stale`` lets the
# box watchdog raise ``CapacityGuardStale`` so the degraded state is never silent.
CAPACITY_HOLD_MIN_PRIORITY = 80
CAPACITY_HOLD_STALE_SECONDS = 900
CAPACITY_FALLBACK_FILE = Path("/run/agent-capacity-status.json")


@dataclass
class CapacityHold:
    """Outcome of evaluating the capacity-hold contract for one tick."""

    held: bool = False
    source: Optional[str] = None  # "hold_file" | "fallback" (when held)
    reason: str = ""
    guard_stale: bool = False  # primary guard stale, missing or invalid
    warn: Optional[str] = None  # warning to log when NOT held

    @property
    def summary(self) -> str:
        return f"source={self.source}: {self.reason}" if self.held else ""


def _file_age_s(path: Path) -> Optional[float]:
    """Age of ``path`` by mtime in seconds, or ``None`` when unreadable."""
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return None


def capacity_hold() -> CapacityHold:
    """Evaluate the capacity-hold contract (board card t_f637778f).

    Freshness is judged by file mtime (the guard rewrites the file every cycle
    even when the held state is unchanged, so ``since`` — the state-start stamp
    — must NOT be used to detect a dead guard). Missing or invalid files log a
    WARNING and behave as not held (after fallback evaluation).
    """
    hold = CapacityHold()
    from hermes_cli import kanban_db as _kb

    hold_path = _kb.kanban_home() / "kanban" / "dispatch-hold.json"
    data: Optional[dict] = None
    age = _file_age_s(hold_path)
    if age is None:
        hold.warn = f"capacity hold file missing: {hold_path}"
    else:
        try:
            parsed = json.loads(hold_path.read_text(encoding="utf-8-sig"))
            if not isinstance(parsed, dict) or not isinstance(parsed.get("held"), bool):
                raise ValueError("'held' must be a bool")
            data = parsed
        except (OSError, ValueError) as exc:
            hold.warn = f"capacity hold file invalid: {exc}"
    if data is not None and age is not None and age <= CAPACITY_HOLD_STALE_SECONDS:
        hold.held = bool(data["held"])
        hold.source = "hold_file"
        hold.reason = str(data.get("reason") or ("held" if data["held"] else "clear"))
        return hold
    # Primary guard stale, missing or invalid: fall back to the /run sensor.
    hold.guard_stale = True
    if age is not None and data is not None:
        hold.warn = f"capacity hold file stale ({age:.0f}s old > {CAPACITY_HOLD_STALE_SECONDS}s)"
    fb_age = _file_age_s(CAPACITY_FALLBACK_FILE)
    if fb_age is None:
        hold.warn = (
            f"{hold.warn or 'capacity guard down'}; "
            f"fallback sensor missing: {CAPACITY_FALLBACK_FILE}"
        )
        return hold
    try:
        fb = json.loads(CAPACITY_FALLBACK_FILE.read_text(encoding="utf-8-sig"))
        status = str(fb.get("status") or "")
    except (OSError, ValueError) as exc:
        hold.warn = f"{hold.warn or 'capacity guard down'}; fallback sensor invalid: {exc}"
        return hold
    if fb_age > CAPACITY_HOLD_STALE_SECONDS:
        hold.warn = (
            f"{hold.warn or 'capacity guard down'}; fallback sensor stale too ({fb_age:.0f}s)"
        )
        return hold
    if status == "critical":
        hold.held = True
        hold.source = "fallback"
        hold.reason = f"/run sensor status=critical ({fb.get('reasons') or 'n/a'})"
    return hold


def capacity_hold_for_tick(result: DispatchResult) -> CapacityHold:
    """Evaluate the hold once per tick, log it and stamp ``result``.

    While held, only P80+ rows are admitted by the lane loops; a dead guard
    never holds: the tick runs ungated and the watchdog alerts instead.
    """
    from hermes_cli import kanban_db as _kb

    hold = capacity_hold()
    if hold.warn:
        _kb._log.warning(
            "kanban dispatch: %s — continuing ungated (never hold on a dead guard)", hold.warn
        )
    if hold.held:
        _kb._log.info(
            "kanban dispatch: capacity hold ACTIVE (%s); admitting priority >= %d only this tick",
            hold.summary, CAPACITY_HOLD_MIN_PRIORITY,
        )
    result.capacity_hold = hold.summary or None
    result.capacity_guard_stale = hold.guard_stale
    return hold


def describe_suppression(results: Iterable[Optional[DispatchResult]]) -> str:
    """One line naming why the tick(s) held ready work back, or ``""``.

    ``active_pr=1, recent_success=2, rate_limited=1, skipped_locked=1,
    memory_pressure=critical`` — the respawn-guard reasons counted per task
    plus the tick-level holds. Feeds the "dispatcher stuck" warnings of the
    CLI daemon and the embedded gateway dispatcher, which otherwise report a
    bare zero-spawn count while ``hermes kanban tail`` is the only place the
    guard reason is written (#111910).
    """
    counts: dict[str, int] = {}
    pressure: Optional[str] = None
    hold: Optional[str] = None
    for res in results:
        if res is None:
            continue
        for _task_id, reason in res.respawn_guarded:
            counts[reason] = counts.get(reason, 0) + 1
        if res.rate_limited:
            counts["rate_limited"] = counts.get("rate_limited", 0) + len(res.rate_limited)
        if res.skipped_locked:
            counts["skipped_locked"] = counts.get("skipped_locked", 0) + 1
        if res.memory_pressure:
            pressure = res.memory_pressure
        if res.capacity_hold:
            hold = res.capacity_hold
    parts = [f"{k}={v}" for k, v in sorted(counts.items())]
    if pressure:
        parts.append(f"memory_pressure={pressure}")
    if hold:
        parts.append(f"capacity_hold={hold}")
    return ", ".join(parts)
