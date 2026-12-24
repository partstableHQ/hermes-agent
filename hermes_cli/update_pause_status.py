"""``hermes update --pause-status`` / ``--settle-pause``: is an update pause stuck, and end it safely.

Two separate facts keep gateways away from their clients: a live update's claim on the install (the
marker + checkout lock, ``update_lock``) and the restart debt of the gateways a pause stopped
(``update_pause_record``). Both are normal for minutes; past ``PAUSE_OVERDUE_SECONDS`` they are an
alert. Settling never stops a process and never starts one beside a live update: the claim of a
running update is refused, not broken.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import asdict, dataclass

from hermes_cli import update_lock, update_pause_record as pause_record

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PauseStatus:
    """``state``: ``clear``, ``updating`` (an update holds the install), ``paused`` (none does, and
    gateways are still owed a restart) or ``unknown`` (the record cannot be read)."""

    state: str
    alert: bool = False
    age_seconds: int = 0
    update_pid: int | None = None
    owed: tuple[str, ...] = ()
    detail: str | None = None


def _update_claim() -> tuple[int | None, float] | None:
    """``(pid, age)`` of the update holding the install, ``None`` when none does. Read-only: unlike
    ``read_live_update`` it never reclaims a dead marker."""
    path = update_lock.update_marker_path()
    try:
        raw = path.read_bytes()
    except OSError:
        raw = None
    held = update_lock.checkout_lock_held()
    if raw is None:
        return (None, 0.0) if held else None
    verdict, pid, _run = update_lock.judge_marker(raw)
    if verdict in {"live", "ours"} or held:
        return pid, update_lock.marker_age(path, raw)
    return None


def pause_status() -> PauseStatus:
    """What the install's marker, lock and pause record say now. Changes nothing."""
    path = pause_record.record_path()
    owed: list[str] = []
    since = time.time()
    if path.exists() or pause_record._claims(path):
        try:
            with pause_record._mutex():
                found, _held, redundant = pause_record._survey(path)
        except OSError as exc:
            return PauseStatus("unknown", alert=True, detail=str(exc))
        for src, body in found:
            if src not in redundant:
                owed += pause_record.owed_names(body["token"])
                since = min(since, body["token"].get("paused_at") or src.stat().st_mtime)
    claim = _update_claim()
    if claim is None and not owed:
        return PauseStatus("clear")
    age = max(time.time() - since, 0.0) if owed else 0.0
    pid = None
    if claim is not None:
        pid, held_for = claim
        age = max(age, held_for)
    return PauseStatus("updating" if claim is not None else "paused", age >= update_lock.PAUSE_OVERDUE_SECONDS,
                       int(age), pid, tuple(owed))


def describe(status: PauseStatus) -> str:
    """The operator's lines for *status*."""
    if status.state == "clear":
        return "✓ No update pause: no update holds this install and no gateway is owed a restart."
    if status.state == "unknown":
        return f"⚠ The paused-gateway record cannot be read: {status.detail}"
    minutes = status.age_seconds // 60
    who = f" (PID {status.update_pid})" if status.update_pid else ""
    head = (f"an update holds this install{who}, {minutes} min" if status.state == "updating"
            else f"no update is running, but one left gateways paused {minutes} min ago")
    lines = [f"{'⚠ Update pause overdue' if status.alert else '⏸ Update pause'}: {head}."]
    lines += [f"    owed a restart: {name}" for name in status.owed]
    if status.state == "updating" and status.alert:
        lines.append("    Gateways that are serving take work again. Wait for that update, or stop it and run: "
                     "hermes update --settle-pause")
    elif status.state == "paused":
        lines.append("    Restart them now: hermes update --settle-pause")
    return "\n".join(lines)


def warn_overdue() -> None:
    """After a launch's own recovery left the set owed: say so once it is overdue."""
    status = pause_status()
    if status.alert:
        logger.warning("Update pause alert: state=%s age=%ss owed=%d", status.state, status.age_seconds, len(status.owed))
        print(describe(status), file=sys.stderr)


def settle_pause() -> str | None:
    """Restart what a dead update left paused and let go of what cannot start; the refusal when an
    update still owns the install (its own exit resumes the set)."""
    if pause_record._live_update_elsewhere():  # also reclaims a dead marker nothing holds
        return "✗ Nothing settled: an update still owns this install. Wait for it to finish, or stop it first."
    pause_record.retire_redundant()
    for src, _body in pause_record.orphans():
        won = pause_record.claim(src)
        if won is not None:
            pause_record._resume_claimed(*won, settle=True)
    return None


def run(*, settle: bool, as_json: bool) -> int:
    """The command: print the status (after settling when asked). 0: nothing is wrong; 1: an alert,
    or a settle that left something owed."""
    refused = None
    if settle:
        try:
            refused = settle_pause()
        except OSError as exc:  # RecordUnknown / RetiredUnknown / RecordBusy
            refused = f"✗ Nothing settled: {exc}"
    status = pause_status()
    if as_json:
        print(json.dumps({**asdict(status), "refused": refused}))
    else:
        print("\n".join(filter(None, (refused, describe(status)))))
    return int(status.alert or refused is not None or (settle and bool(status.owed)))
