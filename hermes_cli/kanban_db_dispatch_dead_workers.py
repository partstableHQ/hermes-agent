"""Dead-worker death classes for the kanban dispatcher (t_650419a5 ratchet sibling).

Behavior sibling of ``hermes_cli.kanban_db_dispatch``: how one dead worker's exit status
is booked — the ``_DeadWorker``/``_CrashSweep`` records, and the exit-status → booking
mapping including the dedicated ``skills_unavailable`` class (a card whose pinned skills
never resolve on its assignee profile is parked on the FIRST occurrence, like a terminal
provider error, instead of requeueing into the same wall as a generic crash).

Facade seam: this sibling late-imports the facade's reap-registry reader
(``_classify_worker_exit``), exit-trailer reader (``_worker_log_exit_code``), worker-output
reader (``_worker_final_output``), exit-code kind map (``_exit_code_kind``) and the
protocol-violation sentence (``_PROTOCOL_VIOLATION_ERROR``) inside the functions that use
them — those stay in the facade, so tests monkeypatching facade attributes keep working.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class _DeadWorker:
    """How ``detect_crashed_workers`` should book one dead worker."""

    kind: str
    code: Optional[int]
    error_text: str
    event_kind: str
    event_payload: dict
    protocol_violation: bool = False
    rate_limited: bool = False
    """Rollback-tolerant: nothing sets this since the 2026-12-20
    refusal-as-failure flip (refusals book as ``crashed``); kept wired so the
    documented undo (neutral requeue) needs no code changes. The downstream
    plumbing it feeds — ``sweep.rate_limited``/``_last_rate_limited``/
    ``DispatchResult.rate_limited``, the suppression counter and the ops JSON
    ``rate_limited`` field — stays shape-stable, permanently empty."""
    terminal_provider: bool = False
    """``KANBAN_TERMINAL_PROVIDER_EXIT_CODE``: the provider rejected the worker's
    credential/model — trips the breaker on this first occurrence."""
    skills_unavailable: bool = False
    """``KANBAN_SKILLS_UNAVAILABLE_EXIT_CODE``: the card's pinned skills never resolve on
    its assignee profile — trips the breaker on this first occurrence too (t_650419a5)."""

    infrastructure: bool = False
    """``KANBAN_OWNER_DRAINING_EXIT_CODE``: the profile owner was draining, so the card is handed
    back like a spawn the host refused (#114720): never counted, retries spaced by
    ``check_respawn_guard``'s ``infrastructure_cooldown``."""

    @property
    def run_outcome(self) -> str:
        if self.infrastructure:
            return "spawn_failed"
        # Rollback-tolerant (see ``rate_limited``): the ``rate_limited`` branch
        # is dead since the 2026-12-20 refusal-as-failure flip — refusals
        # record as ``crashed``.
        return "rate_limited" if self.rate_limited else "crashed"


@dataclass
class _CrashSweep:
    """Everything ``detect_crashed_workers`` collects inside its reclaim txn."""

    crashed: list[str] = field(default_factory=list)
    rate_limited: list[str] = field(default_factory=list)
    # ``(task_id, pid, claimer, dead_worker)``: accounted after the txn via
    # ``_record_task_failure`` (needs its own write_txn).
    crash_details: list[tuple[str, int, str, _DeadWorker]] = field(default_factory=list)
    # Worker-exit observer payloads, fired only after every reclaim/accounting
    # txn has committed.
    exited_hook_payloads: list[dict] = field(default_factory=list)


def _classify_dead_worker(
    pid: int, claimer: Optional[str], exit_code=None, *, task_id: Optional[str] = None,
    board: Optional[str] = None,
) -> _DeadWorker:
    """Map a dead worker's reaped exit status to its reclaim bookkeeping.

    A clean exit or a crash carries the worker's own last output (``worker_output``
    in the event payload, appended to the error text) so the board and the retry
    worker see WHY instead of a bare label; a rate-limited requeue does not need it.
    """
    from hermes_cli import kanban_db_dispatch as _kdd
    dead = _classify_dead_worker_exit(pid, claimer, exit_code, task_id=task_id, board=board)
    if task_id and not dead.rate_limited:
        worker_output = _kdd._worker_final_output(task_id, board=board)
        if worker_output:
            dead.error_text += f"{_kdd.WORKER_OUTPUT_SEP}{worker_output!r}"
            dead.event_payload["worker_output"] = worker_output
    return dead


def _classify_dead_worker_exit(
    pid: int,
    claimer: Optional[str],
    exit_code=None,
    *,
    task_id: Optional[str] = None,
    board: Optional[str] = None,
) -> _DeadWorker:
    """Exit status -> reclaim bookkeeping, before the worker's own words are folded in.

    ``exit_code`` is the authority's exact-run result for a managed worker (a child of the
    profile owner, never of this dispatcher, so it cannot be reaped here). Otherwise the reap
    registry only knows children of THIS process; a per-tick dispatcher reads the exit trailer
    the worker left in its log instead, so the same death gets the same booking (protocol
    violation / rate-limit requeue / crash) as under the gateway-embedded dispatcher. A worker
    that never reached its exit epilogue (killed, OOM) leaves no trailer and stays a plain crash.
    """
    from hermes_cli import kanban_db_dispatch as _kdd
    kind, code = _kdd._classify_worker_exit(pid)
    if exit_code is not None:
        kind, code = _kdd._exit_code_kind(int(exit_code))
    elif kind == "unknown" and task_id:
        logged = _kdd._worker_log_exit_code(task_id, board=board)
        if logged is not None:
            kind, code = _kdd._exit_code_kind(logged)
    if kind == "clean_exit":
        # rc=0 while still ``running``: usually the work succeeded and only the
        # paperwork was skipped; the corrective sentence reaches the retry
        # worker via ``build_worker_context``.
        return _DeadWorker(
            kind, code, _kdd._PROTOCOL_VIOLATION_ERROR, "protocol_violation",
            # ``protocol_violation`` is the durable marker for
            # _protocol_violation_streak: _end_run copies this payload into the
            # run metadata.
            {"pid": pid, "claimer": claimer, "exit_code": code, "protocol_violation": True},
            protocol_violation=True,
        )
    if kind == "rate_limited":
        # CEO reset 2026-12-20: a provider refusal (zai 1302/429) is a FAILURE.
        # No neutral requeue and no 300s rate-limit cooldown: the run records
        # as a crash, the card's consecutive_failures increments, and the
        # breaker stops the card after kanban.failure_limit (2).
        # Undo: restore kanban_db_dispatch.py.bak-20261220-* (neutral requeue).
        return _DeadWorker(
            kind, code,
            f"pid {pid} exited rate-limited (quota wall, exit {code}) — provider refusal counts as a failure (CEO reset 2026-12-20)",
            "crashed",
            {"pid": pid, "claimer": claimer, "exit_kind": kind, "exit_code": code, "provider_refusal": True},
        )
    if kind == "owner_draining":
        return _DeadWorker(
            kind, code,
            f"pid {pid} handed the card back (exit {code}): the profile's gateway was still draining — "
            "not charged to the card; see `hermes update --pause-status`.",
            "spawn_failed",
            {"pid": pid, "claimer": claimer, "exit_kind": kind, "exit_code": code, "infrastructure": True},
            infrastructure=True,
        )
    if kind == "terminal_provider":
        # The worker classified its own provider failure as unhealable (credential
        # revoked, model gone): every further spawn would hit the same wall, so
        # ``_account_crashes`` trips the breaker now instead of after ``failure_limit``.
        return _DeadWorker(
            kind, code,
            f"pid {pid} exited on a terminal provider error (exit {code}): the provider rejected "
            "this profile's credential or model — fix the configuration, then unblock.",
            "crashed",
            {"pid": pid, "claimer": claimer, "exit_kind": kind, "exit_code": code, "terminal_provider": True},
            terminal_provider=True,
        )
    if kind == "skills_unavailable":
        # The card's own skills pins never resolve on this profile: every further spawn
        # raises the same ``kanban_skills_unavailable`` guard before the first turn, so
        # ``_account_crashes`` parks it NOW with the corrective sentence instead of
        # spending ``failure_limit`` spawns against a wall no retry can move (t_650419a5:
        # 4 identical requeues before anyone read the managed-worker traceback).
        return _DeadWorker(
            kind, code,
            f"pid {pid} exited on unavailable pinned skills (exit {code}): the card pins "
            "skill(s) its assignee profile does not have — install them on the profile, "
            "fix the pins (kanban edit), or reassign, then unblock.",
            "crashed",
            {"pid": pid, "claimer": claimer, "exit_kind": kind, "exit_code": code,
             "skills_unavailable": True},
            skills_unavailable=True,
        )
    if kind == "nonzero_exit":
        error_text = f"pid {pid} exited with code {code}"
    elif kind == "signaled":
        error_text = f"pid {pid} killed by signal {code}"
    else:
        error_text = f"pid {pid} not alive"
    event_payload = {"pid": pid, "claimer": claimer}
    if code is not None and kind != "unknown":
        event_payload["exit_kind"] = kind
        event_payload["exit_code"] = code
    return _DeadWorker(kind, code, error_text, "crashed", event_payload)
