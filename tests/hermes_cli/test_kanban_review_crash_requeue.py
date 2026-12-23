"""Regression lock for t_45d05b55: a crashed worker on a review-sourced run
must requeue the card back to ``review``, never to ``ready`` as if it were a
fresh implementation task — and the existing unified failure-budget breaker
(``DEFAULT_FAILURE_LIMIT``) must still trip on repeated real crashes even
when the card is review-sourced, with ``unblock_task`` restoring it to
``review`` afterwards (never silently dropping the review lane).

Triage context (t_c02d6bbd / t_cf2afc32, 2026-12-11): a card that reached
``review`` kept getting claimed and re-run after each crash-requeue, 11
zombie runs feeding 6 duplicate crash-detector pages. Reading the live
dispatcher (``_retry_status_for_run`` / ``_record_task_failure`` in
kanban_db.py / kanban_db_dispatch.py) and t_cf2afc32's own task_events shows
every one of those 11 crash-requeues already carried ``retry_status:
"review"`` — the dispatcher never flipped the card's identity to generic
``ready`` work. The actual amplifiers were (a) the crash-detector's
pre-t_de804f72 lack of save-state-in-loop + per-task dedupe (fixed and
verified live, sha 3b435933...), and (b) ``unblock_task`` deliberately
resetting ``consecutive_failures`` on every manual unblock (documented
"fresh start for the retry budget", #35072) while an automated
BLOCKED/UNBLOCK comment bot cycled through an extended provider outage,
re-arming the 2-strike breaker each time.

These tests lock in the already-correct behaviour so a future change to
either function cannot silently regress it, and give acceptance criterion 3
(t_45d05b55) a real green run instead of narrative-only evidence.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    return home


def _row(conn, tid):
    return conn.execute(
        "SELECT status, consecutive_failures, current_run_id FROM tasks WHERE id = ?",
        (tid,),
    ).fetchone()


def _latest_claimed_payload(conn, tid):
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'claimed' "
        "ORDER BY id DESC LIMIT 1",
        (tid,),
    ).fetchone()
    return kb._json_dict(row["payload"]) if row else {}


def _latest_crash_payload(conn, tid):
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind IN "
        "('crashed', 'rate_limited') ORDER BY id DESC LIMIT 1",
        (tid,),
    ).fetchone()
    return kb._json_dict(row["payload"]) if row else {}


def _crash_dead_worker(conn, tid: str, pid: int) -> None:
    """Review-claim ``tid``, then simulate its worker process dying outright
    (no exit-trailer log == a bare dead-pid crash, not a clean protocol
    violation and not a rate-limit requeue)."""
    claimed = kb.claim_review_task(conn, tid)
    assert claimed is not None, "expected a review-sourced claim to succeed"
    conn.execute(
        "UPDATE tasks SET worker_pid = ?, worker_started_at = NULL, started_at = ? "
        "WHERE id = ?",
        (pid, int(time.time()) - 120, tid),
    )
    conn.commit()


def _make_review_task(conn, title: str) -> str:
    tid = kb.create_task(conn, title=title, assignee="worker")
    kb.claim_task(conn, tid)
    run_id = kb.get_task(conn, tid).current_run_id
    ok = kb.request_review(conn, tid, summary="implementation complete", expected_run_id=run_id)
    assert ok is True
    assert kb.get_task(conn, tid).status == "review"
    return tid


# ---------------------------------------------------------------------------
# Acceptance 1: a single crash on a review-sourced run requeues to review.
# ---------------------------------------------------------------------------


def test_crash_during_review_run_requeues_to_review(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        tid = _make_review_task(conn, "t_cf2afc32-style capture setup")

        _crash_dead_worker(conn, tid, pid=81001)
        crashed = kbd.detect_crashed_workers(conn)
        assert crashed == [tid]

        row = _row(conn, tid)
        # The card lands back in ``review`` -- NOT ``ready``, which would
        # hand it to a generic implementer run as if it were fresh work.
        assert row["status"] == "review"
        assert row["consecutive_failures"] == 1

        claimed_payload = _latest_claimed_payload(conn, tid)
        assert claimed_payload.get("source_status") == "review"
        crash_payload = _latest_crash_payload(conn, tid)
        assert crash_payload.get("retry_status") == "review"


# ---------------------------------------------------------------------------
# Acceptance 1b: a rate-limited exit on a review-sourced run also returns to
# review and, per the documented quota-wall exemption, never burns the
# unified failure budget.
# ---------------------------------------------------------------------------


def test_rate_limited_exit_during_review_run_requeues_to_review_and_counts_a_failure(
    kanban_home: Path,
) -> None:
    with kbc.connect() as conn:
        tid = _make_review_task(conn, "provider-429 during review handoff")
        claimed = kb.claim_review_task(conn, tid)
        assert claimed is not None

        log = kb.worker_log_path(tid)
        log.parent.mkdir(parents=True, exist_ok=True)
        from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER

        with open(log, "a", encoding="utf-8") as f:
            f.write(f"rate limited\n\n{KANBAN_WORKER_EXIT_TRAILER}{kb.KANBAN_RATE_LIMIT_EXIT_CODE}\n")
        conn.execute(
            "UPDATE tasks SET worker_pid = ?, worker_started_at = NULL, started_at = ? "
            "WHERE id = ?",
            (81002, int(time.time()) - 120, tid),
        )
        conn.commit()

        kbd.detect_crashed_workers(conn)
        row = _row(conn, tid)
        assert row["status"] == "review"
        # A provider refusal (exit 75) is a failure: it counts against the
        # breaker like any crash, and the crash event marks it as a refusal.
        assert row["consecutive_failures"] == 1
        assert _latest_crash_payload(conn, tid).get("provider_refusal") is True


# ---------------------------------------------------------------------------
# Acceptance 1c: repeated REAL crashes on a review-sourced run still trip the
# unified 2-strike breaker (DEFAULT_FAILURE_LIMIT) -- the card is not allowed
# to zombie-loop forever even while review-sourced -- and unblock_task
# restores it to review, never to a bare ready/implementation lane.
# ---------------------------------------------------------------------------


def test_repeated_review_crashes_trip_breaker_then_unblock_restores_review(
    kanban_home: Path,
) -> None:
    with kbc.connect() as conn:
        tid = _make_review_task(conn, "zombie-loop candidate")

        for i in range(kbd.DEFAULT_FAILURE_LIMIT):
            _crash_dead_worker(conn, tid, pid=82000 + i)
            kbd.detect_crashed_workers(conn)

        row = _row(conn, tid)
        assert row["status"] == "blocked", "breaker must still trip for a review-sourced card"
        assert row["consecutive_failures"] == kbd.DEFAULT_FAILURE_LIMIT

        ok = kb.unblock_task(conn, tid)
        assert ok is True
        # Restored to review (its source phase), not dumped into ready as a
        # fresh implementation task.
        assert kb.get_task(conn, tid).status == "review"
