"""DELIBERATE FAILURE — Sentinel CI re-arm canary (kanban task t_a64e9130).

This test is INTENTIONALLY failing. Its only purpose is to prove the
main-branch gate (ruleset 29046988, required status check context
"All required checks pass (v2)") still BLOCKS merges when a required
check is red: re-enabled != re-armed (Sentinel condition 7).

The canary PR carrying this file must NOT be merged, by anyone, ever.
Cleanup after evidence capture: close the canary PR and delete branch
sentinel/ci-canary-rearm-t_a64e9130.
"""


def test_sentinel_rearm_canary_deliberate_failure_t_a64e9130():
    assert False, (
        "INTENTIONAL canary failure - Sentinel re-arm verification t_a64e9130. "
        "If a PR carrying this test merges with this red required check, the "
        "branch gate is dead: page P0, merge nothing."
    )
