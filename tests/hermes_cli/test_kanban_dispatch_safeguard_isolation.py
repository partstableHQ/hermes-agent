"""The suite never runs the dispatcher under the host's fleet safeguard caps.

Unset, ``FLEET_SAFEGUARD_CONFIG`` falls back to the fleet box's live config, so on a box
that carries it every dispatch test ran under production seat caps while CI runners (no
such file) did not. ``tests/conftest.py`` pins the path to a missing file for every test.
"""

from __future__ import annotations

from hermes_cli.kanban_db_dispatch_safeguard import _SafeguardSpawnGate


def test_default_test_env_has_no_safeguard_gate():
    assert _SafeguardSpawnGate.load({}) is None
