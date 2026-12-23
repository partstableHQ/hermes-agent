"""The auto-decompose path carries the block-loop grace (Ripley QC t_11b83070).

The new list_triage_ids tests prove the filter; these prove the gateway tick and the
dispatcher actually hand the configured grace to it (the race in t_e3517120 happened on
that path, not on a direct list_triage_ids call).
"""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

from gateway import kanban_watchers as kw
from gateway import kanban_watchers_dispatcher as kwd
from gateway.kanban_watchers_common import _to_thread_process_service
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli.config import load_config


def _dispatcher():
    settings = kwd._DispatcherSettings(60.0, None, None, 2, 0, True, None, None)
    return kwd._KanbanDispatcher(SimpleNamespace(DEFAULT_BOARD="default"), settings)


def test_auto_decompose_tick_passes_grace_to_list_triage_ids(monkeypatch, tmp_path):
    import hermes_cli

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(kwd, "_board_slugs", lambda kb: ["default"])
    calls = []

    def fake_list(**kw):
        calls.append(kw)
        return []

    fake = SimpleNamespace(list_triage_ids=fake_list, decompose_task=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "hermes_cli.kanban_decompose", fake)
    monkeypatch.setattr(hermes_cli, "kanban_decompose", fake, raising=False)

    asyncio.run(_to_thread_process_service(_dispatcher().auto_decompose_tick, 5, 900))
    assert calls == [{"min_triage_age_seconds": 900}]


def test_gateway_loop_hands_configured_grace_to_the_tick(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(
        "kanban:\n  auto_decompose_block_loop_grace_seconds: 1234\n", encoding="utf-8"
    )
    kanban_cfg = load_config().get("kanban", {})
    seen = []

    class _Rec(kwd._KanbanDispatcher):
        def auto_decompose_tick(self, per_tick, grace=0):
            seen.append(grace)
            return 0

        def ready_nonempty(self):
            return False

        def tick_once(self):
            runner._running = False
            return []

    monkeypatch.setattr(kw, "_KanbanDispatcher", _Rec)
    monkeypatch.setattr(kw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(kw, "_resolve_auto_decompose_settings", lambda _lc: (True, 3))
    monkeypatch.setattr(kw, "_log_spawn_results", lambda _results: True)

    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._kanban_dispatcher_boot = lambda: (load_config, kb, kanban_cfg)
    runner._release_kanban_dispatcher_lock = lambda: None

    async def _no_wait(interval):
        return None

    runner._sleep_between_ticks = _no_wait
    asyncio.run(runner._kanban_dispatcher_watcher())
    assert seen == [1234]
