"""Bind a provider route onto a live agent in place, and put the primary route back.

``bind_route_entry`` is the fallback chain's swap (client, pool, compressor, reasoning,
extra_body) shared with per-turn routes such as the voice-chat model; ``reinstall_primary_runtime``
is the inverse that ``restore_primary_runtime`` runs once its gates pass.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, NamedTuple, Optional, Tuple

from utils import base_url_host_matches

logger = logging.getLogger(__name__)


class RouteEntryClient(NamedTuple):
    """What the fallback swap builds for an entry. ``client`` is None when the provider has no
    usable client; ``model`` is normalized for the provider (a MoA entry keeps its preset name)."""

    client: Any
    model: str
    api_mode_explicit: bool
    api_mode: str
    pool_choice: Any = None  # hermes_cli.runtime_provider.PoolChoice: the pool entry whose key the client carries


def resolve_route_entry_client(entry: dict[str, Any], provider: str, model: str, *,
                               raw_codex: bool = True) -> RouteEntryClient:
    """The client :func:`bind_route_entry` binds for ``entry``, shared with ``hermes fallback check
    --live`` so a readiness probe talks to exactly what the swap would. ``raw_codex=False`` returns
    the chat-completions adapter for Codex/Responses providers. A registry API-key provider's key
    comes from its credential pool the way a direct pick takes it; the pool is not touched until the
    caller commits ``pool_choice``."""
    from agent.auxiliary_client import resolve_provider_client
    from agent.chat_completion_helpers import _fallback_api_mode_hint
    from hermes_cli.fallback_config import resolve_entry_api_key
    from hermes_cli.runtime_provider import PoolChoice
    # Pass the entry's base_url/api_key so custom endpoints (Ollama Cloud) resolve instead
    # of falling through to OpenRouter defaults.
    base_url_hint = (entry.get("base_url") or "").strip() or None
    api_key_hint = resolve_entry_api_key(entry)
    api_mode_explicit, api_mode = _fallback_api_mode_hint(entry, provider, base_url_hint)
    # Ollama Cloud: OLLAMA_API_KEY from env when the entry has no key. Host match, not
    # substring — GHSA-76xc-57q6-vm5m.
    if base_url_hint and base_url_host_matches(base_url_hint, "ollama.com") and not api_key_hint:
        from agent.secret_scope import get_secret
        api_key_hint = get_secret("OLLAMA_API_KEY") or None
    choice = PoolChoice(model) if provider != "moa" else None  # MoA keys stay with the preset's own resolution
    client, _resolved_model = resolve_provider_client(
        provider, model=model, raw_codex=raw_codex, explicit_base_url=base_url_hint, explicit_api_key=api_key_hint,
        api_mode=api_mode, pool_choice=choice)
    if client is not None and provider != "moa":
        try:
            from hermes_cli.model_normalize import normalize_model_for_provider
            model = normalize_model_for_provider(model, provider)
        except Exception as norm_err:  # health: allow BLE001 -- a bad catalog entry keeps the raw id
            logger.warning("Could not normalize fallback model %r for provider %r: %s", model, provider, norm_err)
    return RouteEntryClient(client, model, api_mode_explicit, api_mode, choice if client is not None else None)


class CrossVendorRouteMismatchError(RuntimeError):
    """Raised instead of letting a request go out when ``agent.model``/``provider``/
    ``base_url`` disagree with the live transport (``agent.client`` / ``_client_kwargs``)
    about which vendor it is talking to. This is the fail-fast backstop for the
    "poison retry" class of bug: a half-finished route swap that left the agent's
    declared identity pointing at one vendor while its actual connection still dials
    another produces a raw, confusing 404 if the request is sent anyway. Surfacing a
    named error here instead is defense-in-depth alongside the atomic swap/rollback in
    :func:`bind_route_entry` — this should never fire once that rollback is in place,
    but any future code path that mutates identity and transport in separate steps
    would trip it rather than silently cross-wiring a vendor's model name onto another
    vendor's endpoint."""


def assert_route_identity_consistent(agent: Any) -> None:
    """Fail fast with a clear error when the declared route (``provider``/``model``/
    ``base_url``) and the live OpenAI-wire transport (``_client_kwargs``) have drifted
    apart — the shape of the cross-vendor "poison retry" bug. No-op for api modes
    without a simple single ``base_url``/``api_key`` pair (anthropic_messages has its
    own ``_anthropic_base_url`` carrier, bedrock/MoA have no per-request base_url at all)."""
    if getattr(agent, "api_mode", None) != "chat_completions":
        return
    client_kwargs = getattr(agent, "_client_kwargs", None)
    if not isinstance(client_kwargs, dict) or not client_kwargs:
        return  # never bound yet (e.g. a bare test double) — nothing to compare against
    kw_base_url = client_kwargs.get("base_url")
    agent_base_url = getattr(agent, "base_url", None)
    if kw_base_url is None or agent_base_url is None:
        return
    from hermes_cli.route_identity import normalize_route_base_url
    if normalize_route_base_url(str(kw_base_url)) != normalize_route_base_url(str(agent_base_url)):
        raise CrossVendorRouteMismatchError(
            f"cross-vendor retry mismatch: agent is declared as {agent.provider}/{agent.model} "
            f"at {agent_base_url!r}, but its live client is still wired to {kw_base_url!r} "
            "— refusing to send a request that would leak one vendor's model name onto "
            "another vendor's endpoint. This indicates a route swap failed partway through; "
            "retry should fall back or restore cleanly instead of reaching this check."
        )


def _snapshot_route_runtime(agent: Any) -> dict[str, Any]:
    """Capture every attribute :func:`bind_route_entry` mutates, so a swap that raises
    partway through can be rolled back to an exactly self-consistent prior state (identity
    and live transport restored together, never just one half of the pair)."""
    return {
        "model": agent.model, "provider": agent.provider,
        "requested_provider": getattr(agent, "requested_provider", agent.provider),
        "base_url": agent.base_url, "api_mode": agent.api_mode,
        "api_key": getattr(agent, "api_key", None),
        "reasoning_echo_flag": getattr(agent, "_reasoning_echo_flag", False),
        "explicit_route_api_key": getattr(agent, "_explicit_route_api_key", None),
        "explicit_route_entry": getattr(agent, "_explicit_route_entry", None),
        "config_context_length": getattr(agent, "_config_context_length", None),
        "fallback_activated": getattr(agent, "_fallback_activated", False),
        "route_pool_choice": getattr(agent, "_route_pool_choice", None),
        "credential_pool": getattr(agent, "_credential_pool", None),
        "credential_pool_entry_id": getattr(agent, "_credential_pool_entry_id", None),
        "client": getattr(agent, "client", None),
        "client_kwargs": dict(getattr(agent, "_client_kwargs", {}) or {}),
        "anthropic_client": getattr(agent, "_anthropic_client", None),
        "anthropic_api_key": getattr(agent, "_anthropic_api_key", None),
        "anthropic_base_url": getattr(agent, "_anthropic_base_url", None),
        "is_anthropic_oauth": getattr(agent, "_is_anthropic_oauth", None),
        "use_prompt_caching": getattr(agent, "_use_prompt_caching", None),
        "use_native_cache_layout": getattr(agent, "_use_native_cache_layout", None),
        "runtime_capabilities": getattr(agent, "runtime_capabilities", None),
    }


def _restore_route_runtime(agent: Any, snap: dict[str, Any]) -> None:
    """Put every field :func:`_snapshot_route_runtime` captured back exactly as it was.
    Restores identity (model/provider/base_url/api_mode/api_key) ATOMICALLY with the live
    transport (client/_client_kwargs/anthropic client) so the two can never disagree about
    which vendor they talk to after a failed swap — the caller (``try_activate_fallback``)
    is then free to log the failure and try the next candidate, or give up, from a clean
    state instead of a half-swapped one."""
    agent.model, agent.provider = snap["model"], snap["provider"]
    agent.requested_provider = snap["requested_provider"]
    agent.base_url, agent.api_mode = snap["base_url"], snap["api_mode"]
    agent.api_key = snap["api_key"]
    agent._reasoning_echo_flag = snap["reasoning_echo_flag"]
    agent._explicit_route_api_key = snap["explicit_route_api_key"]
    agent._explicit_route_entry = snap["explicit_route_entry"]
    agent._config_context_length = snap["config_context_length"]
    agent._fallback_activated = snap["fallback_activated"]
    agent._route_pool_choice = snap["route_pool_choice"]
    agent._credential_pool = snap["credential_pool"]
    agent._credential_pool_entry_id = snap["credential_pool_entry_id"]
    agent.client = snap["client"]
    agent._client_kwargs = dict(snap["client_kwargs"])
    agent._anthropic_client = snap["anthropic_client"]
    agent._anthropic_api_key = snap["anthropic_api_key"]
    agent._anthropic_base_url = snap["anthropic_base_url"]
    agent._is_anthropic_oauth = snap["is_anthropic_oauth"]
    agent._use_prompt_caching = snap["use_prompt_caching"]
    agent._use_native_cache_layout = snap["use_native_cache_layout"]
    agent.runtime_capabilities = snap["runtime_capabilities"]
    if hasattr(agent, "_transport_cache"):
        agent._transport_cache.clear()
    from agent.route_verdicts import reset_route_verdicts
    reset_route_verdicts(agent)


def bind_route_entry(agent: Any, entry: dict[str, Any], provider: str, model: str, *,
                     commit_pool_choice: bool = True) -> Optional[tuple[str, str]]:
    """Swap ``agent`` onto ``entry`` (a fallback-chain-shaped dict). Returns ``(old_model,
    old_provider)``, or None when the provider has no usable client. Sets ``_fallback_activated``
    so the next turn's ``restore_primary_runtime`` reverts it; raises on a failed swap.
    ``commit_pool_choice=False`` leaves the pool's pick uncounted in ``agent._route_pool_choice``
    for a caller that may still refuse the route (it calls ``.commit()`` once it keeps it)."""
    from agent.chat_completion_helpers import (
        _fallback_api_mode_resolved, _rebind_fallback_credential_pool,
        _reresolve_fallback_reasoning_config, _rescope_fallback_extra_body, _update_fallback_context_compressor,
    )
    # raw_codex=True: the main agent needs direct responses.stream() access for Codex providers.
    route = resolve_route_entry_client(entry, provider, model)
    client, model, api_mode_explicit, api_mode = route.client, route.model, route.api_mode_explicit, route.api_mode
    if client is None:
        return None
    if provider == "moa":
        # A MoA entry means the preset itself, exactly like ``provider: moa`` in config. The client
        # is the preset's aggregator and only proves the preset resolves; bind the facade with the
        # same pins every other MoA build site uses (#112525, #112623).
        base_url, api_mode = "moa://local", "chat_completions"
    else:
        base_url = str(client.base_url)
        from hermes_cli.providers import is_actual_route
        if is_actual_route(provider, base_url):
            api_mode = "chat_completions"
        elif not api_mode_explicit and api_mode == "chat_completions":
            api_mode = _fallback_api_mode_resolved(agent, provider, model, base_url)

    from agent.route_verdicts import reset_route_verdicts, save_primary_route_verdicts
    save_primary_route_verdicts(agent)  # before the swap: stamped with the endpoint that earned them
    old_model, old_provider, old_base_url = agent.model, agent.provider, agent.base_url
    # Full pre-swap snapshot (#poison-retry): everything below this point is mutated in
    # separate steps (identity attrs, then credential pool, then the client/_client_kwargs
    # that actually carry the request). If any step after the identity assignment raises,
    # the caller's except-and-try-next-candidate (chat_completion_helpers.try_activate_fallback)
    # must never see a half-swapped agent whose declared model/provider says the NEW vendor
    # while its live client/_client_kwargs still dial the OLD vendor's real endpoint — that
    # mismatch is exactly the cross-vendor "poison retry" (new model name sent over the old
    # connection, e.g. a GLM model name reaching a still-bound Google endpoint) that produces
    # a raw 404 instead of a clean retry/fallback. Restoring this snapshot on failure keeps
    # the agent's identity and transport atomic as a pair.
    _pre_swap_snapshot = _snapshot_route_runtime(agent)
    try:
        # Remember an explicitly configured key so the pre-request Anthropic refresh does not replace it.
        from hermes_cli.fallback_config import resolve_entry_api_key
        agent._explicit_route_api_key = resolve_entry_api_key(entry) or None
        agent._explicit_route_entry = entry  # its key_env is re-read on refresh, so a rotated key follows
        # Clear the per-config context_length override so the new model's own context window is
        # resolved instead of the previous model's stale value (#22387).
        agent._config_context_length = None
        agent.model, agent.provider, agent.requested_provider = model, provider, provider
        agent.base_url, agent.api_mode = base_url, api_mode
        # reasoning_content echo opt-in travels with the active provider; restore_primary_runtime reverts it.
        agent._reasoning_echo_flag = bool(entry.get("reasoning_echo", False))
        if hasattr(agent, "_transport_cache"):
            agent._transport_cache.clear()
        reset_route_verdicts(agent)
        agent._fallback_activated = True

        choice = agent._route_pool_choice = route.pool_choice
        _rebind_fallback_credential_pool(agent, provider, model, choice.pool if choice is not None else None)
        if provider == "moa":
            from agent.moa_loop import bind_moa_runtime
            bind_moa_runtime(agent, model)
        else:
            from agent.client_lifecycle import _swap_fallback_clients
            _swap_fallback_clients(agent, client, provider, model, base_url, api_mode)

        from agent.agent_runtime_helpers import sync_credential_pool_entry_id
        sync_credential_pool_entry_id(agent)

        agent._use_prompt_caching, agent._use_native_cache_layout = agent._anthropic_prompt_cache_policy(
            provider=provider, base_url=base_url, api_mode=api_mode, model=model)
        agent._ensure_lmstudio_runtime_loaded()  # LM Studio: preload before probing context length
        _update_fallback_context_compressor(agent)
        _reresolve_fallback_reasoning_config(agent)
        _rescope_fallback_extra_body(agent, old_model, old_provider, old_base_url)
        if commit_pool_choice and choice is not None:
            choice.commit()
        return old_model, old_provider
    except Exception:
        _restore_route_runtime(agent, _pre_swap_snapshot)
        raise


def reinstall_runtime_snapshot(agent: Any, rt: dict[str, Any]) -> None:
    """Put ``agent`` on the runtime recorded in ``rt`` (a ``_primary_runtime``-shaped snapshot):
    identity, client, caching flags, compressor, reasoning and prompt identity. Credential pool
    and fallback bookkeeping are the caller's. Raises on failure."""
    from agent.agent_runtime_helpers import (
        _apply_primary_runtime_fields, _rebuild_primary_client, _restore_runtime_capabilities,
    )
    _apply_primary_runtime_fields(agent, rt)
    from agent.route_verdicts import reset_route_verdicts
    reset_route_verdicts(agent)
    _restore_runtime_capabilities(agent, rt)
    agent._use_prompt_caching = rt["use_prompt_caching"]
    # Default to native layout for snapshots predating the native-vs-proxy split.
    agent._use_native_cache_layout = rt.get(
        "use_native_cache_layout",
        agent.api_mode == "anthropic_messages" and agent.provider == "anthropic",
    )
    # An operator cache disable (_cache_disabled) must survive snapshot restoration.
    if getattr(agent, "_cache_disabled", False):
        agent._use_prompt_caching = False
        agent._use_native_cache_layout = False
    _rebuild_primary_client(agent, rt, reason="restore_primary")
    agent.context_compressor.update_model(
        model=rt["compressor_model"], context_length=rt["compressor_context_length"],
        base_url=rt["compressor_base_url"], api_key=rt["compressor_api_key"],
        provider=rt["compressor_provider"], api_mode=rt.get("compressor_api_mode", ""),
    )
    # Same rule as fallback activation: refresh an existing verdict only; never-probed sessions stay lazy.
    if getattr(agent, "_compression_feasibility_checked", False) is True:
        from agent.conversation_compression_feasibility import revalidate_compression_feasibility
        revalidate_compression_feasibility(agent)
    # Older snapshots have no reasoning_config; keep the current value.
    saved_reasoning = rt.get("reasoning_config")
    if saved_reasoning is not None:
        agent.reasoning_config = dict(saved_reasoning)
    # Reset the stale-call circuit breaker: its streak measured the route being left.
    from agent.chat_completion_helpers import _reset_stale_streak, rewrite_prompt_model_identity
    _reset_stale_streak(agent)
    # Undo the identity rewrite so the prompt is byte-identical to the stored copy again
    # (prefix cache match).
    rewrite_prompt_model_identity(agent, rt["model"], rt["provider"])


def reinstall_primary_runtime(
    agent: Any, rt: dict[str, Any], primary_provider: str, primary_model: str, matches_primary,
    load_primary_pool, prefetched_pool=None, prefetched: bool = False,
) -> None:
    """Put ``agent`` back on its ``_primary_runtime`` snapshot ``rt`` and clear the fallback state."""
    from agent.agent_runtime_helpers import _rebind_primary_credential_pool
    reinstall_runtime_snapshot(agent, rt)
    _rebind_primary_credential_pool(
        agent, primary_provider, primary_model, matches_primary, load_primary_pool, prefetched_pool, prefetched
    )
    from agent.route_verdicts import restore_primary_route_verdicts
    restore_primary_route_verdicts(agent, rt)
    agent._explicit_route_api_key = agent._explicit_route_entry = None
    agent._fallback_activated = False
    agent._fallback_index = 0
    agent._rate_limit_backoff_count = 0
