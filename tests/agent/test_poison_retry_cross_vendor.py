"""Regression tests for the "poison retry" cross-vendor model/endpoint leak (t_05bfaf42).

Incident: tony-lean's primary (google/gemini) hit its free-tier daily 429, fell back to the
shared-fleet zai/glm key, and when THAT key also 429'd (concurrency cap shared across many
profiles), the retry/fallback machinery produced a raw 404 by sending the GLM model name to
Google's endpoint instead of either (a) retrying zai/glm against its own endpoint, or (b)
cleanly giving up / restoring the primary. Root cause: ``agent.route_binding.bind_route_entry``
mutated the agent's declared identity (``model``/``provider``/``base_url``) in one step and
rebuilt the live transport (``client`` / ``_client_kwargs``) in a LATER step; an exception
raised in between (e.g. the shared zai pool rebind racing another profile's concurrent
mutation) left the two halves disagreeing about which vendor they were talking to, and the
caller's except-and-try-next-candidate swallowed the exception without rolling anything back.

These tests cover the three acceptance points directly:
  1. a 429 from zai/glm retries zai/glm only, never Google (``test_second_zai_429_...``)
  2. a 429 from Google falls back to zai/glm with the correct model name (``test_google_429_...``)
  3. a mid-swap failure fails CLEANLY (full rollback, or the fail-fast guard), never a raw
     cross-vendor 404 (``test_failed_fallback_swap_rolls_back_atomically``,
     ``test_assert_route_identity_consistent_raises_on_drift``)
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agent.error_classifier import FailoverReason
from agent.route_binding import CrossVendorRouteMismatchError, assert_route_identity_consistent
from run_agent import AIAgent

_GOOGLE_URL = "https://generativelanguage.googleapis.com/v1beta"
_ZAI_URL = "https://open.bigmodel.cn/api/coding/paas/v4"


def _fallback_client(base_url: str):
    client = MagicMock()
    client.api_key, client.base_url = "«redacted:sk-zai…»", base_url
    client._custom_headers = None
    client.default_headers = None
    return client


def _make_agent(fallback_chain):
    """A primary=google/gemini agent with the given zai/glm fallback chain configured."""
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        patch("agent.context_compressor.get_model_context_length", return_value=200_000),
    ):
        agent = AIAgent(
            api_key="«redacted:AIza…»",
            base_url=_GOOGLE_URL,
            provider="google",
            model="gemini-3.8-flash",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=fallback_chain,
        )
    agent.client = MagicMock()
    agent.client.base_url = _GOOGLE_URL
    # Mirror what a real primary init leaves in _client_kwargs — the thing the live
    # transport actually reads, independent of the plain agent.base_url attribute.
    agent._client_kwargs = {"api_key": agent.api_key, "base_url": _GOOGLE_URL}
    return agent


def _fb_chain():
    return [{"provider": "zai", "model": "glm-5.3-flash", "base_url": _ZAI_URL}]


def test_second_zai_429_stays_on_zai_never_reaches_google():
    """(1) A 429 from the already-active zai/glm fallback must retry zai/glm only."""
    agent = _make_agent(_fb_chain())
    with patch("agent.auxiliary_client.resolve_provider_client",
               return_value=(_fallback_client(_ZAI_URL), "glm-5.3-flash")):
        # Google 429'd first -> fallback activates onto zai/glm.
        assert agent._try_activate_fallback(reason=FailoverReason.rate_limit) is True
        assert (agent.provider, agent.model) == ("zai", "glm-5.3-flash")
        assert agent._client_kwargs["base_url"] == _ZAI_URL

        # The shared-fleet zai key now 429s too (concurrency cap). The chain is a single
        # entry already consumed, so this must NOT resurrect Google with the GLM model name.
        second = agent._try_activate_fallback(reason=FailoverReason.rate_limit)

    assert second is False
    assert (agent.provider, agent.model) == ("zai", "glm-5.3-flash"), (
        "a second zai 429 must not mutate the declared model/provider away from zai/glm"
    )
    assert agent.base_url.rstrip("/") == _ZAI_URL.rstrip("/")
    assert agent._client_kwargs["base_url"] == _ZAI_URL, (
        "the live transport must still point at zai — no cross-vendor leak to Google"
    )
    assert_route_identity_consistent(agent)  # must not raise: identity and transport agree


def test_google_429_falls_back_to_zai_with_correct_model_name():
    """(2) A 429 from Google (primary) must fall back to zai/glm with zai's own model name,
    never Google's model name riding on the zai endpoint or vice versa."""
    agent = _make_agent(_fb_chain())
    with patch("agent.auxiliary_client.resolve_provider_client",
               return_value=(_fallback_client(_ZAI_URL), "glm-5.3-flash")):
        activated = agent._try_activate_fallback(reason=FailoverReason.rate_limit)

    assert activated is True
    assert (agent.provider, agent.model) == ("zai", "glm-5.3-flash")
    assert agent.base_url.rstrip("/") == _ZAI_URL.rstrip("/")
    assert agent._client_kwargs["base_url"] == _ZAI_URL
    assert agent._client_kwargs["base_url"] != _GOOGLE_URL
    assert_route_identity_consistent(agent)


def test_failed_fallback_swap_rolls_back_atomically():
    """(3) When the fallback swap raises PARTWAY through (e.g. the shared zai pool rebind
    racing a concurrent profile's mutation), the agent must land back on a fully consistent
    PRIMARY state (model, provider, base_url AND the live client/_client_kwargs together) —
    never the poisoned hybrid of "declared as zai/glm" + "transport still wired to Google".

    Without the atomic snapshot/rollback in ``bind_route_entry``, this fails: the old code set
    ``agent.model``/``provider``/``base_url`` to zai/glm BEFORE the credential-pool rebind that
    is patched to raise here, and the exception handler in ``try_activate_fallback`` only logs
    and continues — it never undoes that mutation, leaving ``agent.model == \"glm-5.3-flash\"``
    while ``agent._client_kwargs[\"base_url\"]`` is still Google's (the exact poison-retry bug).
    """
    agent = _make_agent(_fb_chain())
    orig_model, orig_provider, orig_base_url = agent.model, agent.provider, agent.base_url
    orig_client = agent.client

    with (
        patch("agent.auxiliary_client.resolve_provider_client",
              return_value=(_fallback_client(_ZAI_URL), "glm-5.3-flash")),
        patch("agent.chat_completion_helpers._rebind_fallback_credential_pool",
              side_effect=RuntimeError("shared zai pool: concurrent mutation race")),
    ):
        activated = agent._try_activate_fallback(reason=FailoverReason.rate_limit)

    assert activated is False, "the chain had one entry and that entry's swap raised"
    assert (agent.model, agent.provider) == (orig_model, orig_provider), (
        "a mid-swap failure must restore the ORIGINAL model/provider, not strand the agent "
        "on the fallback's model name"
    )
    assert agent.base_url == orig_base_url
    assert agent.client is orig_client, "the live client must be restored, not left half-swapped"
    assert agent._client_kwargs["base_url"] == _GOOGLE_URL, (
        "transport must agree with the restored identity — no Google-endpoint/GLM-model mix"
    )
    assert_route_identity_consistent(agent)  # fully consistent after rollback: must not raise


def test_assert_route_identity_consistent_raises_on_drift():
    """Direct unit test of the fail-fast guard: a declared base_url that disagrees with the
    live transport's base_url must raise a clear error, never be sent as a request."""
    agent = MagicMock()
    agent.api_mode = "chat_completions"
    agent.provider, agent.model = "zai", "glm-5.3-flash"
    agent.base_url = _GOOGLE_URL  # declared identity says Google...
    agent._client_kwargs = {"base_url": _ZAI_URL}  # ...but the live transport still dials zai

    with pytest.raises(CrossVendorRouteMismatchError, match="cross-vendor retry mismatch"):
        assert_route_identity_consistent(agent)


def test_assert_route_identity_consistent_is_a_noop_when_aligned():
    agent = MagicMock()
    agent.api_mode = "chat_completions"
    agent.provider, agent.model = "zai", "glm-5.3-flash"
    agent.base_url = _ZAI_URL
    agent._client_kwargs = {"base_url": _ZAI_URL}

    assert_route_identity_consistent(agent)  # must not raise
