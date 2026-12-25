import sys
from contextlib import contextmanager
from types import ModuleType

import pytest

from nanobot.providers import langfuse as tracing
from nanobot.providers.base import ProviderCallContext
from nanobot.providers.openai_compat_provider import OpenAICompatProvider


@pytest.fixture
def fake_langfuse(monkeypatch: pytest.MonkeyPatch):
    calls: list[dict] = []

    @contextmanager
    def propagate_attributes(**kwargs):
        calls.append(kwargs)
        yield

    fake = ModuleType("langfuse")
    fake.propagate_attributes = propagate_attributes
    monkeypatch.setitem(sys.modules, "langfuse", fake)
    monkeypatch.setattr(tracing, "requested", lambda: True)
    return calls


async def test_langfuse_attribution_propagates_session_and_user(fake_langfuse):
    provider = object.__new__(OpenAICompatProvider)
    ctx = ProviderCallContext(session_id="sess-1", user_id="shane.tay@mercedes-benz.com")
    async with provider._langfuse_attribution(ctx):
        pass
    assert fake_langfuse == [
        {"session_id": "sess-1", "user_id": "shane.tay@mercedes-benz.com"}
    ]


async def test_langfuse_attribution_truncates_long_ids(fake_langfuse):
    provider = object.__new__(OpenAICompatProvider)
    ctx = ProviderCallContext(session_id="s" * 250, user_id="u" * 250)
    async with provider._langfuse_attribution(ctx):
        pass
    assert fake_langfuse[0]["session_id"] == "s" * 199
    assert fake_langfuse[0]["user_id"] == "u" * 199


async def test_langfuse_attribution_noop_when_tracing_disabled(monkeypatch: pytest.MonkeyPatch, fake_langfuse):
    monkeypatch.setattr(tracing, "requested", lambda: False)
    provider = object.__new__(OpenAICompatProvider)
    async with provider._langfuse_attribution(ProviderCallContext(session_id="s", user_id="u")):
        pass
    assert fake_langfuse == []


def test_provider_call_context_user_id_defaults_none():
    assert ProviderCallContext().user_id is None
