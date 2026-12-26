# Checks that mock mode never goes online, and that keys only go to their own service.
# All keys are made up and the online calls are replaced with recorders.

import pytest

import llm_engine
from graph import run_agent

QUESTION = "What is the penalty for bouncing an EMI payment?"
KEYS = {"GROQ_API_KEY": "gsk_server", "OPENAI_API_KEY": "sk-server", "GEMINI_API_KEY": "AIzaServer"}


@pytest.fixture
def online(monkeypatch):
    calls = []
    for name in ("groq", "openai", "gemini"):
        def record(prompt, system, key, name=name):
            calls.append((name, key))
            return "online answer"
        monkeypatch.setattr(llm_engine, f"call_{name}_api_sync", record)
    return calls


@pytest.mark.parametrize("provider", ["mock", "force_mock", "something-else"])
def test_mock_stays_offline_even_with_every_key(online, monkeypatch, provider):
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    reply = run_agent(QUESTION, session_id="offline", provider=provider, api_key="gsk_user")
    assert online == []
    assert reply["model_used"].startswith("MOCK_LLM")


@pytest.mark.parametrize("provider, key", [("groq", "gsk_server"), ("openai", "sk-server"), ("gemini", "AIzaServer")])
def test_each_service_gets_only_its_own_key(online, monkeypatch, provider, key):
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    run_agent(QUESTION, session_id="online", provider=provider)
    assert online == [(provider, key)]


def test_key_for_another_service_is_not_sent(online):
    run_agent(QUESTION, session_id="wrong_key", provider="openai", api_key="gsk_user")
    assert online == []


def test_users_own_key_is_used(online):
    run_agent(QUESTION, session_id="own_key", provider="groq", api_key="gsk_user")
    assert online == [("groq", "gsk_user")]


def test_auto_picks_a_service_that_has_a_key(online, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaServer")
    run_agent(QUESTION, session_id="auto", provider="auto")
    assert online == [("gemini", "AIzaServer")]
