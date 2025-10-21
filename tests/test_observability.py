import os

import pytest

from langgraph_agents.observability import enable_langsmith, flag_from_env, load_langsmith_config


def test_flag_from_env_variants():
    assert flag_from_env("TRUE") is True
    assert flag_from_env("false") is False
    assert flag_from_env(None, default=True) is True


def test_load_langsmith_config(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "1")
    monkeypatch.setenv("LANGSMITH_API_KEY", "dummy-key")
    monkeypatch.setenv("LANGSMITH_PROJECT", "demo-project")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://demo.endpoint")
    monkeypatch.setenv("LANGSMITH_RUN_NAME", "demo-run")

    config = load_langsmith_config()

    assert config.enabled is True
    assert config.api_key == "dummy-key"
    assert config.project == "demo-project"
    assert config.endpoint == "https://demo.endpoint"
    assert config.run_name == "demo-run"


def test_enable_langsmith_activates_tracing(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "dummy-key")
    monkeypatch.setenv("LANGSMITH_PROJECT", "demo-project")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://demo.endpoint")
    monkeypatch.setenv("LANGSMITH_RUN_NAME", "demo-run")

    for key in [
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_API_KEY",
        "LANGCHAIN_PROJECT",
        "LANGCHAIN_ENDPOINT",
        "LANGCHAIN_SESSION",
    ]:
        monkeypatch.delenv(key, raising=False)

    config = enable_langsmith()

    assert config.active is True
    assert os.getenv("LANGCHAIN_TRACING_V2") == "true"
    assert os.getenv("LANGCHAIN_API_KEY") == "dummy-key"
    assert os.getenv("LANGCHAIN_PROJECT") == "demo-project"
    assert os.getenv("LANGCHAIN_ENDPOINT") == "https://demo.endpoint"
    assert os.getenv("LANGCHAIN_SESSION") == "demo-run"


def test_enable_langsmith_without_api_key(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "1")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)

    for key in [
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_API_KEY",
        "LANGCHAIN_PROJECT",
        "LANGCHAIN_ENDPOINT",
        "LANGCHAIN_SESSION",
    ]:
        monkeypatch.delenv(key, raising=False)

    config = enable_langsmith()

    assert config.active is False
    assert os.getenv("LANGCHAIN_TRACING_V2") is None
    assert os.getenv("LANGCHAIN_API_KEY") is None