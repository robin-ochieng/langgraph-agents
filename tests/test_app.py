import sys
import types
from typing import List

import pytest

def _inject_dummy_gradio(monkeypatch):
    class DummyChatInterface:
        def __init__(self, fn, **kwargs):
            self.fn = fn

        def launch(self, **kwargs):
            return None

    dummy_gradio = types.SimpleNamespace(ChatInterface=DummyChatInterface)
    monkeypatch.setitem(sys.modules, "gradio", dummy_gradio)


@pytest.mark.asyncio
async def test_assistant_initialisation(monkeypatch):
    _inject_dummy_gradio(monkeypatch)
    monkeypatch.setenv("LANGSMITH_TRACING", "0")
    from langgraph_agents.app import PlaywrightWebAssistant

    async def fake_browser(headless: bool = True):  # pragma: no cover - trivial
        return object()

    monkeypatch.setattr(
        "langgraph_agents.app.create_async_playwright_browser",
        fake_browser,
    )

    navigate_calls: List[dict] = []

    class DummyNavigateTool:
        name = "navigate_browser"
        description = "Navigate to a URL using Playwright"

        async def arun(self, params: dict) -> None:  # pragma: no cover - trivial
            navigate_calls.append(params)

        def run(self, params: dict) -> None:  # pragma: no cover - trivial
            navigate_calls.append(params)

    class DummyExtractTool:
        name = "extract_text"
        description = "Extract text from the current page"

        async def arun(self, params: dict) -> str:  # pragma: no cover - trivial
            return "Sample text extracted from web page"

        def run(self, params: dict) -> str:  # pragma: no cover - trivial
            return "Sample text extracted from web page"

    tools = [DummyNavigateTool(), DummyExtractTool()]

    class DummyToolkit:
        def __init__(self, tool_list):
            self._tools = tool_list

        def get_tools(self):
            return self._tools

    monkeypatch.setattr(
        "langgraph_agents.app.PlayWrightBrowserToolkit.from_browser",
        classmethod(lambda cls, async_browser: DummyToolkit(tools)),
    )

    class DummyMessage:
        content = "Graph response"

    class DummyLLM:
        def __init__(self, *args, **kwargs):
            pass

        def bind_tools(self, bound_tools):
            self.bound_tools = bound_tools
            return self

        def invoke(self, messages):
            return DummyMessage()

    monkeypatch.setattr("langgraph_agents.app.ChatOpenAI", DummyLLM)

    class DummyGraph:
        async def ainvoke(self, state, config):
            return {"messages": [{"content": "Graph response"}]}

    class DummyStateGraph:
        def __init__(self, state_cls):  # pragma: no cover - trivial
            self.state_cls = state_cls

        def add_node(self, name, action):  # pragma: no cover - trivial
            pass

        def add_conditional_edges(self, *args, **kwargs):  # pragma: no cover - trivial
            pass

        def add_edge(self, *args, **kwargs):  # pragma: no cover - trivial
            pass

        def compile(self, checkpointer):  # pragma: no cover - trivial
            return DummyGraph()

    monkeypatch.setattr("langgraph_agents.app.StateGraph", DummyStateGraph)
    monkeypatch.setattr("langgraph_agents.app.ToolNode", lambda tools: lambda state: state)

    assistant = PlaywrightWebAssistant(headless=True, model_name="test-model")

    await assistant.ensure_ready()

    response = await assistant.ainvoke("Hello world")
    assert response == "Graph response"

    preview = await assistant.preview_page_text("https://example.com")
    assert "Sample text" in preview
    assert navigate_calls[0]["url"] == "https://example.com"


@pytest.mark.asyncio
async def test_launch_app_helper(monkeypatch):
    _inject_dummy_gradio(monkeypatch)
    monkeypatch.setenv("LANGSMITH_TRACING", "0")
    from langgraph_agents import launch_app

    launched = {}

    class DummyAssistant:
        def __init__(self, **kwargs):
            launched["init"] = kwargs

        def launch(self, **kwargs):
            launched["launch"] = kwargs

    monkeypatch.setattr("langgraph_agents.app.PlaywrightWebAssistant", DummyAssistant)

    launch_app(headless=False, server_port=9999, share=True)

    assert launched["init"]["headless"] is False
    assert launched["launch"]["server_port"] == 9999
    assert launched["launch"]["share"] is True
