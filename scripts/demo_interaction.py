from __future__ import annotations

import asyncio
import sys
import types


def _ensure_stub_gradio() -> None:
    if "gradio" in sys.modules:
        return

    class DummyChatInterface:
        def __init__(self, *_, **__):
            pass

        def launch(self, *_, **__):
            return None

    stub = types.SimpleNamespace(ChatInterface=DummyChatInterface)
    sys.modules["gradio"] = stub


_ensure_stub_gradio()

from langgraph_agents.app import PlaywrightWebAssistant


async def run_demo() -> None:
    assistant = PlaywrightWebAssistant()
    await assistant.ensure_ready()
    try:
        response = await assistant.ainvoke(
            "Describe the web browsing tools you have available and how you could use them to help me.",
        )
        print("Agent response:\n")
        print(response)
    finally:
        await assistant.aclose()


if __name__ == "__main__":
    asyncio.run(run_demo())
