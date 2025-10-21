"""Playwright-powered LangGraph assistant with Gradio UI."""

from __future__ import annotations

import asyncio
import logging
import os
import textwrap
from dataclasses import dataclass
from typing import Annotated, Dict, List, Optional

import gradio as gr
from dotenv import load_dotenv
from langchain.agents import Tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

from langchain_community.agent_toolkits import PlayWrightBrowserToolkit
from .observability import enable_langsmith

load_dotenv(override=True)

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
LANGSMITH_CONFIG = enable_langsmith(logger=LOGGER)


class ConversationState(TypedDict):
    """Graph state definition that stores conversation messages."""

    messages: Annotated[List, add_messages]


@dataclass
class PushMessageStore:
    """Helper class that captures messages passed through a tool."""

    last_message: Optional[str] = None

    def run(self, text: str) -> str:
        """Synchronously store a message and return it."""
        self.last_message = text
        LOGGER.info("Push tool message: %s", text)
        return text

    async def arun(self, text: str) -> str:
        """Asynchronously store a message and return it."""
        return self.run(text)


class PlaywrightWebAssistant:
    """Encapsulates the LangGraph + Playwright chatbot stack."""

    def __init__(
        self,
        *,
        headless: bool | None = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        default_thread_id: str = "playwright-thread",
    ) -> None:
        self.headless = headless if headless is not None else _env_flag("PLAYWRIGHT_HEADLESS", True)
        self.model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.temperature = temperature if temperature is not None else float(os.getenv("OPENAI_TEMPERATURE", "0.2"))
        self.default_thread_id = default_thread_id

        self._graph = None
        self._memory = None
        self._browser = None
        self._playwright = None
        self._toolkit = None
        self._tools: List[Tool] = []
        self._all_tools: List[Tool] = []
        self._tool_lookup: Dict[str, Tool] = {}
        self._push_store = PushMessageStore()
        self._setup_lock = asyncio.Lock()
        self.langsmith_config = LANGSMITH_CONFIG

    async def ensure_ready(self) -> None:
        """Initialise the Playwright toolkit and LangGraph graph exactly once."""
        if self._graph is not None:
            return

        async with self._setup_lock:
            if self._graph is not None:
                return

            LOGGER.info("Creating Playwright browser (headless=%s)...", self.headless)
            self._browser = await create_async_playwright_browser(headless=self.headless)
            self._playwright = getattr(self._browser, "_playwright_context", None)
            self._toolkit = PlayWrightBrowserToolkit.from_browser(async_browser=self._browser)
            self._tools = self._toolkit.get_tools()
            for tool in self._tools:
                LOGGER.info("Loaded Playwright tool: %s", tool.name)
                self._tool_lookup[tool.name] = tool

            push_tool = Tool(
                name="push_message",
                description="Send a message to the user interface for immediate display.",
                func=self._push_store.run,
                coroutine=self._push_store.arun,
            )
            self._all_tools = [*self._tools, push_tool]

            LOGGER.info("Initialising ChatOpenAI model '%s'", self.model_name)
            llm = ChatOpenAI(model=self.model_name, temperature=self.temperature)
            llm_with_tools = llm.bind_tools(self._all_tools)

            def chatbot(state: ConversationState) -> ConversationState:
                response = llm_with_tools.invoke(state["messages"])
                return {"messages": [response]}

            graph_builder = StateGraph(ConversationState)
            graph_builder.add_node("chatbot", chatbot)
            graph_builder.add_node("tools", ToolNode(tools=self._all_tools))
            graph_builder.add_conditional_edges("chatbot", tools_condition, "tools")
            graph_builder.add_edge("tools", "chatbot")
            graph_builder.add_edge(START, "chatbot")

            self._memory = MemorySaver()
            self._graph = graph_builder.compile(checkpointer=self._memory)
            LOGGER.info("LangGraph compiled successfully with %d tools", len(self._all_tools))

    async def preview_page_text(self, url: str) -> str:
        """Navigate to *url* and return wrapped page text for diagnostics."""
        await self.ensure_ready()

        navigate_tool = self._tool_lookup.get("navigate_browser")
        extract_tool = self._tool_lookup.get("extract_text")

        if navigate_tool is None or extract_tool is None:
            raise RuntimeError("Playwright toolkit is missing required tools.")

        LOGGER.info("Navigating to %s using Playwright toolkit", url)
        await navigate_tool.arun({"url": url})
        text = await extract_tool.arun({})
        return textwrap.fill(text or "", width=80)

    async def ainvoke(
        self,
        user_input: str,
        *,
        thread_id: Optional[str] = None,
        recursion_limit: Optional[int] = None,
    ) -> str:
        """Send *user_input* through the LangGraph pipeline and return the reply."""
        await self.ensure_ready()
        config = {"configurable": {"thread_id": thread_id or self.default_thread_id}}
        if recursion_limit is not None:
            config["recursion_limit"] = recursion_limit
        result = await self._graph.ainvoke({"messages": [{"role": "user", "content": user_input}]}, config=config)
        message = result["messages"][-1]
        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content", "")
        return content or ""

    async def aclose(self) -> None:
        """Close the underlying Playwright browser if it is running."""
        if self._browser is not None:
            try:
                await self._browser.close()
                LOGGER.info("Playwright browser closed.")
            finally:
                self._browser = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
                LOGGER.info("Playwright context stopped.")
            finally:
                self._playwright = None

    def launch(
        self,
        *,
        thread_id: Optional[str] = None,
        server_name: str = "127.0.0.1",
        server_port: int = 7860,
        share: bool = False,
        **launch_kwargs,
    ) -> None:
        """Launch a Gradio chat interface backed by the LangGraph assistant."""

        async def chat(user_input: str, history: List) -> str:
            return await self.ainvoke(user_input, thread_id=thread_id)

        interface = gr.ChatInterface(chat, type="messages", title="LangGraph Playwright Assistant")
        LOGGER.info("Starting Gradio interface on %s:%s", server_name, server_port)
        interface.launch(server_name=server_name, server_port=server_port, share=share, **launch_kwargs)


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def launch_app(**kwargs) -> None:
    """Convenience wrapper to launch the web assistant."""

    assistant_args = {
        key: kwargs[key]
        for key in ["headless", "model_name", "temperature", "default_thread_id"]
        if key in kwargs
    }

    launch_args = {
        key: kwargs[key]
        for key in ["thread_id", "server_name", "server_port", "share"]
        if key in kwargs
    }

    assistant = PlaywrightWebAssistant(**assistant_args)
    assistant.launch(**launch_args)


__all__ = ["PlaywrightWebAssistant", "launch_app", "ConversationState"]


async def create_async_playwright_browser(*, headless: bool = True, args: Optional[List[str]] = None):
    from playwright.async_api import async_playwright

    playwright = await async_playwright().start()
    browser = await playwright.chromium.launch(headless=headless, args=args)
    setattr(browser, "_playwright_context", playwright)
    return browser
