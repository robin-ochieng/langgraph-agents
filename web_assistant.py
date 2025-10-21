"""Entry point for launching the LangGraph Playwright assistant."""

from langgraph_agents import PlaywrightWebAssistant


def main() -> None:
    assistant = PlaywrightWebAssistant()
    assistant.launch()


if __name__ == "__main__":
    main()
