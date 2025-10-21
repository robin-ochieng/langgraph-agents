# LangGraph Agents

A Python library for building intelligent AI agents using the LangGraph framework. This project provides a robust foundation for creating multi-agent systems that can reason, plan, and execute complex tasks.

## Features

- 🤖 **Multi-Agent Architecture**: Build complex workflows with multiple specialized agents
- 🔧 **Extensible Tool System**: Create custom tools for your agents
- 📊 **State Management**: Robust state management with Pydantic models
- 🔄 **Graph-Based Orchestration**: Use LangGraph for sophisticated agent coordination
- ⚙️ **Configuration Management**: Flexible configuration with environment variables
- 📝 **Comprehensive Logging**: Built-in logging utilities for debugging and monitoring
- 🧪 **Testing Support**: Ready-to-use testing framework with pytest

## Installation

This project uses Poetry for dependency management. Make sure you have Poetry installed on your system.

### Prerequisites

- Python 3.9 or higher
- Poetry (for dependency management)
- OpenAI API key

### Setup

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd langgraph-agents
   ```

2. **Install dependencies**:
   ```bash
   poetry install
   ```

3. **Set up environment variables**:
   ```bash
   cp env.example .env
   # Edit .env and add your OpenAI API key
   ```

4. **Activate the virtual environment**:
   ```bash
   poetry shell
   ```

## Quick Start

### Basic Agent Example

```python
import asyncio
from langchain.schema import HumanMessage
from src.langgraph_agents.core.agent import Agent, AgentState
from src.langgraph_agents.utils.config import Config

class MyAgent(Agent):
    def __init__(self, **kwargs):
        super().__init__(
            name="MyAgent",
            description="A simple agent that answers questions",
            **kwargs
        )
    
    async def execute(self, state: AgentState) -> AgentState:
        # Your agent logic here
        return state
    
    def get_tools(self):
        return []

# Create and run the agent
async def main():
    config = Config.from_env()
    agent = MyAgent()
    
    initial_state = AgentState(
        messages=[HumanMessage(content="Hello, world!")]
    )
    
    result = await agent.execute(initial_state)
    print(result.messages[-1].content)

asyncio.run(main())
```

### Multi-Agent Graph Example

```python
from src.langgraph_agents.core.graph import AgentGraph

# Create a graph with multiple agents
graph = AgentGraph("MyWorkflow")

# Add agents
graph.add_agent(research_agent)
graph.add_agent(analysis_agent)
graph.add_agent(report_agent)

# Set up workflow
graph.set_entry_point("research_agent")
graph.add_edge("research_agent", "analysis_agent")
graph.add_edge("analysis_agent", "report_agent")
graph.set_finish_point("report_agent")

# Build and run
graph.build()
result = await graph.run(initial_state)
```

## Project Structure

```
langgraph-agents/
├── src/
│   └── langgraph_agents/
│       ├── core/           # Core agent and graph classes
│       ├── tools/          # Built-in tools
│       └── utils/          # Utility functions
├── examples/               # Example implementations
├── tests/                  # Test files
├── docs/                   # Documentation
├── pyproject.toml         # Poetry configuration
└── README.md              # This file
```

## Configuration

The project uses environment variables for configuration. Copy `env.example` to `.env` and customize:

```bash
# OpenAI Configuration
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4
OPENAI_TEMPERATURE=0.1

# LangGraph Configuration
LANGGRAPH_MAX_ITERATIONS=10
LANGGRAPH_DEBUG=false

# Logging
LANGGRAPH_LOG_LEVEL=INFO
```

## Available Tools

### Calculator Tool
Perform mathematical calculations safely:
```python
from src.langgraph_agents.tools.calculator import CalculatorTool

calculator = CalculatorTool()
result = await calculator.execute(expression="2 + 3 * 4")
```

### Web Search Tool
Search the web for information:
```python
from src.langgraph_agents.tools.web_search import WebSearchTool

search = WebSearchTool()
result = await search.execute(query="LangGraph tutorial", num_results=5)
```

## Development

### Running Tests

```bash
poetry run pytest
```

### Code Formatting

```bash
poetry run black src/ tests/ examples/
poetry run isort src/ tests/ examples/
```

### Type Checking

```bash
poetry run mypy src/
```

### Linting

```bash
poetry run flake8 src/ tests/ examples/
```

## Examples

Check the `examples/` directory for complete working examples:

- `basic_agent.py` - Simple single agent implementation
- `multi_agent_graph.py` - Multi-agent workflow example

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [LangGraph](https://github.com/langchain-ai/langgraph) - The foundation for agent orchestration
- [LangChain](https://github.com/langchain-ai/langchain) - The LLM framework
- [Poetry](https://python-poetry.org/) - Dependency management

## Support

If you encounter any issues or have questions, please:

1. Check the [examples](examples/) directory
2. Review the [documentation](docs/)
3. Open an issue on GitHub

---

**Happy coding with LangGraph Agents! 🚀**
