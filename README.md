# LangGraph Agents

A sophisticated AI agent framework built with LangGraph, featuring ReAct (Reasoning and Acting) patterns and function calling capabilities. This project demonstrates how to build intelligent, stateful agents that can reason, plan, and execute actions using LangChain and LangGraph.

## 🌟 Features

- **ReAct Pattern Implementation**: Agents that can reason about tasks and take appropriate actions
- **Function Calling**: Integration with tools and external APIs
- **State Management**: Graph-based state management for complex agent workflows
- **Multi-Agent Systems**: Build collaborative agent systems with LangGraph
- **OpenAI Integration**: Leverages GPT models for intelligent reasoning
- **Tavily Search**: Web search capabilities for real-time information retrieval

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher
- Poetry (Python dependency manager)
- OpenAI API key
- Tavily API key (optional, for search functionality)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/robin-ochieng/langgraph-agents.git
cd langgraph-agents
```

2. Install dependencies using Poetry:
```bash
poetry install
```

3. Set up environment variables:
```bash
cp .env.example .env
```

Edit the `.env` file and add your API keys:
```env
OPENAI_API_KEY=your_openai_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
LANGCHAIN_PROJECT=langgraph-agents
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```

## 📖 Usage

### Run the Main Application

```bash
poetry run python main.py
```

### Run ReAct Agent Example

```bash
poetry run python react.py
```

### Run Custom Agent Example

```bash
poetry run python example_agent.py
```

## 🏗️ Project Structure

```
langgraph-agents/
├── src/                    # Source code package
├── main.py                 # Main entry point
├── react.py               # ReAct pattern implementation
├── example_agent.py       # Example agent implementation
├── node.py                # Node definitions for graph
├── pyproject.toml         # Poetry dependencies
├── poetry.lock            # Locked dependencies
├── .env.example           # Environment variables template
└── README.md              # Project documentation
```

## 📦 Dependencies

### Core Libraries
- **langchain** (^0.3.20): Core LangChain library for building LLM applications
- **langchain-openai** (^0.2.0): OpenAI integration for LangChain
- **langchain-tavily** (^0.1.0): Tavily search integration for web searches
- **langgraph** (^0.2.0): Graph-based agent framework for stateful workflows
- **python-dotenv** (^1.0.0): Environment variable management

### Development Tools
- **black** (^23.0.0): Code formatting and style enforcement
- **isort** (^5.12.0): Import sorting and organization

## 🤖 What is LangGraph?

LangGraph is a library for building stateful, multi-actor applications with LLMs. It extends LangChain with the ability to coordinate multiple chains (or actors) across multiple steps of computation in a cyclic manner. Key features include:

- **Graph-based Architecture**: Define agent workflows as directed graphs
- **State Management**: Built-in state persistence and checkpointing
- **Cyclic Flows**: Support for feedback loops and iterative reasoning
- **Multi-Agent Coordination**: Orchestrate multiple agents working together

## 🧠 ReAct Pattern

This project implements the ReAct (Reasoning and Acting) pattern, which combines:
- **Reasoning**: The agent thinks about what to do
- **Acting**: The agent takes actions using tools
- **Observing**: The agent observes the results and continues reasoning

This creates a powerful loop that allows agents to solve complex tasks through iterative reasoning and action.

## 🔧 Development

### Code Formatting

Format code with Black:
```bash
poetry run black .
```

### Import Sorting

Sort imports with isort:
```bash
poetry run isort .
```

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

## 👤 Author

**Robin Ochieng**
- GitHub: [@robin-ochieng](https://github.com/robin-ochieng)

## 🙏 Acknowledgments

- LangChain team for the amazing framework
- OpenAI for GPT models
- Tavily for search capabilities

---

**Built with ❤️ using LangGraph and LangChain**