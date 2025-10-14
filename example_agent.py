"""
Example LangGraph agent implementation.

This example demonstrates how to create a simple agent using the installed packages.
"""

import os
from typing import List, TypedDict
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# Load environment variables
load_dotenv()

class AgentState(TypedDict):
    """State of the agent."""
    messages: List[BaseMessage]

def create_simple_agent():
    """Create a simple LangGraph agent."""
    
    # Initialize the language model
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY")
    )
    
    def agent_node(state: AgentState) -> AgentState:
        """Agent node that processes messages."""
        messages = state["messages"]
        response = llm.invoke(messages)
        return {"messages": add_messages(messages, [response])}
    
    # Create the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("agent", agent_node)
    
    # Add edges
    workflow.add_edge(START, "agent")
    workflow.add_edge("agent", END)
    
    # Compile the graph
    return workflow.compile()

def main():
    """Main function to demonstrate the agent."""
    print("🤖 Creating LangGraph Agent...")
    
    try:
        # Create the agent
        agent = create_simple_agent()
        
        print("✅ Agent created successfully!")
        
        # Test the agent (uncomment if you have OPENAI_API_KEY set)
        # print("\n💬 Testing agent...")
        # initial_state = {"messages": [HumanMessage(content="Hello! What can you do?")]}
        # result = agent.invoke(initial_state)
        # print("Agent response:", result["messages"][-1].content)
        
        print("\n📝 To test the agent:")
        print("1. Set your OPENAI_API_KEY in the .env file")
        print("2. Uncomment the test code in example_agent.py")
        print("3. Run: poetry run python example_agent.py")
        
    except Exception as e:
        print(f"❌ Error creating agent: {e}")
        print("\nMake sure to:")
        print("1. Set your OPENAI_API_KEY in the .env file")
        print("2. Check your internet connection")

if __name__ == "__main__":
    main()