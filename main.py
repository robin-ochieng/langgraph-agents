import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT")
LANGCHAIN_ENDPOINT = os.getenv("LANGCHAIN_ENDPOINT")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")    

def verify_installation():
    """Verify that all required packages are installed."""
    print("🎉 LangGraph Environment Setup Complete!")
    print("\nInstalled packages:")
    
    try:
        import langchain
        print(f"✅ LangChain: {langchain.__version__}")
    except ImportError:
        print("❌ LangChain not installed")
    
    try:
        import langchain_openai
        print(f"✅ LangChain OpenAI: Available")
    except ImportError:
        print("❌ LangChain OpenAI not installed")
    
    try:
        import langchain_tavily
        print(f"✅ LangChain Tavily: Available")
    except ImportError:
        print("❌ LangChain Tavily not installed")
    
    try:
        import langgraph
        print(f"✅ LangGraph: Available")
    except ImportError:
        print("❌ LangGraph not installed")
    
    try:
        import dotenv
        print(f"✅ Python-dotenv: Available")
    except ImportError:
        print("❌ Python-dotenv not installed")
        
    print("\nDevelopment tools:")
    
    try:
        import black
        print(f"✅ Black: {black.__version__}")
    except ImportError:
        print("❌ Black not installed")
    
    try:
        import isort
        print(f"✅ isort: {isort.__version__}")
    except ImportError:
        print("❌ isort not installed")

if __name__ == "__main__":
    print("Hello ReAct LangGraph with Function Calling")
    verify_installation()
    print("\n🚀 Your LangGraph environment is ready!")  