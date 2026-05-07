import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq

load_dotenv()


@tool
def search(query: str) -> str:
    """Tool that searches the internet for information.

    Args:
        query: The query to search for

    Returns:
        The search result
    """
    print(f"searching for {query}")
    return "weather in tokyo is sunny and 25 degrees"


llm = ChatGroq(model="qwen/qwen3-32b")
tools = [search]

agent = create_agent(
    model=llm,
    tools=tools,
)

result = agent.invoke(
    {"messages": [HumanMessage(content="what is the weather in tokyo")]},
    config={"recursion_limit": 5},
)

print(result["messages"][-1].content)
