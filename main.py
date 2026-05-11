import os
os.environ["LANGSMITH_TRACING"] = "true"
from dotenv import load_dotenv
from typing import List
from pydantic import BaseModel , Field
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage , SystemMessage
from langchain_core.tools import tool

load_dotenv()

class Repo(BaseModel):
    name: str = Field(description="Repository name")
    stars: int = Field(description="Number of stars")
    link: str = Field(description="GitHub URL")
    language: str = Field(description="Programming language")



class AgentResponse(BaseModel):
    answer: str = Field(description="Final answer from the agent")
    repos: List[Repo] = Field(
        default_factory=list,
        description="List of GitHub repositories"
    )


llm = ChatGroq(model="llama-3.3-70b-versatile")
tools = [TavilySearch()]
agent = create_agent(
    model=llm ,
    tools=tools ,
    response_format=AgentResponse
)

prompt = """
You are a senior AI engineer and technical curator.

Find 3–5 high-quality GitHub repositories for learning AI / LangChain.

Rules:
- Only real GitHub repositories
- Avoid outdated or low-quality projects
- Prefer active and well-documented repos
- Focus on practical learning value

Return ONLY the following structured format:

Each repository must include:
- name
- stars
- link
- language

Do NOT include any other fields.
Return clean structured output only.
"""

result = agent.invoke(
    {"messages": [HumanMessage(content=prompt)]},
    config={"recursion_limit": 6}
)
print(result)




def main():
    print("Hello from github-repo-finder!")


if __name__ == "__main__":
    main()
