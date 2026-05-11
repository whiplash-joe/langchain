import os 
os.environ["LANGSMITH_TRACING"] = "true"
from typing import List
from pydantic import BaseModel , Field
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain_core.messages import HumanMessage , SystemMessage
from langchain_core.tools import tool 
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

class ROADMAP(BaseModel) :
    title : str =Field(description="The main goal or title of the roadmap")
    Required_Skills : list[str] =Field(description="List of skills needed to achieve the goal")
    Projects : list[str] =Field(description="some projects to apply what you have learned ")
    Estimated_Time : str =Field(description="estimated time to achieve your goal")
    Resources : list[str] =Field(description="List of URLs for learning resources")


class AgentResponse(BaseModel):
    answer: str = Field(description="The agent response to the query")

    title: str = Field(description="The main goal or title of the roadmap")

    required_skills: List[str] = Field(
        default_factory=list,
        description="List of skills needed to achieve the goal"
    )

    projects: List[str] = Field(
        default_factory=list,
        description="Projects to apply what you have learned"
    )

    estimated_time: str = Field(
        description="Estimated time to achieve the goal"
    )

    resources: List[str] = Field(
        default_factory=list,
        description="List of sources used to generate the answer"
    )


llm = ChatGroq(model="llama-3.3-70b-versatile")
tools = [TavilySearch()]

agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse
)

resualt = agent.invoke( 
    {"messages" : [HumanMessage(content="""
You are an expert AI mentor.

Create a detailed roadmap for becoming an AI Engineer.

Include:
- clear title
- required skills
- 3–5 practical projects
- estimated time
- learning resources (URLs if possible)

Make it structured and practical.
""")]},
config={"recursion_limit" : 5}
)

print(resualt)


    


 












def main():
    print("Hello from alrg!")


if __name__ == "__main__":
    main()
