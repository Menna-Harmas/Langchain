from typing import List 
from pydantic import BaseModel, Field

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool 
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from langchain.agents.structured_output import ToolStrategy

load_dotenv()

class Source(BaseModel):
    """Schema for a source used by the agent """
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer: str = Field(description="the agent answer to the query")
    sources: List[Source] = Field(default_factory=list, description="list of sources used by the agent to answer the query")    

llm = ChatOllama(model="qwen2.5:3b", temperature=0)
tools = [TavilySearch()]
agent = create_agent(model= llm, tools= tools, response_format=ToolStrategy(AgentResponse))

def main():
    print("Hello from search-agent!")
    result = agent.invoke({
    "messages": [
        HumanMessage(
            content="search for 3 postings for an ai engineer using langchain in the Bay Area on linkedin and list their details"
        )
    ]
    })
    print(result)


if __name__ == "__main__":
    main()
