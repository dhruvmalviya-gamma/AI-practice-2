
import os
from dotenv import load_dotenv

from tavily import TavilyClient
from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()

tavily = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)



@tool
def web_search(query: str) -> str:
    """Search the web for information."""

    results = tavily.search(
        query=query,
        max_results=3
    )

    return str(results["results"])



@tool
def add(a: int, b: int) -> int:
    """Add two numbers and return their sum."""

    return a + b



agent = create_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[web_search, add],
    system_prompt="""
    You are a helpful assistant.

    Use web_search to find external information.
    Use add when addition is required.

    You decide which tool to call and in what order.
    Use tool results to answer the user.
    """
)



question = """
Search for the population of Indore, India.
Then add 1000 to the population you find.
"""



for event in agent.stream(
    {"messages": [{"role": "user", "content": question}]},
    stream_mode="updates"
):

    for node, update in event.items():

        print("\n" + "=" * 50)
        print("NODE:", node)

        for message in update.get("messages", []):

            print("\nMESSAGE TYPE:", message.type)
            print("CONTENT:", message.content)

            if message.tool_calls:
                print("TOOL CALLS:", message.tool_calls)


print("\nAGENT FINISHED")
