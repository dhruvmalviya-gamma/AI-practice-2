import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from tavily import TavilyClient

load_dotenv()

tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

# Enforce a maximum of ONE search.
search_count = 1

@tool
def web_search(query: str) -> str:
    """Search the web for information about a topic."""
    global search_count

    if search_count >= 1:
        return "Search budget exhausted. Do not search again."

    search_count += 1
    results = tavily.search(query=query, max_results=3)
    return str(results["results"])


# Gemini model
agent = create_agent(
    model="google_genai:gemini-3.5-flash",
    tools=[web_search],
    system_prompt="""
    You are a helpful research agent.
    If information is needed, call web_search exactly once.
    After receiving the search results, answer the user.
    Never search again.
    """
)


question = "What are the latest features of Python 3.14?"

messages = [
    {"role": "user", "content": question}
]

print("\nUSER QUESTION:", question)


for step in agent.stream(
    {"messages": messages},
    stream_mode="updates",
    config={"recursion_limit": 5}
):
    for node_name, update in step.items():

        print("\n" + "=" * 50)
        print("CURRENT NODE:", node_name)

        
        new_messages = update.get("messages", [])
        messages.extend(new_messages)

        print("\nMESSAGES LIST AFTER THIS STEP:")

        for msg in messages:
            if isinstance(msg, dict):
                print("\nRole:", msg.get("type") or msg.get("role"))
                print("Content:", msg.get("content"))

                if msg.get("tool_calls"):
                    print("Tool calls:", msg["tool_calls"])

            else:
                print("\nRole:", msg.type)
                print("Content:", msg.content)

                if getattr(msg, "tool_calls", None):
                    print("Tool calls:", msg.tool_calls)

print("\nAGENT STOPPED.")