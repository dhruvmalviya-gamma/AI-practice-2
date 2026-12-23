
import os
import tiktoken
from dotenv import load_dotenv

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
)

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0
)


encoding = tiktoken.get_encoding("cl100k_base")

def count_tokens(messages):
    text = "\n".join(m.content for m in messages)
    return len(encoding.encode(text))



class AgentState(TypedDict):
    messages: list
    step: int
    compacted: bool




def work(state: AgentState):

    step = state["step"] + 1

    response = llm.invoke([
        SystemMessage(content="You are a helpful research agent. Keep answers concise."),
        *state["messages"],
        HumanMessage(
            content=f"Perform research step {step}. "
                    "Give one useful finding about production AI agents."
        )
    ])

    return {
        "messages": [
            *state["messages"],
            HumanMessage(content=f"Step {step}"),
            response
        ],
        "step": step
    }




def compact(state: AgentState):

    messages = state["messages"]

   
    old_messages = messages[:-2]
    recent_messages = messages[-2:]

    summary = llm.invoke([
        SystemMessage(
            content=(
                "Summarize the conversation history. "
                "Preserve important facts, decisions and findings. "
                "Be concise."
            )
        ),
        HumanMessage(
            content="\n".join(m.content for m in old_messages)
        )
    ])

    compacted_messages = [
        SystemMessage(
            content="Summary of earlier conversation: " + summary.content
        ),
        *recent_messages
    ]

    print("\n--- COMPACTION EXECUTED ---")
    print("Before:", count_tokens(messages), "tokens")
    print("After:", count_tokens(compacted_messages), "tokens")

    return {
        "messages": compacted_messages,
        "compacted": True
    }



def route(state: AgentState):

    if state["step"] >= 10:
        return "end"

    if state["step"] == 5 and not state["compacted"]:
        return "compact"

    return "work"



builder = StateGraph(AgentState)

builder.add_node("work", work)
builder.add_node("compact", compact)

builder.add_edge(START, "work")

builder.add_conditional_edges(
    "work",
    route,
    {
        "work": "work",
        "compact": "compact",
        "end": END
    }
)

builder.add_edge("compact", "work")

graph = builder.compile()



initial_state = {
    "messages": [],
    "step": 0,
    "compacted": False
}

result = graph.invoke(initial_state)

print("\nFINAL STEP:", result["step"])
print("FINAL MESSAGE COUNT:", len(result["messages"]))
print("FINAL HISTORY TOKENS:", count_tokens(result["messages"]))
print("COMPACTION:", result["compacted"])
