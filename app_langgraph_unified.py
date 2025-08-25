# app_langgraph_unified.py
from typing import TypedDict, List, Dict, Any
import re

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent

from bedrock_setup import llm
from resources import build_retriever
from prompts import QA_PROMPT
from tools import TOOLS  # includes create_case_note(case_id, note) and calc_sum(a, b)

# ---------- State ----------
class State(TypedDict):
    messages: List[Any]        # chat history, e.g., [("human","..."), ("ai","...")]
    answer: str                # final answer text (RAG path)
    tool_result: Dict[str,Any] # result when tools were used (Agent path)

# ---------- Build components ----------
retriever = build_retriever()

# Prebuilt ReAct agent that can call your tools (multi-arg supported)
agent = create_react_agent(
    model=llm,
    tools=TOOLS
)

# ---------- Helper: classify to Agent vs RAG ----------
TOOL_PATTERNS = [
    re.compile(r"\bcase[_\s-]?id\s*=", re.I),   # likely create_case_note
    re.compile(r"\d+(?:\.\d+)?\s*\+\s*\d+(?:\.\d+)?"),  # a + b calc
]

def needs_tools(user_text: str) -> bool:
    return any(p.search(user_text) for p in TOOL_PATTERNS)

# ---------- Nodes ----------
def router(state: State) -> str:
    """Route to 'agent_node' if it looks like a tool call, else 'rag_node'."""
    # last human message
    last_h = ""
    for m in reversed(state["messages"]):
        if isinstance(m, tuple) and m[0] == "human":
            last_h = m[1]
            break
        if isinstance(m, dict) and m.get("role") == "human":
            last_h = m.get("content", "")
            break
    return "agent_node" if needs_tools(last_h) else "rag_node"

def rag_node(state: State) -> State:
    """Grounded QA using read-only resources + prompt with citations."""
    # find latest human message
    q = ""
    for m in reversed(state["messages"]):
        if isinstance(m, tuple) and m[0] == "human":
            q = m[1]; break
        if isinstance(m, dict) and m.get("role") == "human":
            q = m.get("content",""); break

    # New LC API prefers invoke() on retrievers
    docs = retriever.invoke(q)
    context = "\n\n".join(f"[{d.metadata['uri']}] {d.page_content}" for d in docs)

    msg = (QA_PROMPT | llm).invoke({"question": q, "context": context})
    state["answer"] = msg.content
    # also append assistant message to chat
    state["messages"] = state["messages"] + [("ai", msg.content)]
    return state

def agent_node(state: State) -> State:
    """Let the ReAct agent decide which tool(s) to call and return messages."""
    result = agent.invoke({"messages": state["messages"]})
    # result is a dict like {'messages': [...]} — keep it in state
    state["tool_result"] = result
    # also append assistant’s output (if any) to chat
    msgs = result.get("messages", [])
    # find last assistant message to surface
    last_ai = ""
    for m in reversed(msgs):
        role = m[0] if isinstance(m, tuple) else m.get("role")
        content = m[1] if isinstance(m, tuple) else m.get("content", "")
        if role in ("assistant","ai"):
            last_ai = content; break
    if last_ai:
        state["messages"] = state["messages"] + [("ai", last_ai)]
    return state

# ---------- Graph ----------
g = StateGraph(State)
g.add_node("rag_node", rag_node)
g.add_node("agent_node", agent_node)
g.set_entry_point("router")  # virtual entry, we’ll add conditional edges from it

# Use a small trick: add a lambda entry that just returns the state, then jump
def _entry(state: State) -> State:
    return state
g.add_node("router", _entry)

g.add_conditional_edges(
    "router",
    router,
    {
        "rag_node": "rag_node",
        "agent_node": "agent_node",
    }
)
g.add_edge("rag_node", END)
g.add_edge("agent_node", END)

app = g.compile()

if __name__ == "__main__":
    # 1) Pure RAG path
    s1 = {"messages": [("human", "What is the refund window and baggage allowance?")],
          "answer":"", "tool_result": {}}
    out1 = app.invoke(s1)
    print("\n--- RAG Answer ---\n", out1["answer"])

    # 2) Tool path (multi-arg tool)
    s2 = {"messages": [("human", "Create a note with case_id=SR-3001 and note='Passenger requested baggage refund'")],
          "answer":"", "tool_result": {}}
    out2 = app.invoke(s2)
    print("\n--- Agent/Tool Result ---\n", out2["tool_result"])

