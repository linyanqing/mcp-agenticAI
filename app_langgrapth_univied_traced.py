# app_langgraph_unified_traced.py
from typing import TypedDict, List, Dict, Any, Tuple
import re
from pprint import pformat

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent

from bedrock_setup import llm                    # Bedrock Chat model
from resources import build_retriever           # FAISS retriever over S3
from prompts import QA_PROMPT                   # Grounded QA with citations
from tools import TOOLS                         # create_case_note(case_id, note), calc_sum(a,b)

# ---------- State ----------
class State(TypedDict, total=False):
    messages: List[Any]         # chat history, e.g. [("human","..."), ("ai","...")]
    answer: str                 # final text answer from RAG path
    tool_result: Dict[str, Any] # full agent result (messages, tool calls, etc.)
    flow_log: List[str]         # TRACE: ordered human-readable steps

# ---------- Build components ----------
retriever = build_retriever()

# Prebuilt ReAct agent (LangGraph) — supports multi-argument tools
agent = create_react_agent(
    model=llm,      # NOTE: must be 'model', not 'llm'
    tools=TOOLS
)

# ---------- Mini router: if message looks like a tool request -> agent; else -> RAG ----------
TOOL_PATTERNS = [
    re.compile(r"\bcase[_\s-]?id\s*=", re.I),       # case_id=SR-123
    re.compile(r"\d+(?:\.\d+)?\s*\+\s*\d+(?:\.\d+)?")  # a + b
]

def needs_tools(user_text: str) -> bool:
    return any(p.search(user_text) for p in TOOL_PATTERNS)

# ---------- Utility: extract last human text ----------
def last_human_text(messages: List[Any]) -> str:
    for m in reversed(messages):
        # tuple style: ("human","text")
        if isinstance(m, tuple) and len(m) >= 2 and m[0] == "human":
            return m[1]
        # dict style: {"role":"human","content":"text"}
        if isinstance(m, dict) and m.get("role") == "human":
            return str(m.get("content", ""))
        # message objects (LC BaseMessage)
        role = getattr(m, "type", getattr(m, "role", None))
        if role in ("human", "user"):
            return getattr(m, "content", "")
    return ""

# ---------- Nodes with TRACE ----------
def router(state: State) -> str:
    user_q = last_human_text(state["messages"])
    decision = "agent_node" if needs_tools(user_q) else "rag_node"
    state.setdefault("flow_log", []).append(
        f"[router] user='{user_q[:120]}...' -> route='{decision}'"
    )
    return decision

def rag_node(state: State) -> State:
    q = last_human_text(state["messages"])
    state.setdefault("flow_log", []).append(f"[rag_node] query='{q}'")

    # New LC API prefers invoke() on retrievers
    docs = retriever.invoke(q)
    context = "\n\n".join(f"[{d.metadata['uri']}] {d.page_content}" for d in docs)
    state["flow_log"].append("[rag_node] retrieved_uris=" + str([d.metadata["uri"] for d in docs]))

    # Prompt -> LLM
    msg = (QA_PROMPT | llm).invoke({"question": q, "context": context})
    state["answer"] = msg.content
    state["messages"] = state["messages"] + [("ai", msg.content)]
    state["flow_log"].append("[rag_node] llm_answer_ready (len=" + str(len(msg.content)) + ")")
    return state

def _normalize_msg(m: Any) -> Tuple[str, str, Dict[str, Any]]:
    """Return (role, content, extra) for printing."""
    if isinstance(m, tuple) and len(m) >= 2:
        return m[0], m[1], {}
    if isinstance(m, dict):
        return m.get("role", ""), str(m.get("content", "")), {k:v for k,v in m.items() if k not in ("role","content")}
    role = getattr(m, "type", getattr(m, "role", ""))
    content = getattr(m, "content", "")
    extra = getattr(m, "additional_kwargs", {})
    return role, content, extra

def agent_node(state: State) -> State:
    # Let the agent plan & call tools
    result = agent.invoke({"messages": state["messages"]})
    state["tool_result"] = result

    # Trace: dump messages, especially tool calls
    trace_lines = ["[agent_node] agent.invoke() returned messages:"]
    for m in result.get("messages", []):
        role, content, extra = _normalize_msg(m)
        # Tool calls (OpenAI-style) often show under assistant.additional_kwargs["tool_calls"]
        tool_calls = []
        if isinstance(extra, dict) and "tool_calls" in extra:
            tool_calls = extra["tool_calls"]
        # Tool result messages have role "tool" and name in extra.get("name")
        tool_name = ""
        if isinstance(m, dict):
            tool_name = m.get("name", "")
        else:
            tool_name = getattr(m, "name", "") or (extra.get("name") if isinstance(extra, dict) else "")

        line = f"  - role={role!r} name={tool_name!r} content={content[:160]!r}"
        if tool_calls:
            line += " tool_calls=" + pformat(tool_calls, width=100)
        trace_lines.append(line)

    state.setdefault("flow_log", []).extend(trace_lines)

    # Surface last assistant text to chat (if present)
    last_ai_text = ""
    for m in reversed(result.get("messages", [])):
        role, content, extra = _normalize_msg(m)
        if role in ("assistant", "ai"):
            last_ai_text = content
            break
    if last_ai_text:
        state["messages"] = state["messages"] + [("ai", last_ai_text)]
        state["flow_log"].append("[agent_node] appended assistant text to chat")
    return state

# ---------- Graph wiring ----------
g = StateGraph(State)
g.add_node("rag_node", rag_node)
g.add_node("agent_node", agent_node)

# Entry 'router' node (no-op; we route via conditional edges)
def _entry(state: State) -> State: return state
g.add_node("router", _entry)
g.set_entry_point("router")

g.add_conditional_edges(
    "router",
    router,
    {"rag_node": "rag_node", "agent_node": "agent_node"}
)
g.add_edge("rag_node", END)
g.add_edge("agent_node", END)

app = g.compile()

# ---------- Demo runner with TRACE printing ----------
def run_and_trace(user_text: str):
    state: State = {"messages": [("human", user_text)], "flow_log": []}
    out = app.invoke(state)

    print("\n===== USER =====")
    print(user_text)

    print("\n===== FLOW TRACE =====")
    print("\n".join(out.get("flow_log", [])))

    if "answer" in out and out["answer"]:
        print("\n===== FINAL (RAG) ANSWER =====")
        print(out["answer"])

    if "tool_result" in out and out["tool_result"]:
        print("\n===== AGENT / TOOL RESULT (raw) =====")
        # This includes full message sequence, including tool call and tool output
        print(pformat(out["tool_result"], width=100))

if __name__ == "__main__":
    # 1) RAG path example
    run_and_trace("What is the refund window and baggage allowance?")

    # 2) Tool path example (multi-arg)
    run_and_trace("Create a note with case_id=SR-3001 and note='Passenger requested baggage refund'")

    # 3) Tool path example (calc)
    run_and_trace("What is 25 + 17?")

