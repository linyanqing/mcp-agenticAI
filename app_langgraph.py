# app_langgraph.py
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from bedrock_setup import llm
from prompts import QA_PROMPT, ROUTER_PROMPT
from resources import build_retriever
from tools import calc_sum, create_case_note

retriever = build_retriever()

class State(TypedDict):
    question: str
    context: str
    messages: List[Dict[str, Any]]
    need_tool: bool

def retrieve_resource(state: State) -> State:
    docs = retriever.get_relevant_documents(state["question"])
    state["context"] = "\n\n".join(f"[{d.metadata['uri']}] {d.page_content}" for d in docs)
    return state

def router(state: State) -> State:
    decision = (ROUTER_PROMPT | llm).invoke({"question": state["question"]}).content.strip().lower()
    state["need_tool"] = (decision == "tool")
    return state

def call_tool(state: State) -> State:
    q = state["question"]
    out = None
    if "case_id=" in q.lower():
        # pattern: case_id=SR-1001: 'note text'
        import re
        m = re.search(r"case[_\s]?id\s*=\s*([A-Za-z0-9\-]+).*?:\s*['\"](.+?)['\"]", q, re.S)
        if m:
            out = create_case_note.invoke({"case_id": m.group(1), "note": m.group(2)})
        else:
            out = "Expected: case_id=SR-XXXX: 'note text'"
        state["messages"] = [{"role": "tool", "name": "create_case_note", "content": str(out)}]
    else:
        import re
        m = re.search(r"(\d+(?:\.\d+)?)\s*\+\s*(\d+(?:\.\d+)?)", q)
        if m:
            out = calc_sum.invoke({"a": float(m.group(1)), "b": float(m.group(2))})
        else:
            out = "No recognized tool intent"
        state["messages"] = [{"role": "tool", "name": "calc_sum", "content": str(out)}]
    return state

def answer_with_rag(state: State) -> State:
    msg = (QA_PROMPT | llm).invoke({"question": state["question"], "context": state["context"]})
    state["messages"] = [{"role": "ai", "content": msg.content}]
    return state

g = StateGraph(State)
g.add_node("retrieve_resource", retrieve_resource)
g.add_node("router", router)
g.add_node("call_tool", call_tool)
g.add_node("answer_with_rag", answer_with_rag)
g.set_entry_point("retrieve_resource")
g.add_edge("retrieve_resource", "router")
g.add_conditional_edges(
    "router",
    lambda s: "call_tool" if s["need_tool"] else "answer_with_rag",
    {"call_tool": "call_tool", "answer_with_rag": "answer_with_rag"}
)
g.add_edge("call_tool", END)
g.add_edge("answer_with_rag", END)

app = g.compile()

if __name__ == "__main__":
    print(app.invoke({"question": "Summarise the key topics in the python folder",
                      "context":"", "messages": [], "need_tool": False})["messages"])
    print(app.invoke({"question": "Create note: case_id=SR-1002: 'Confirmed refund eligibility'",
                      "context":"", "messages": [], "need_tool": False})["messages"])
    print(app.invoke({"question": "Quick calc 12 + 45",
                      "context":"", "messages": [], "need_tool": False})["messages"])

