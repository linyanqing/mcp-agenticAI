# agentic_app.py
# LangGraph agentic framework (Planner/Router + Guard + RAG + Tools + Reflection + Memory)
# Requires: bedrock_setup.py (llm, emb), resources.py (build_retriever), prompts.py (SYSTEM, QA_PROMPT, ROUTER_PROMPT), tools.py (TOOLS)
from __future__ import annotations

import os
import re
import json
import datetime
from typing import Any, Dict, List, Literal, TypedDict

import boto3
from botocore.exceptions import ClientError

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate

from bedrock_setup import llm
from resources import build_retriever
from prompts import QA_PROMPT, SYSTEM, ROUTER_PROMPT
from tools import TOOLS  # includes: create_case_note(case_id, note), calc_sum(a, b)

# ----------------------------
# Config
# ----------------------------
AWS_REGION = os.getenv("AWS_REGION", "ap-southeast-2")
MEMORY_BUCKET = os.getenv("AGENT_MEMORY_BUCKET", "mcp-langchain-bucket-yan")
MEMORY_PREFIX = os.getenv("AGENT_MEMORY_PREFIX", "logs/memory/")  # s3://bucket/logs/memory/*.jsonl
AUTO_APPROVE = os.getenv("HITL_AUTO_APPROVE", "true").lower() == "true"

# ----------------------------
# State
# ----------------------------
class AgentState(TypedDict, total=False):
    messages: List[Any]           # chat history [("human","..."), ("ai","...")] or LC BaseMessages
    plan: Literal["rag", "tool"]
    need_human: bool
    guard_reasons: List[str]
    context: str
    context_uris: List[str]
    tool_result: Dict[str, Any]
    answer_draft: str
    answer_final: str
    trace: List[str]

# ----------------------------
# Build components
# ----------------------------
retriever = build_retriever()

# Read-only resource as a tool (OPTIONAL): lets the agent fetch context itself if needed
from langchain.tools import tool
@tool("fetch_context")
def fetch_context(query: str) -> str:
    """Read-only: fetch relevant context snippets for the query."""
    docs = retriever.invoke(query)
    snippets = []
    for d in docs:
        snippets.append(f"[{d.metadata.get('uri')}] {d.page_content}")
    return "\n\n".join(snippets) if snippets else "(no context)"

AGENT = create_react_agent(
    model=llm,             # NOTE: param name is 'model'
    tools=TOOLS + [fetch_context]   # your side-effect tools + read-only resource tool
)

# ----------------------------
# Prompts (Planner + Reflection)
# ----------------------------
# Using prompts from prompts.py
# ROUTER_PROMPT returns 'tool' or 'rag' for simplified routing
PLANNER_PROMPT = ROUTER_PROMPT

REFLECTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM + "\n\nYou are a critical reviewer. Improve the draft answer.\n"
     "Ensure it is concise, accurate, and references URIs with [URI] when used.\n"
     "If no draft is provided, respond with an empty string."),
    ("human",
     "User question:\n{question}\n\n"
     "Context (optional):\n{context}\n\n"
     "Draft answer:\n{draft}\n\n"
     "Return the refined final answer:")
])

# ----------------------------
# Helpers
# ----------------------------
def _ensure_list(x) -> List[str]:
    return x if isinstance(x, list) else ([x] if x else [])

def last_human_text(messages: List[Any]) -> str:
    for m in reversed(messages):
        if isinstance(m, tuple) and len(m) >= 2 and m[0] == "human":
            return m[1]
        if isinstance(m, dict) and m.get("role") == "human":
            return str(m.get("content", ""))
        role = getattr(m, "type", getattr(m, "role", None))
        if role in ("human", "user"):
            return getattr(m, "content", "")
    return ""

def append_trace(state: AgentState, line: str):
    state.setdefault("trace", []).append(line)

def append_trace_with_input(state: AgentState, line: str, user_input: str = None):
    """Add trace with optional user input context"""
    if user_input:
        line = f"{line} | User: '{user_input[:100]}{'...' if len(user_input) > 100 else ''}'"
    state.setdefault("trace", []).append(line)

# Simple PII/policy check demo (expand as needed)
PII_PATTERNS = [
    re.compile(r"\b\d{6,16}\b"),              # generic long numbers (could be CC partials)
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
]
DANGEROUS_VERBS = [r"\bdelete\b", r"\bdrop\b", r"\berase\b"]

def guard_check_text(text: str) -> List[str]:
    reasons = []
    for pat in PII_PATTERNS:
        if pat.search(text):
            reasons.append("PII-like pattern detected")
            break
    for pat in DANGEROUS_VERBS:
        if re.search(pat, text, re.I):
            reasons.append("Destructive verb detected")
            break
    return reasons

def write_memory_to_s3(question: str, final_answer: str, uris: List[str]) -> str:
    s3 = boto3.client("s3", region_name=AWS_REGION)
    key = f"{MEMORY_PREFIX}{datetime.datetime.utcnow().strftime('%Y%m%d')}.jsonl"
    entry = {
        "ts": datetime.datetime.utcnow().isoformat(),
        "q": question,
        "answer": final_answer,
        "uris": uris,
    }
    try:
        try:
            prev = s3.get_object(Bucket=MEMORY_BUCKET, Key=key)["Body"].read()
        except s3.exceptions.NoSuchKey:
            prev = b""
        new_body = prev + (json.dumps(entry) + "\n").encode("utf-8")
        s3.put_object(Bucket=MEMORY_BUCKET, Key=key, Body=new_body)
        return f"s3://{MEMORY_BUCKET}/{key}"
    except ClientError as e:
        return f"(memory write skipped: {e.response.get('Error', {}).get('Message', str(e))})"

# ----------------------------
# Nodes
# ----------------------------
def node_guard(state: AgentState) -> AgentState:
    q = last_human_text(state["messages"])
    reasons = guard_check_text(q)
    state["need_human"] = bool(reasons)
    state["guard_reasons"] = reasons
    append_trace_with_input(state, f"[guard] Security check: need_human={state['need_human']}, reasons={reasons}", q)
    return state

def node_hitl(state: AgentState) -> AgentState:
    user_query = last_human_text(state["messages"])
    if state.get("need_human") and not AUTO_APPROVE:
        append_trace_with_input(state, "[hitl] ⚠️ Human approval required - set HITL_AUTO_APPROVE=true to auto-approve", user_query)
        # In a real app, you'd pause and wait for approval here.
        return state
    append_trace_with_input(state, "[hitl] ✅ Auto-approved or no approval needed", user_query)
    state["need_human"] = False
    return state

def node_plan(state: AgentState) -> AgentState:
    q = last_human_text(state["messages"])
    decision = (PLANNER_PROMPT | llm).invoke({"question": q}).content.strip().lower()
    if decision not in {"rag", "tool"}:
        decision = "rag"
    state["plan"] = decision
    append_trace_with_input(state, f"[plan] 🧠 Routing decision: {decision.upper()}", q)
    return state

def node_retrieve(state: AgentState) -> AgentState:
    q = last_human_text(state["messages"])
    docs = retriever.invoke(q)
    context = "\n\n".join(f"[{d.metadata.get('uri')}] {d.page_content}" for d in docs)
    state["context"] = context
    state["context_uris"] = [d.metadata.get("uri") for d in docs]
    append_trace_with_input(state, f"[retrieve] 📚 Retrieved {len(docs)} documents from URIs: {state['context_uris']}", q)
    return state

def node_answer_rag(state: AgentState) -> AgentState:
    q = last_human_text(state["messages"])
    ctx = state.get("context", "")
    msg = (QA_PROMPT | llm).invoke({"question": q, "context": ctx})
    state["answer_draft"] = msg.content
    append_trace_with_input(state, f"[rag] ✍️ Generated draft answer ({len(msg.content)} chars)", q)
    return state

def node_agent_act(state: AgentState) -> AgentState:
    q = last_human_text(state["messages"])
    result = AGENT.invoke({"messages": state["messages"]})
    state["tool_result"] = result
    append_trace_with_input(state, f"[agent] 🛠️ Tool execution completed", q)
    
    # Extract the final answer from the agent result
    # The result structure depends on the agent type, so let's handle it safely
    if hasattr(result, 'messages') and result.messages:
        # Look for the last assistant message
        for m in reversed(result.messages):
            if hasattr(m, 'content') and hasattr(m, 'type'):
                if m.type == 'ai':
                    state["answer_draft"] = str(m.content)
                    break
            elif hasattr(m, 'content') and hasattr(m, 'role'):
                if m.role == 'assistant':
                    state["answer_draft"] = str(m.content)
                    break
    
    # If no answer was extracted, provide a default
    if not state.get("answer_draft"):
        state["answer_draft"] = "Tool execution completed. Check the tool_result for details."
    
    return state

def node_reflect(state: AgentState) -> AgentState:
    q = last_human_text(state["messages"])
    draft = state.get("answer_draft", "")
    ctx = state.get("context", "")
    refined = (REFLECTION_PROMPT | llm).invoke({"question": q, "context": ctx, "draft": draft}).content
    state["answer_final"] = refined.strip() or draft
    append_trace_with_input(state, f"[reflect] 🔍 Refined answer ({len(state['answer_final'])} chars)", q)
    return state

def node_memory(state: AgentState) -> AgentState:
    q = last_human_text(state["messages"])
    uris = _ensure_list(state.get("context_uris"))
    loc = write_memory_to_s3(q, state.get("answer_final", "") or state.get("answer_draft", ""), uris)
    append_trace_with_input(state, f"[memory] 💾 Persisted to {loc}", q)
    return state

# ----------------------------
# Graph wiring
# ----------------------------
g = StateGraph(AgentState)

# Nodes
g.add_node("guard", node_guard)
g.add_node("hitl", node_hitl)
g.add_node("plan", node_plan)
g.add_node("retrieve", node_retrieve)
g.add_node("answer_rag", node_answer_rag)
g.add_node("agent_act", node_agent_act)
g.add_node("reflect", node_reflect)
g.add_node("memory", node_memory)

# Entry
def _entry(state: AgentState) -> AgentState:
    user_query = last_human_text(state["messages"])
    append_trace_with_input(state, "[entry] Starting agentic workflow", user_query)
    return state
g.add_node("entry", _entry)
g.set_entry_point("entry")

# Edges
g.add_edge("entry", "guard")
g.add_edge("guard", "hitl")

# After HITL, branch to plan if approved
def _hitl_router(state: AgentState) -> str:
    return "plan" if not state.get("need_human") else END
g.add_conditional_edges("hitl", _hitl_router, {"plan": "plan"})

# Plan routes
def _plan_router(state: AgentState) -> str:
    plan = state.get("plan", "rag")
    if plan == "rag": return "retrieve"
    if plan == "tool": return "agent_act"
    return "retrieve"
g.add_conditional_edges("plan", _plan_router, {
    "retrieve": "retrieve",
    "agent_act": "agent_act",
})

# RAG branch
g.add_edge("retrieve", "answer_rag")

# RAG always goes to reflect
g.add_edge("answer_rag", "reflect")

# Tool branch continues to reflect
g.add_edge("agent_act", "reflect")

# Finalization
g.add_edge("reflect", "memory")
g.add_edge("memory", END)

# Add completion trace
def node_completion(state: AgentState) -> AgentState:
    user_query = last_human_text(state["messages"])
    append_trace_with_input(state, "[completion] ✅ Workflow completed successfully", user_query)
    return state

g.add_node("completion", node_completion)
g.add_edge("memory", "completion")
g.add_edge("completion", END)

app = g.compile()

# ----------------------------
# Runner
# ----------------------------
def run_once(user_text: str) -> AgentState:
    import time
    start_time = time.time()
    init: AgentState = {"messages": [("human", user_text)]}
    out = app.invoke(init)
    out["execution_time"] = time.time() - start_time
    return out

def get_workflow_summary(result: AgentState) -> Dict[str, Any]:
    """Generate a summary of the workflow execution"""
    return {
        "total_steps": len(result.get("trace", [])),
        "plan_type": result.get("plan", "unknown"),
        "context_sources": len(result.get("context_uris", [])),
        "answer_length": len(result.get("answer_final", "") or result.get("answer_draft", "")),
        "needed_human": result.get("need_human", False),
        "guard_reasons": result.get("guard_reasons", []),
        "execution_path": [line.split("]")[0].replace("[", "") for line in result.get("trace", [])],
        "execution_time": result.get("execution_time", 0)
    }

if __name__ == "__main__":
    import sys
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What is the refund window and baggage allowance?"
    result = run_once(question)

    print("\n" + "="*80)
    print("🚀 AGENTIC WORKFLOW TRACE")
    print("="*80)
    print(f"📝 User Query: {question}")
    
    # Show workflow summary
    summary = get_workflow_summary(result)
    print(f"⏱️  Total Steps: {summary['total_steps']}")
    print(f"🧠 Plan Type: {summary['plan_type'].upper()}")
    print(f"📚 Context Sources: {summary['context_sources']}")
    print(f"✍️  Answer Length: {summary['answer_length']} chars")
    print(f"⏱️  Execution Time: {summary['execution_time']:.2f}s")
    if summary['needed_human']:
        print(f"⚠️  Human Approval: Required ({', '.join(summary['guard_reasons'])})")
    else:
        print(f"✅ Human Approval: Not required")
    print("-"*80)
    
    # Show execution path
    print("🛤️  Execution Path:")
    path_str = " → ".join(summary['execution_path'])
    print(f"   {path_str}")
    print("-"*80)
    
    print("📋 Detailed Trace:")
    for i, line in enumerate(result.get("trace", []), 1):
        print(f"{i:2d}. {line}")
    
    print("-"*80)
    print("🎯 FINAL ANSWER")
    print("-"*80)
    final_answer = result.get("answer_final") or result.get("answer_draft") or "(no answer)"
    print(final_answer)
    
    # Show context URIs if available
    if result.get("context_uris"):
        print(f"\n📚 Sources: {', '.join(result['context_uris'])}")
    
    # If you want to peek at tool calls/messages:
    if result.get("tool_result"):
        print("\n" + "="*80)
        print("🔧 TOOL EXECUTION DETAILS")
        print("="*80)
        print(json.dumps(result["tool_result"], indent=2, default=str))

