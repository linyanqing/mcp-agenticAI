# prompts.py
from langchain_core.prompts import ChatPromptTemplate

SYSTEM = (
    "You are a precise assistant for Qantas-like airline policy. "
    "Use ONLY the provided context. Cite sources as their [URI]."
)

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Question: {question}\n\nContext:\n{context}\n\nAnswer with concise bullets and include [URI] citations.")
])

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Decide if the user request needs a TOOL (math/write) or just RAG. Reply ONLY 'tool' or 'rag'."),
    ("human", "User question: {question}")
])

