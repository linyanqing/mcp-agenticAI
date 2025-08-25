# app_langchain.py
from bedrock_setup import llm
from resources import build_retriever
from prompts import QA_PROMPT
from langchain_core.output_parsers import StrOutputParser
from langchain.agents import initialize_agent, AgentType
from tools import TOOLS

retriever = build_retriever()

def fetch_context(q: str) -> str:
    docs = retriever.get_relevant_documents(q)
    return "\n\n".join(f"[{d.metadata['uri']}] {d.page_content}" for d in docs)

def answer_with_resources(question: str) -> str:
    ctx = fetch_context(question)
    chain = QA_PROMPT | llm | StrOutputParser()
    return chain.invoke({"question": question, "context": ctx})

agent = initialize_agent(
    tools=TOOLS,
    llm=llm,
    agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
    verbose=False
)

if __name__ == "__main__":
    print(answer_with_resources("What policies are relevant in the python folder?"))
    print(agent.run("Create a case note for case_id=SR-1001: 'Asked about baggage fees'"))
    print(agent.run("Compute 17 + 29 with calc_sum"))

