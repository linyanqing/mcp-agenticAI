# app_langgraph_agent.py
from bedrock_setup import llm
from tools import TOOLS
from langgraph.prebuilt import create_react_agent

# Build a LangGraph ReAct agent
agent = create_react_agent(
    llm=llm,
    tools=TOOLS
)

if __name__ == "__main__":
    # Ask agent to call the multi-argument tool
    resp1 = agent.invoke({"messages": [("human", "Please create a case note with case_id=SR-2001 and note='Passenger requested baggage refund'")]})
    print(resp1)

    # Ask agent to use calc_sum
    resp2 = agent.invoke({"messages": [("human", "What is 25 + 17?")]})
    print(resp2)

