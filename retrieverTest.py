from resources import build_retriever
retriever = build_retriever()
docs = retriever.get_relevant_documents("refund policy")
for d in docs:
    print(d.metadata["uri"], d.page_content[:120])

