# bedrock_setup.py
import boto3
from langchain_aws import BedrockEmbeddings, ChatBedrock

REGION = "ap-southeast-2"

# Choose an embed model you have access to (Titan is safe):
EMBED_MODEL = "amazon.titan-embed-text-v2:0"

# And a chat model (Claude, Llama, or Nova depending on what Qantas account gives you):
CHAT_MODEL = "amazon.nova-pro-v1:0"

bedrock_runtime = boto3.client("bedrock-runtime", region_name=REGION)

# Embedding client
emb = BedrockEmbeddings(
    client=bedrock_runtime,
    model_id=EMBED_MODEL
)

# Chat LLM (optional if you only need embeddings here)
llm = ChatBedrock(
    client=bedrock_runtime,
    model_id=CHAT_MODEL,
    model_kwargs={"temperature": 0}
)

