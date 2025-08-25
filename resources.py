# resources.py
import boto3, gzip
from typing import List
from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from bedrock_setup import emb  # BedrockEmbeddings from earlier setup

BUCKET = "mcp-langchain-bucket-yan"
PREFIX = "python/"

s3 = boto3.client("s3")

TEXT_EXT = {".txt", ".md", ".json", ".csv", ".log", ".yaml", ".yml"}

def _is_text_key(key: str) -> bool:
    key_l = key.lower()
    return any(key_l.endswith(ext) for ext in TEXT_EXT) or key_l.endswith(".txt.gz")

def _read_obj(bucket: str, key: str) -> str:
    obj = s3.get_object(Bucket=bucket, Key=key)
    body = obj["Body"].read()
    if key.lower().endswith(".gz"):
        body = gzip.decompress(body)
    return body.decode("utf-8", errors="replace")

def _list_keys(bucket: str, prefix: str) -> List[str]:
    keys = []
    token = None
    while True:
        if token:
            resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, ContinuationToken=token)
        else:
            resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
        for it in resp.get("Contents", []):
            if _is_text_key(it["Key"]):
                keys.append(it["Key"])
        token = resp.get("NextContinuationToken")
        if not token:
            break
    return keys

def build_retriever():
    keys = _list_keys(BUCKET, PREFIX)
    docs = []
    for key in keys:
        try:
            text = _read_obj(BUCKET, key)
            uri = f"s3://{BUCKET}/{key}"
            docs.append(Document(page_content=text, metadata={"uri": uri, "bucket": BUCKET, "key": key}))
        except Exception as e:
            print(f"Skip {key}: {e}")
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    vs = FAISS.from_documents(chunks, emb)
    return vs.as_retriever(search_kwargs={"k": 3})

