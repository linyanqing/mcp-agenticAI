# tools.py
import json, boto3, datetime
from langchain.tools import tool

s3 = boto3.client("s3")
TOOLS_BUCKET = "mcp-langchain-bucket-yan"           # reuse same bucket
TOOLS_PREFIX = "logs/case-notes/"                   # side-effect path

@tool("create_case_note", return_direct=False)
def create_case_note(case_id: str, note: str) -> str:
    """Append a note line to s3://<bucket>/logs/case-notes/<case_id>.jsonl (SIDE EFFECT)."""
    key = f"{TOOLS_PREFIX}{case_id}.jsonl"
    line = json.dumps({"ts": datetime.datetime.utcnow().isoformat(), "note": note})
    # simple "append" by overwriting with new content appended (atomicity best-effort)
    try:
        # read existing
        prev = s3.get_object(Bucket=TOOLS_BUCKET, Key=key)["Body"].read()
    except s3.exceptions.NoSuchKey:
        prev = b""
    new_body = prev + (line + "\n").encode("utf-8")
    s3.put_object(Bucket=TOOLS_BUCKET, Key=key, Body=new_body)
    return f"Note stored at s3://{TOOLS_BUCKET}/{key}"

@tool("calc_sum")
def calc_sum(a: float, b: float) -> str:
    """Compute a + b (no external side effect)."""
    return json.dumps({"sum": a + b})

TOOLS = [create_case_note, calc_sum]

