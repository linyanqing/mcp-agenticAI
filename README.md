1. need to uplad two files (policy.txt and faq.md) into your s3 bucket and change the code to your S3 URI
3. need to sso into your aws account
4. run the command below
     python agentic_app.py "Create a note with case_id=SR-4001 and note='Passenger requested baggage refund'"      



Below is the the sample output:

=== TRACE ===

[entry]

[guard] need_human=False reasons=[]

[hitl] auto-approved or not required.

[plan] plan=rag

[retrieve] uris=['s3://mcp-langchain-bucket-yan/python/policy.txt', 's3://mcp-langchain-bucket-yan/python/faq.md', 's3://mcp-langchain-bucket-yan/python/faq.md']

[rag] draft ready

[reflect] final answer produced

[memory] wrote to s3://mcp-langchain-bucket-yan/logs/memory/20250824.jsonl



=== FINAL ANSWER ===

Case ID: SR-4001

Note: Passenger requested baggage refund.



For baggage refund inquiries, please refer to the airline's baggage policy [s3://mcp-langchain-bucket-yan/python/policy.txt] and FAQ section on how to apply for a refund [s3://mcp-langchain-bucket-yan/python/faq.md].


