"""Anthropic request/response JSON Schemas, derived from the official
Stainless-generated SDK types (anthropic==2.21.0, 2026-12-14), which are
generated from Anthropic's OpenAPI spec. Unknown keys are forbidden."""
import json, sys
from pydantic import TypeAdapter
import anthropic
from anthropic.types import message_create_params as mcp, message_count_tokens_params as mct
from anthropic.types import Message, RawMessageStreamEvent, MessageTokensCount

def strictify(node):
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node and "additionalProperties" not in node:
            node["additionalProperties"] = False
        for v in node.values():
            strictify(v)
    elif isinstance(node, list):
        for v in node:
            strictify(v)
    return node

def schema(tp, mode="validation", strict=True):
    s = TypeAdapter(tp).json_schema(mode=mode, ref_template="#/$defs/{model}")
    return strictify(s) if strict else s

def requests():
    return {
        "create": schema(mcp.MessageCreateParamsNonStreaming),
        "create_stream": schema(mcp.MessageCreateParamsStreaming),
        "count_tokens": schema(mct.MessageCountTokensParams),
    }

def responses():
    return {
        "message": schema(Message, "serialization", strict=False),
        "event": schema(RawMessageStreamEvent, "serialization", strict=False),
        "count": schema(MessageTokensCount, "serialization", strict=False),
    }

if __name__ == "__main__":
    print(anthropic.__version__)
    r = requests()
    json.dump(r, open(sys.argv[1], "w"), indent=1)
    json.dump(responses(), open(sys.argv[2], "w"), indent=1)
    d = r["create"]["$defs"]
    for k in sorted(d):
        if any(w in k for w in ("Thinking", "OutputConfig", "MessageParam", "System", "CacheControl", "ToolChoice", "ToolParam", "DocumentBlock", "ImageBlock", "ToolResult")):
            print(k, json.dumps(d[k])[:400])
