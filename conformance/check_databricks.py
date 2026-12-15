"""Databricks Chat Completions (DatabricksChatAdapter) vs the Foundation
Model API reference (docs.databricks.com/aws/en/machine-learning/
foundation-model-apis/api-reference, read 2026-12-15). Databricks publishes
no machine-readable spec: the schema below is transcribed from its tables.

Run: sh run.sh check_databricks.py
"""

from __future__ import annotations

import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from jsonschema import Draft202012Validator

import stario_aiwire as ai
from stario_aiwire import ToolResult, user
from common import Table, build_chat, chat_variants, check, validate, verdict, weather

TEXT = {"type": "object", "properties": {"type": {"const": "text"}, "text": {"type": "string"},
        "citations": {}, "cache_control": {}}, "required": ["type", "text"], "additionalProperties": False}
IMAGE = {"type": "object", "properties": {"type": {"const": "image_url"}, "image_url": {"type": "object",
         "properties": {"url": {"type": "string"}, "detail": {}}, "required": ["url"], "additionalProperties": False}},
         "required": ["type", "image_url"], "additionalProperties": False}
FILE = {"type": "object", "properties": {"type": {"const": "file"}, "file": {"type": "object", "properties": {
        "filename": {"type": "string"}, "file_data": {"type": "string"}, "url": {"type": "string"}}, "additionalProperties": False}},
        "required": ["type", "file"], "additionalProperties": False}
REASONING = {"type": "object", "properties": {"type": {"const": "reasoning"}, "summary": {"type": "array"}, "cache_control": {}},
             "required": ["type"], "additionalProperties": False}
CONTENT = {"anyOf": [{"type": "string"}, {"type": "null"}, {"type": "array", "items": {"anyOf": [TEXT, IMAGE, FILE, REASONING,
           {"type": "object", "properties": {"type": {"const": "document"}}, "required": ["type"]}]}}]}
TOOL_CALL = {"type": "object", "properties": {"id": {"type": "string"}, "type": {"const": "function"},
             "function": {"type": "object", "properties": {"name": {"type": "string"}, "arguments": {"type": "string"}},
                          "required": ["name", "arguments"], "additionalProperties": False}},
             "required": ["id", "type", "function"], "additionalProperties": False}
MESSAGE = {"type": "object", "properties": {"role": {"enum": ["system", "user", "assistant", "tool"]}, "content": CONTENT,
           "tool_calls": {"type": "array", "items": TOOL_CALL}, "tool_call_id": {"type": "string"}},
           "required": ["role"], "additionalProperties": False}
TOOL = {"type": "object", "properties": {"type": {"const": "function"}, "function": {"type": "object", "properties": {
        "name": {"type": "string"}, "description": {"type": "string"}, "parameters": {"type": "object"}, "strict": {"type": "boolean"}},
        "required": ["name"], "additionalProperties": False}}, "required": ["type", "function"], "additionalProperties": False}
CHAT = {
    "type": "object",
    "properties": {
        "model": {"type": "string"},  # the endpoint name, as the OpenAI client sends it
        "messages": {"type": "array", "items": MESSAGE},
        "max_tokens": {"type": ["integer", "null"], "exclusiveMinimum": 0},
        "stream": {"type": "boolean"},
        "temperature": {"type": "number", "minimum": 0, "maximum": 2},
        "top_p": {"type": "number"}, "top_k": {"type": ["integer", "null"]},
        "stop": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
        "n": {"type": "integer"},
        "tools": {"type": "array", "items": TOOL, "maxItems": 32},
        "tool_choice": {"anyOf": [{"enum": ["auto", "required", "none"]}, {"type": "object", "properties": {
            "type": {"enum": ["function", "custom"]}, "function": {"type": "object", "properties": {"name": {"type": "string"}},
            "required": ["name"], "additionalProperties": False}, "name": {"type": "string"}}, "required": ["type"], "additionalProperties": False}]},
        "response_format": {"type": "object", "properties": {"type": {"enum": ["text", "json_object", "json_schema"]},
            "json_schema": {"type": "object", "properties": {"name": {"type": "string"}, "description": {"type": "string"},
            "schema": {"type": "object"}, "strict": {"type": "boolean"}}, "required": ["name", "schema"], "additionalProperties": False}},
            "required": ["type"], "additionalProperties": False},
        "logprobs": {"type": "boolean"}, "top_logprobs": {"type": "integer"},
        "reasoning_effort": {"enum": ["minimal", "low", "medium", "high", "xhigh", "max", "none"]},
        "service_tier": {"enum": ["priority", "default"]},
    },
    "required": ["messages"],
    "additionalProperties": False,
}
EMBED = {"type": "object", "properties": {"model": {"type": "string"}, "input": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
         "instruction": {"type": "string"}, "dimensions": {"type": "integer"}}, "required": ["input"], "additionalProperties": False}
V_CHAT = Draft202012Validator(CHAT)
V_EMBED = Draft202012Validator(EMBED)


def doc_rules(body) -> list[str]:
    """Rules the docs state in prose."""
    out = []
    msgs = body.get("messages") or []
    sys_idx = [i for i, m in enumerate(msgs) if m.get("role") == "system"]
    if sys_idx and (sys_idx != [0] or len(sys_idx) > 1):
        out.append(f"system role at {sys_idx}: docs say system only once, as the first message")
    for m in msgs:
        if m.get("role") != "tool" and "tool_call_id" in m:
            out.append("tool_call_id outside a tool message")
        for c in m.get("content") or [] if isinstance(m.get("content"), list) else []:
            if c.get("type") == "image_url" and not c["image_url"]["url"].startswith("data:"):
                out.append("NOTE image URL: docs say Claude needs base64 (URLs not supported)")
    return out


def main():
    p = ai.databricks(host="https://example.cloud.databricks.com", token="t")
    model = p.model("databricks-claude-sonnet-5")
    t = Table("databricks chat (doc tables, 2026-12-15)")
    for label, prompt, opts in chat_variants():
        req = t.run(label, lambda: build_chat(model, prompt, opts))
        if req is None:
            continue
        problems = [] if req.path == "/chat/completions" else [f"path {req.path}"]
        problems += validate(V_CHAT, req.body) + doc_rules(req.body)
        t.add(label, verdict(problems), " || ".join(problems))
    a = p.adapter
    for label, req in [("embed", a.embed_request("databricks-gte-large-en", ["a", "b"], None)),
                       ("embed dims", a.embed_request("databricks-qwen3-embedding-0-6b", ["a"], 256))]:
        problems = validate(V_EMBED, req.body)
        t.add(label, verdict(problems), " || ".join(problems))

    # responses: Claude reasoning blocks and Databricks' own usage fields
    data = {
        "id": "chatcmpl_1", "object": "chat.completion", "created": 1, "model": "databricks-claude-sonnet-5",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant",
            "content": [
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Need weather.", "signature": "sig"}]},
                {"type": "text", "text": "Checking."},
            ],
            "tool_calls": [{"id": "toolu_1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\":\"Oslo\"}"}}],
        }}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140, "reasoning_tokens": 25,
                  "cache_read_input_tokens": 60, "cache_creation_input_tokens": 30},
    }
    reply = a.reply(copy.deepcopy(data))
    problems = []
    check(reply.text == "Checking.", f"text {reply.text!r}", problems)
    check(reply.thinking == "Need weather.", f"thinking {reply.thinking!r}", problems)
    check(reply.stop == "tool_calls", f"stop {reply.stop}", problems)
    check([(c.id, c.arguments) for c in reply.tool_calls] == [("toolu_1", {"city": "Oslo"})], "calls", problems)
    check(reply.usage.output == 40, f"usage.output {reply.usage.output}", problems)
    check(reply.usage.reasoning == 25, f"usage.reasoning {reply.usage.reasoning} != 25 (top-level reasoning_tokens)", problems)
    check(reply.usage.cache_read == 60, f"usage.cache_read {reply.usage.cache_read} != 60 (top-level cache_read_input_tokens)", problems)
    check(reply.usage.cache_write == 30, f"usage.cache_write {reply.usage.cache_write} != 30 (top-level cache_creation_input_tokens)", problems)
    t.add("reply claude reasoning + tool call + usage", verdict(problems), " || ".join(problems))
    # replay that reply
    hist = [user("Hi"), reply.message, user(ToolResult("toolu_1", "sunny"))]
    req = model.request(hist, tools=[weather])
    problems = validate(V_CHAT, req.body) + doc_rules(req.body)
    t.add("replay claude reasoning reply", verdict(problems), " || ".join(problems))
    # stream chunks (OpenAI-shaped) with Databricks usage
    head = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m"}
    chunks = [
        {**head, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}, "finish_reason": None}]},
        {**head, "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}},
    ]
    st = a.stream_state()
    out: list = []
    for c in chunks:
        st.feed("", c, out)
    r = st.finish()
    problems = []
    check(r.text == "Hello" and r.stop == "end" and r.usage.input == 10, f"stream {r.text!r} {r.stop} {r.usage}", problems)
    t.add("stream text + usage", verdict(problems), " || ".join(problems))
    t.print()


if __name__ == "__main__":
    main()
