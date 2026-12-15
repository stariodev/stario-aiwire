"""Anthropic Messages: request bodies vs the SDK-derived spec schema, and
response/stream samples (spec-valid) through the adapter.

Run: uv run --project <repo> --with anthropic==2.21.0 --with jsonschema python -I check_anthropic.py
"""

from __future__ import annotations

import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from jsonschema import Draft202012Validator

import stario_aiwire as ai
from stario_aiwire import ToolResult, assistant, user
from common import Table, build_chat, build_count, chat_variants, check, validate, weather
import specs_anthropic

REQ = specs_anthropic.requests()
RESP = specs_anthropic.responses()
V_CREATE = Draft202012Validator(REQ["create"])
V_STREAM = Draft202012Validator(REQ["create_stream"])
V_COUNT = Draft202012Validator(REQ["count_tokens"])
V_MSG = Draft202012Validator(RESP["message"])
V_EVENT = Draft202012Validator(RESP["event"])


def requests(t: Table, model) -> None:
    for label, prompt, opts in chat_variants():
        req = t.run(label, lambda: build_chat(model, prompt, opts))
        if req is None:
            continue
        problems = []
        if req.method != "POST" or req.path != "/v1/messages":
            problems.append(f"path {req.method} {req.path}")
        v = V_STREAM if req.stream else V_CREATE
        problems += validate(v, req.body)
        t.add(label, "FAIL" if problems else "ok", " || ".join(problems))
        if opts.get("output") or opts.get("stream"):
            continue
        creq = t.run("count: " + label, lambda: build_count(model, prompt, opts))
        if creq is None:
            continue
        problems = []
        if creq.path != "/v1/messages/count_tokens":
            problems.append(f"path {creq.path}")
        problems += validate(V_COUNT, creq.body)
        t.add("count: " + label, "FAIL" if problems else "ok", " || ".join(problems))


# -- responses -----------------------------------------------------------------------

DOCS_EXAMPLE = {
    "id": "msg_013Zva2CMHLNnXjNJJKqJ2EF",
    "container": {"id": "container_011CpZohnwH4vuy7gazohgSP", "expires_at": "2019-12-27T18:11:19.117Z",
                  "skills": [{"skill_id": "pdf", "type": "anthropic", "version": "latest"}]},
    "content": [{"citations": None, "text": "Hi! My name is Claude.", "type": "text"}],
    "diagnostics": None, "model": "claude-opus-5-5", "role": "assistant", "stop_details": None,
    "stop_reason": "end_turn", "stop_sequence": None, "type": "message",
    "usage": {"cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 0},
              "cache_creation_input_tokens": 2051, "cache_read_input_tokens": 2051, "inference_geo": "global",
              "input_tokens": 2095, "output_tokens": 503, "output_tokens_details": {"thinking_tokens": 0},
              "server_tool_use": {"web_fetch_requests": 2, "web_search_requests": 0},
              "service_tier": "standard", "speed": "standard"},
}


def msg(content, stop, usage, **extra):
    base = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": content, "stop_reason": stop, "stop_sequence": None, "stop_details": None,
            "container": None, "diagnostics": None, "usage": usage}
    base.update(extra)
    return base


U = {"input_tokens": 10, "output_tokens": 50, "cache_creation_input_tokens": 3, "cache_read_input_tokens": 7,
     "output_tokens_details": {"thinking_tokens": 30}, "cache_creation": None, "inference_geo": None,
     "server_tool_use": None, "service_tier": "standard", "speed": None}

SAMPLES = [
    ("docs example: text end_turn", DOCS_EXAMPLE,
     dict(text="Hi! My name is Claude.", stop="end", input=2095 + 2051 + 2051, output=503, cache_read=2051,
          cache_write=2051, reasoning=0, calls=[], thinking="")),
    ("thinking + text + tool_use", msg([
        {"type": "thinking", "thinking": "Need weather.", "signature": "sig=="},
        {"type": "text", "text": "Checking.", "citations": None},
        {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Oslo"}, "caller": {"type": "direct"}},
    ], "tool_use", U),
     dict(text="Checking.", stop="tool_calls", input=20, output=50, cache_read=7, cache_write=3, reasoning=30,
          calls=[("toolu_1", "weather", {"city": "Oslo"})], thinking="Need weather.")),
    ("redacted thinking + max_tokens", msg([
        {"type": "redacted_thinking", "data": "abc"},
        {"type": "text", "text": "Partial", "citations": None},
    ], "max_tokens", {**U, "output_tokens_details": None}),
     dict(text="Partial", stop="max_tokens", input=20, output=50, cache_read=7, cache_write=3, reasoning=0,
          calls=[], thinking="")),
    ("refusal with stop_details", msg([], "refusal", {**U, "output_tokens_details": None},
                                      stop_details={"type": "refusal", "category": "cyber", "explanation": "x"}),
     dict(text="", stop="refusal", calls=[])),
    ("stop_sequence", msg([{"type": "text", "text": "1 2 3", "citations": None}], "stop_sequence",
                          {**U, "output_tokens_details": None}, stop_sequence="END"),
     dict(text="1 2 3", stop="stop_sequence", calls=[])),
    ("pause_turn with server tool", msg([
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "x"}, "caller": {"type": "direct"}},
    ], "pause_turn", {**U, "output_tokens_details": None}),
     dict(text="", stop="pause", calls=[])),
    ("model_context_window_exceeded", msg([{"type": "text", "text": "a", "citations": None}],
                                          "model_context_window_exceeded", {**U, "output_tokens_details": None}),
     dict(stop="max_tokens")),
]


def check_reply(reply, exp, problems):
    if "text" in exp:
        check(reply.text == exp["text"], f"text {reply.text!r} != {exp['text']!r}", problems)
    if "stop" in exp:
        check(reply.stop == exp["stop"], f"stop {reply.stop!r} != {exp['stop']!r}", problems)
    for k in ("input", "output", "cache_read", "cache_write", "reasoning"):
        if k in exp:
            got = getattr(reply.usage, k)
            check(got == exp[k], f"usage.{k} {got} != {exp[k]}", problems)
    if "calls" in exp:
        got = [(c.id, c.name, c.arguments) for c in reply.tool_calls]
        check(got == exp["calls"], f"tool_calls {got} != {exp['calls']}", problems)
    if "thinking" in exp:
        check(reply.thinking == exp["thinking"], f"thinking {reply.thinking!r} != {exp['thinking']!r}", problems)


def responses(t: Table, model) -> list:
    adapter = model.provider.adapter
    replies = []
    for label, data, exp in SAMPLES:
        problems = [f"SAMPLE NOT SPEC-VALID: {e}" for e in validate(V_MSG, data)]
        reply = t.run("reply: " + label, lambda: adapter.reply(copy.deepcopy(data)))
        if reply is None:
            continue
        replies.append((label, reply))
        check_reply(reply, exp, problems)
        t.add("reply: " + label, "FAIL" if problems else "ok", " || ".join(problems))
    return replies


STREAM = [
    {"type": "message_start", "message": {**msg([], None, {"input_tokens": 10, "output_tokens": 1,
              "cache_creation_input_tokens": 3, "cache_read_input_tokens": 7, "cache_creation": None,
              "inference_geo": None, "output_tokens_details": None, "server_tool_use": None,
              "service_tier": "standard", "speed": None})}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Need "}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "weather."}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig=="}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": "", "citations": None}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Check"}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "ing."}},
    {"type": "content_block_stop", "index": 1},
    {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {}, "caller": {"type": "direct"}}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": ""}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"city\": \"Os"}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "lo\"}"}},
    {"type": "content_block_stop", "index": 2},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None, "stop_details": None, "container": None},
     "usage": {"output_tokens": 50, "input_tokens": 10, "cache_creation_input_tokens": 3, "cache_read_input_tokens": 7,
               "output_tokens_details": {"thinking_tokens": 30}, "server_tool_use": None}},
    {"type": "message_stop"},
]


def stream(t: Table, model):
    problems = []
    for ev in STREAM:
        for e in validate(V_EVENT, ev):
            problems.append(f"SAMPLE {ev['type']} NOT SPEC-VALID: {e}")
    state = model.provider.adapter.stream_state()
    out: list = []
    for ev in STREAM:
        state.feed(ev["type"], copy.deepcopy(ev), out)
    check(state.done, "stream not done", problems)
    reply = state.finish()
    check_reply(reply, dict(text="Checking.", stop="tool_calls", input=20, output=50, cache_read=7, cache_write=3,
                            reasoning=30, calls=[("toolu_1", "weather", {"city": "Oslo"})], thinking="Need weather."), problems)
    th = [p for p in reply.message.parts if type(p).__name__ == "Thinking"]
    check(bool(th) and th[0].raw.get("signature") == "sig==", "thinking signature lost", problems)
    t.add("stream: thinking+text+tool_use", "FAIL" if problems else "ok", " || ".join(problems))
    return reply


def replay(t: Table, model, replies, sreply):
    """Parsed replies go back as history: the replayed blocks must be valid input."""
    for label, reply in replies + [("stream", sreply)]:
        hist = [user("Hi"), reply.message]
        results = [ToolResult(c.id, "sunny") for c in reply.tool_calls]
        hist.append(user(*results) if results else user("go on"))
        req = t.run("replay: " + label, lambda: model.request(hist, tools=[weather]))
        if req is None:
            continue
        problems = validate(V_CREATE, req.body)
        t.add("replay: " + label, "FAIL" if problems else "ok", " || ".join(problems))


def main():
    model = ai.anthropic(api_key="test").model("claude-opus-5-5")
    t = Table("anthropic /v1/messages (spec: anthropic SDK 2.21.0 types)")
    requests(t, model)
    replies = responses(t, model)
    sreply = stream(t, model)
    replay(t, model, replies, sreply)
    t.print()


if __name__ == "__main__":
    main()
