"""Google API discovery document -> strict JSON Schema (2020-12).

- object with properties -> additionalProperties: false
- `$ref: X` -> `#/$defs/X`; `type: any` -> {}
- int64/uint64 -> integer or numeric string; byte/datetime/duration -> string
- `Required.` at the start of a description -> JSON Schema `required`
  (request side only: `required=True`)
- `readOnly` fields are dropped from request schemas (`Output only.`), so
  sending one is flagged
"""

from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator


def _conv(s: dict[str, Any], request: bool) -> dict[str, Any]:
    if "$ref" in s:
        return {"$ref": "#/$defs/" + s["$ref"]}
    t = s.get("type")
    out: dict[str, Any] = {}
    if t == "any" or t is None:
        out = {}
    elif t == "object":
        out["type"] = "object"
        if "properties" in s:
            props = {}
            required = []
            for k, v in s["properties"].items():
                if request and v.get("readOnly"):
                    continue
                props[k] = _conv(v, request)
                if request and (v.get("description") or "").lstrip().startswith("Required."):
                    required.append(k)
            out["properties"] = props
            if required:
                out["required"] = required
            if "additionalProperties" in s:
                out["additionalProperties"] = _conv(s["additionalProperties"], request)
            else:
                out["additionalProperties"] = False
        elif "additionalProperties" in s:
            out["additionalProperties"] = _conv(s["additionalProperties"], request)
    elif t == "array":
        out["type"] = "array"
        if "items" in s:
            out["items"] = _conv(s["items"], request)
    elif t == "integer":
        out["type"] = "integer"
    elif t == "number":
        out["type"] = ["number", "string"]  # NaN/Infinity as strings in proto JSON
    elif t == "boolean":
        out["type"] = "boolean"
    elif t == "string":
        if s.get("format") in ("int64", "uint64"):
            out["anyOf"] = [{"type": "integer"}, {"type": "string", "pattern": r"^-?\d+$"}]
        else:
            out["type"] = "string"
            if "enum" in s:
                out["enum"] = list(s["enum"])
    return out


class Discovery:
    def __init__(self, path: str) -> None:
        self.doc = json.load(open(path))
        self.req = {n: _conv(s, True) for n, s in self.doc["schemas"].items()}
        self.resp = {n: _conv(s, False) for n, s in self.doc["schemas"].items()}

    def validator(self, name: str, request: bool = True) -> Draft202012Validator:
        defs = self.req if request else self.resp
        return Draft202012Validator({"$defs": defs, "$ref": "#/$defs/" + name})

    def method(self, resource: str, name: str) -> dict[str, Any]:
        return self.doc["resources"][resource]["methods"][name]
