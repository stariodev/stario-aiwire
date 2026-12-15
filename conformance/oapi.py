"""OpenAPI 3.1 components -> strict JSON Schema (2020-12) validators.

- `#/components/schemas/X` refs become `#/$defs/X`.
- `oneOf` becomes `anyOf` (shape check, not exclusivity).
- `nullable: true` (3.0 leftovers) adds `null`.
- Unknown keys are flagged with `unevaluatedProperties: false` on every
  object schema, except schemas used as members of a composition whose
  parent has its own properties or is an `allOf` (those get an open copy).
"""

from __future__ import annotations

import copy
import json
from typing import Any

from jsonschema import Draft202012Validator

PREFIX = "#/components/schemas/"


class Spec:
    def __init__(self, path: str) -> None:
        self.doc = json.load(open(path))
        self.raw = self.doc["components"]["schemas"]
        self.defs: dict[str, Any] = {}
        self._open: set[str] = set()
        for name, s in self.raw.items():
            self.defs[name] = self._conv(copy.deepcopy(s), strict=True)
        # open copies requested while converting
        pending = list(self._open)
        done: set[str] = set()
        while pending:
            name = pending.pop()
            if name in done:
                continue
            done.add(name)
            before = set(self._open)
            self.defs[name + "__open"] = self._conv(copy.deepcopy(self.raw[name]), strict=False)
            pending.extend(self._open - before)

    def _ref(self, ref: str, open_: bool) -> str:
        name = ref[len(PREFIX):]
        if open_:
            self._open.add(name)
            return "#/$defs/" + name + "__open"
        return "#/$defs/" + name

    def _conv(self, s: Any, strict: bool) -> Any:
        if isinstance(s, list):
            return [self._conv(x, True) for x in s]
        if not isinstance(s, dict):
            return s
        s = dict(s)
        if "$ref" in s and isinstance(s["$ref"], str) and s["$ref"].startswith(PREFIX):
            s["$ref"] = self._ref(s["$ref"], open_=not strict)
        if s.pop("nullable", False):
            if "type" in s:
                t = s["type"]
                s["type"] = list(t) + ["null"] if isinstance(t, list) else [t, "null"]
            else:
                s = {"anyOf": [s, {"type": "null"}]}
                return self._conv(s, strict)
        if "oneOf" in s:
            s["anyOf"] = s.pop("oneOf") + s.pop("anyOf", [])
        has_props = "properties" in s or "allOf" in s
        for key in ("allOf", "anyOf"):
            if key in s:
                # members of an allOf, or of a composition next to own
                # properties, must not close themselves
                member_open = key == "allOf" or has_props or not strict
                s[key] = [self._conv_member(m, member_open) for m in s[key]]
        for key in ("properties", "patternProperties", "$defs", "definitions"):
            if key in s and isinstance(s[key], dict):
                s[key] = {k: self._conv(v, True) for k, v in s[key].items()}
        for key in ("items", "additionalProperties", "not", "contains", "prefixItems"):
            if key in s and isinstance(s[key], (dict, list)):
                s[key] = self._conv(s[key], True)
        if "discriminator" in s:
            s.pop("discriminator")
        if strict and has_props and "additionalProperties" not in s and "unevaluatedProperties" not in s:
            s["unevaluatedProperties"] = False
        return s

    def _conv_member(self, m: Any, open_: bool) -> Any:
        if not open_:
            return self._conv(m, True)
        if isinstance(m, dict) and "$ref" in m and len(m) == 1:
            return {"$ref": self._ref(m["$ref"], open_=True)}
        return self._conv(m, False)

    def validator(self, name: str) -> Draft202012Validator:
        schema = {"$defs": self.defs, "$ref": "#/$defs/" + name}
        return Draft202012Validator(schema)

    def schema(self, name: str) -> Any:
        return self.raw[name]
