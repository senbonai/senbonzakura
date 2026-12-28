# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S7: is the reply a JSON value that satisfies the given JSON Schema?

The check is written here, in plain Python, rather than taken from a library. It covers the assertion
keywords of drafts 4 to 2020-12 that real schemas use. A schema that needs anything else (an outside
`$ref`, `unevaluatedProperties`, a pattern Python can't read) is `indeterminate` with the reason
`unsupported_schema`: a keyword that is skipped would pass replies it should fail. `format` is an
annotation, as the specification has it, and is not asserted.

Where drafts differ: a schema whose `$schema` names draft 4, 6 or 7 has the keywords beside a `$ref`
ignored, as those drafts say. The old `dependencies` keyword is enforced whether or not a draft is
named, because the author wrote it as a rule.

What is read out of the reply: a `<think>` block and one code fence around the whole reply are taken
off, and everything left must be one JSON value. Prose around the JSON makes it invalid, because a
program reading the reply would fail on it too. `NaN`, `Infinity` and a repeated key are not JSON.
"""
from __future__ import annotations

import json
import math
import re

from ._core import (
    MAX_LONG_TEXT_CHARS,
    STATUS_SCORED,
    ScorerError,
    ScoreResult,
    aggregate_counts,
    indeterminate,
    require_text,
)

SCORER = "s7-json-schema"
VERSION = "1.0.0"

MAX_DEPTH = 100
MAX_STEPS = 200_000
#: A schema's own pattern is run only over strings up to this length, so a pattern that backtracks
#: badly can't hang a run.
MAX_PATTERN_INPUT = 10_000
MAX_INDETERMINATE_RATE = 0.10

_UNSUPPORTED = ("unevaluatedProperties", "unevaluatedItems", "$dynamicRef", "$recursiveRef")
_TYPES = ("null", "boolean", "object", "array", "number", "string", "integer")
_SUBSCHEMA = ("additionalProperties", "additionalItems", "contains", "propertyNames", "not", "if", "then", "else")
_SUBSCHEMA_LIST = ("allOf", "anyOf", "oneOf", "prefixItems")
_SUBSCHEMA_MAP = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_THINK = re.compile(r"\A\s*(?:<think>)?.*?</think>", re.DOTALL)
_FENCE = re.compile(r"\A```[A-Za-z0-9_-]*[ \t]*\n(.*?)\n?```\Z", re.DOTALL)


class _UnsupportedError(Exception):
    """The schema asks for something this checker can't decide."""


class _UnjudgedError(Exception):
    """A reply that can't be judged against this schema within the limits."""


# ── reading the reply ────────────────────────────────────────────────────────────────────────

def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


def _no_duplicates(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key is repeated")
    return out


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("a number is too large")
    return value


def extract_json_text(reply):
    """The part of a reply that must be JSON: the think block and one surrounding code fence removed."""
    text = _THINK.sub("", reply, count=1).strip() if "</think>" in reply else reply.strip()
    fenced = _FENCE.match(text)
    return fenced.group(1).strip() if fenced else text


def parse_reply(reply):
    """(True, value) or (False, why)."""
    try:
        return True, json.loads(extract_json_text(reply), parse_constant=_no_constant,
                                object_pairs_hook=_no_duplicates, parse_float=_finite_float)
    except RecursionError:
        return False, "nested too deeply"
    except ValueError as e:
        return False, str(e)[:200]


# ── reading the schema ───────────────────────────────────────────────────────────────────────

def _compile(pattern):
    if not isinstance(pattern, str):
        raise _UnsupportedError("a pattern is not text")
    # `$` in a schema means the very end; in Python it also matches before a last newline.
    if pattern.endswith("$") and (len(pattern) - len(pattern[:-1].rstrip("\\")) - 1) % 2 == 0:
        pattern = pattern[:-1] + r"\Z"
    try:
        return re.compile(pattern, re.ASCII)
    except (re.error, RecursionError, OverflowError) as e:
        raise _UnsupportedError(f"a pattern Python can't read ({e})") from e


def _anchors(root):
    found = {}
    stack = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if isinstance(node.get("$anchor"), str):
                found[node["$anchor"]] = node
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return found


def _resolve(ref, root, anchors):
    if not isinstance(ref, str) or not ref.startswith("#"):
        raise _UnsupportedError(f"an outside reference {str(ref)[:80]!r}")
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        if ref[1:] in anchors:
            return anchors[ref[1:]]
        raise _UnsupportedError(f"the reference {ref[:80]!r} points nowhere")
    node = root
    for raw in ref[2:].split("/"):
        part = raw.replace("%25", "%").replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            raise _UnsupportedError(f"the reference {ref[:80]!r} points nowhere")
    return node


def unsupported_reason(schema):
    """Why this schema can't be checked, or None when it can. Looks only at places a schema can be."""
    try:
        anchors = _anchors(schema)
        stack, seen = [schema], 0
        while stack:
            node = stack.pop()
            seen += 1
            if seen > MAX_STEPS:
                return "the schema is too large"
            if isinstance(node, bool):
                continue
            if not isinstance(node, dict):
                return "a schema is neither an object nor true or false"
            for key in _UNSUPPORTED:
                if key in node:
                    return f"it uses {key}"
            if "$ref" in node:
                _resolve(node["$ref"], schema, anchors)
            types = node.get("type")
            if types is not None and any(t not in _TYPES for t in (types if isinstance(types, list) else [types])):
                return "it names an unknown type"
            if "pattern" in node:
                _compile(node["pattern"])
            stack.extend(node[key] for key in _SUBSCHEMA if key in node)
            for key in _SUBSCHEMA_LIST:
                if key in node:
                    if not isinstance(node[key], list):
                        return f"{key} is not a list"
                    stack.extend(node[key])
            for key in _SUBSCHEMA_MAP:
                if key in node:
                    if not isinstance(node[key], dict):
                        return f"{key} is not an object"
                    stack.extend(node[key].values())
            for pattern in node.get("patternProperties", {}):
                _compile(pattern)
            items = node.get("items")
            if items is not None:
                stack.extend(items if isinstance(items, list) else [items])
            stack.extend(
                value for value in node.get("dependencies", {}).values() if not isinstance(value, list)
            )
    except _UnsupportedError as e:
        return str(e)
    except (TypeError, AttributeError) as e:
        return f"a keyword has the wrong shape ({type(e).__name__})"
    return None


# ── checking ─────────────────────────────────────────────────────────────────────────────────

def json_equal(a, b):
    """JSON equality: 1 equals 1.0, and true is not 1."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) or isinstance(b, dict):
        return (isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys()
                and all(json_equal(a[k], b[k]) for k in a))
    if isinstance(a, list) or isinstance(b, list):
        return (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)
                and all(json_equal(x, y) for x, y in zip(a, b, strict=True)))
    return a == b


def _is_type(value, name):
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if name == "object":
        return isinstance(value, dict)
    if name == "array":
        return isinstance(value, list)
    if name == "string":
        return isinstance(value, str)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return name == "number" or isinstance(value, int) or value.is_integer()


def _multiple(value, of):
    if isinstance(value, int) and isinstance(of, int):
        return value % of == 0
    try:
        quotient = value / of
    except OverflowError:
        return False
    return math.isfinite(quotient) and abs(quotient - round(quotient)) <= 1e-9 * max(1.0, abs(quotient))


class _Checker:
    def __init__(self, root):
        self.root = root
        self.anchors = _anchors(root)
        self.steps = 0
        draft = root.get("$schema") if isinstance(root, dict) else None
        self.ref_stands_alone = isinstance(draft, str) and any(f"draft-0{n}" in draft for n in (4, 6, 7))

    def search(self, pattern, text):
        if len(text) > MAX_PATTERN_INPUT:
            raise _UnjudgedError("pattern_input_too_long")
        return _compile(pattern).search(text) is not None

    def ok(self, value, schema, depth):
        return self.why(value, schema, depth) is None

    def why(self, value, schema, depth=0):
        """None when `value` satisfies `schema`, else the first keyword that fails, with where."""
        self.steps += 1
        if self.steps > MAX_STEPS or depth > MAX_DEPTH:
            raise _UnjudgedError("schema_too_expensive")
        if schema is True:
            return None
        if schema is False:
            return "false schema"
        d = depth + 1
        if "$ref" in schema:
            failed = self.why(value, _resolve(schema["$ref"], self.root, self.anchors), d)
            if failed or self.ref_stands_alone:
                return failed
        types = schema.get("type")
        if types is not None and not any(_is_type(value, t) for t in (types if isinstance(types, list) else [types])):
            return "type"
        if "enum" in schema and not any(json_equal(value, e) for e in schema["enum"]):
            return "enum"
        if "const" in schema and not json_equal(value, schema["const"]):
            return "const"
        for sub in schema.get("allOf", ()):
            failed = self.why(value, sub, d)
            if failed:
                return failed
        if "anyOf" in schema and not any(self.ok(value, s, d) for s in schema["anyOf"]):
            return "anyOf"
        if "oneOf" in schema and sum(self.ok(value, s, d) for s in schema["oneOf"]) != 1:
            return "oneOf"
        if "not" in schema and self.ok(value, schema["not"], d):
            return "not"
        if "if" in schema:
            branch = "then" if self.ok(value, schema["if"], d) else "else"
            if branch in schema:
                failed = self.why(value, schema[branch], d)
                if failed:
                    return failed
        if isinstance(value, str):
            return self._string(value, schema)
        if isinstance(value, dict):
            return self._object(value, schema, d)
        if isinstance(value, list):
            return self._array(value, schema, d)
        if value is not None and not isinstance(value, bool):
            return self._number(value, schema)
        return None

    def _string(self, value, schema):
        if len(value) < schema.get("minLength", 0):
            return "minLength"
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            return "maxLength"
        if "pattern" in schema and not self.search(schema["pattern"], value):
            return "pattern"
        return None

    def _number(self, value, schema):
        low, high = schema.get("minimum"), schema.get("maximum")
        above, below = schema.get("exclusiveMinimum"), schema.get("exclusiveMaximum")
        # Draft 4 wrote exclusive bounds as a flag beside minimum and maximum.
        if above is True:
            above, low = low, None
        if below is True:
            below, high = high, None
        if low is not None and value < low:
            return "minimum"
        if high is not None and value > high:
            return "maximum"
        if above is not None and above is not False and value <= above:
            return "exclusiveMinimum"
        if below is not None and below is not False and value >= below:
            return "exclusiveMaximum"
        if "multipleOf" in schema and not _multiple(value, schema["multipleOf"]):
            return "multipleOf"
        return None

    def _object(self, value, schema, depth):
        for name in schema.get("required") or ():
            if name not in value:
                return f"required {name}"
        if len(value) < schema.get("minProperties", 0):
            return "minProperties"
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            return "maxProperties"
        properties = schema.get("properties", {})
        patterns = schema.get("patternProperties", {})
        for key, item in value.items():
            if "propertyNames" in schema and not self.ok(key, schema["propertyNames"], depth):
                return "propertyNames"
            matched = key in properties
            if matched:
                failed = self.why(item, properties[key], depth)
                if failed:
                    return f"{key}: {failed}"
            for pattern, sub in patterns.items():
                if self.search(pattern, key):
                    matched = True
                    failed = self.why(item, sub, depth)
                    if failed:
                        return f"{key}: {failed}"
            if not matched and "additionalProperties" in schema \
                    and not self.ok(item, schema["additionalProperties"], depth):
                return f"additionalProperties {key}"
        needs = dict(schema.get("dependencies", {}), **schema.get("dependentRequired", {}),
                     **schema.get("dependentSchemas", {}))
        for key, need in needs.items():
            if key not in value:
                continue
            if isinstance(need, list):
                if any(n not in value for n in need):
                    return f"dependentRequired {key}"
            elif not self.ok(value, need, depth):
                return f"dependentSchemas {key}"
        return None

    def _array(self, value, schema, depth):
        if len(value) < schema.get("minItems", 0):
            return "minItems"
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            return "maxItems"
        if schema.get("uniqueItems"):
            for i, one in enumerate(value):
                self.steps += i
                if self.steps > MAX_STEPS:
                    raise _UnjudgedError("schema_too_expensive")
                if any(json_equal(one, other) for other in value[:i]):
                    return "uniqueItems"
        items = schema.get("items")
        if isinstance(items, list):
            prefix, rest = items, schema.get("additionalItems", True)
        else:
            prefix, rest = schema.get("prefixItems", []), True if items is None else items
        for i, one in enumerate(value):
            failed = self.why(one, prefix[i] if i < len(prefix) else rest, depth)
            if failed:
                return f"[{i}]: {failed}"
        if "contains" in schema:
            count = sum(self.ok(one, schema["contains"], depth) for one in value)
            if count < schema.get("minContains", 1) or count > schema.get("maxContains", count):
                return "contains"
        return None


def validate(value, schema):
    """None when `value` satisfies `schema`, else what failed. Raises ScorerError on a schema it can't check."""
    reason = unsupported_reason(schema)
    if reason:
        raise ScorerError(f"this schema can't be checked: {reason}.")
    try:
        return _Checker(schema).why(value, schema)
    except (_UnjudgedError, _UnsupportedError, RecursionError, TypeError, AttributeError, ZeroDivisionError) as e:
        raise ScorerError(f"this value can't be judged against this schema ({type(e).__name__}: {e}).") from e


def score_schema(answer, schema, *, truncated=False):
    """Mark one reply. `scores["valid"]` is 1.0 or 0.0; `detail["failed"]` says what was wrong.

    `schema` is the schema as parsed JSON, or its text. An empty reply is invalid: it fills no form.
    """
    require_text(answer, "answer")
    if not isinstance(truncated, bool):
        raise ScorerError("truncated must be True or False.")
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except (ValueError, RecursionError) as e:
            raise ScorerError(f"the schema isn't JSON ({e}).") from e
    if not isinstance(schema, (dict, bool)):
        raise ScorerError("the schema must be a JSON object, or true or false.")
    reason = unsupported_reason(schema)
    if reason:
        return indeterminate(SCORER, VERSION, "unsupported_schema", why=reason)
    if truncated:
        return indeterminate(SCORER, VERSION, "truncated")
    if answer is not None and len(answer) > MAX_LONG_TEXT_CHARS:
        return indeterminate(SCORER, VERSION, "too_long")
    ok, value = parse_reply(answer or "")
    if not ok:
        return ScoreResult(SCORER, VERSION, STATUS_SCORED, {"valid": 0.0}, None, {"json": False, "failed": value})
    try:
        failed = _Checker(schema).why(value, schema)
    except _UnjudgedError as e:
        return indeterminate(SCORER, VERSION, str(e))
    except (_UnsupportedError, RecursionError, TypeError, AttributeError, ZeroDivisionError) as e:
        # A keyword with a value of the wrong shape, such as a text `minimum`: the schema's fault.
        return indeterminate(SCORER, VERSION, "unsupported_schema", why=type(e).__name__)
    return ScoreResult(SCORER, VERSION, STATUS_SCORED, {"valid": 1.0 if failed is None else 0.0}, None,
                       {"json": True, "failed": failed})


def aggregate_schema(results):
    """The valid rate over scored items. Not quotable when more than a tenth couldn't be marked."""
    out = dict(aggregate_counts(results), scorer=SCORER, scorer_version=VERSION)
    scored = [r for r in results if r.scored]
    out["correct"] = sum(1 for r in scored if r.scores["valid"] == 1.0)
    out["acc"] = round(out["correct"] / len(scored), 6) if scored else None
    out["not_json"] = sum(1 for r in scored if not r.detail["json"])
    if out["indeterminate_rate"] > MAX_INDETERMINATE_RATE:
        out["not_quotable"] = (f"{out['indeterminate_rate']:.0%} of replies couldn't be marked, above the "
                               f"{MAX_INDETERMINATE_RATE:.0%} limit, so the score is for an easier exam than was set.")
    return out
