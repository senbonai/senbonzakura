# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tool calls that are not written as JSON objects: the XML function forms and Mistral's `[ARGS]` form.

`<function=name><parameter=key>value</parameter></function>` is what the Qwen3 Coder, Qwen 3.5 and LFM3 templates
write, `<invoke name="name"><parameter name="key">value</parameter></invoke>` is MiniMax M2's, and
`[TOOL_CALLS]name[ARGS]{...}` is the newer Mistral form.
"""
from __future__ import annotations

import json
import re

_FUNCTION = re.compile(r"<function=([^<>\n]+)>(.*?)</function>", re.DOTALL)
_INVOKE = re.compile(r'<invoke name="([^"\n]+)">(.*?)</invoke>', re.DOTALL)
_PARAMETER_TAG = re.compile(r"<parameter=([^<>\n]+)>(.*?)</parameter>", re.DOTALL)
_PARAMETER_NAME = re.compile(r'<parameter name="([^"\n]+)"[^<>]*>(.*?)</parameter>', re.DOTALL)
_ARGS = re.compile(r"\[TOOL_CALLS\]\s*([A-Za-z_][\w.\-]*)\s*(?:\[CALL_ID\]\s*\w*\s*)?\[ARGS\]\s*")
#: What Python writes where JSON has another spelling; the Qwen3 Coder template prints values this way.
_PYTHON = {"True": True, "False": False, "None": None}


def _value(raw, text):
    """One parameter's value: as written where the tool declares text, else read as JSON where it reads as JSON."""
    raw = raw.removeprefix("\n").removesuffix("\n")
    if text:
        return raw
    bare = raw.strip()
    if bare in _PYTHON:
        return _PYTHON[bare]
    try:
        return json.loads(bare)
    except (ValueError, RecursionError):
        return raw


def _arguments(name, body, parameter, strings):
    found = parameter.findall(body)
    if found:
        return {key.strip(): _value(raw, (name, key.strip()) in strings) for key, raw in found}
    if not body.strip():
        return {}
    try:
        doc = json.loads(body.strip())
    except (ValueError, RecursionError):
        doc = None
    return doc if isinstance(doc, dict) else {"__unparsed__": body.strip()}


def read(text, strings=frozenset()):
    """Every call written in one of these forms, as (name, arguments) in the order written.

    `strings` holds the (tool, argument) pairs declared as text.
    """
    text = text or ""
    found = []
    for tag, parameter in ((_FUNCTION, _PARAMETER_TAG), (_INVOKE, _PARAMETER_NAME)):
        for call in tag.finditer(text):
            name = call.group(1).strip()
            found.append((call.start(), (name, _arguments(name, call.group(2), parameter, strings))))
    decoder = json.JSONDecoder()
    for call in _ARGS.finditer(text):
        try:
            args, _end = decoder.raw_decode(text, call.end())
        except (ValueError, RecursionError):
            continue
        if isinstance(args, dict):
            found.append((call.start(), (call.group(1), args)))
    return [call for _start, call in sorted(found, key=lambda entry: entry[0])]
