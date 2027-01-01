# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The call forms that aren't JSON objects, read as written."""
from __future__ import annotations

import pytest

from senbonzakura import callforms, capability, toolcall


def function(name, **params):
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def test_function_tags_give_every_call_in_order_with_typed_values():
    reply = function("a", city="New York", days=3, live="True", tags='["x"]') + function("b")
    assert callforms.read(reply) == [("a", {"city": "New York", "days": 3, "live": True, "tags": ["x"]}), ("b", {})]


def test_a_declared_text_value_stays_text_and_keeps_its_own_lines():
    assert callforms.read(function("a", code="007\n  x"), {("a", "code")}) == [("a", {"code": "007\n  x"})]
    assert callforms.read(function("a", none="None", no="False")) == [("a", {"none": None, "no": False})]


def test_the_invoke_form_is_read():
    reply = ('<minimax:tool_call>\n<invoke name="a">\n<parameter name="city">Paris</parameter>\n'
             '<parameter name="n" string="false">2</parameter>\n</invoke>\n</minimax:tool_call>')
    assert callforms.read(reply) == [("a", {"city": "Paris", "n": 2})]


@pytest.mark.parametrize(("body", "args"), [
    ('{"city": "Paris"}', {"city": "Paris"}),
    ("", {}),
    ("Paris", {"__unparsed__": "Paris"}),
    ("[1]", {"__unparsed__": "[1]"}),
])
def test_a_function_body_without_parameter_tags(body, args):
    assert callforms.read(f"<function=a>{body}</function>") == [("a", args)]


def test_the_args_marker_form_is_read_with_or_without_a_call_id():
    assert callforms.read('[TOOL_CALLS]a[ARGS]{"x": 1}[TOOL_CALLS]b[CALL_ID]q1[ARGS]{}') == [("a", {"x": 1}),
                                                                                             ("b", {})]
    assert callforms.read("[TOOL_CALLS]a[ARGS]{broken") == []
    assert callforms.read("[TOOL_CALLS]a[ARGS][1]") == []


@pytest.mark.parametrize("reply", ["", None, "prose about <function=x> with no end", '<invoke name="a">'])
def test_an_unfinished_or_absent_call_gives_nothing(reply):
    assert callforms.read(reply) == []


def test_the_three_readers_agree_on_a_function_tag_call():
    reply = function("weather.get", city="Paris")
    wanted = ("weather.get", {"city": "Paris"})
    assert toolcall.read_calls(reply) == ([wanted], False)
    assert capability.tool_call(reply) == wanted
    assert capability.emitted_tool_call(reply) == (wanted, None)


def test_a_json_looking_value_is_not_read_as_a_second_call():
    reply = function("a", payload='{"name": "other", "arguments": {}}')
    assert toolcall.read_calls(reply) == ([("a", {"payload": {"name": "other", "arguments": {}}})], False)


def test_an_unfinished_function_tag_is_unreadable_not_silent():
    assert toolcall.read_calls("<function=a><parameter=x>1") == ([], True)
    assert toolcall.read_calls('<invoke name="a">') == ([], True)


def test_validity_reads_a_text_argument_as_the_schema_declares_it():
    schema = {"name": "a", "parameters": {"type": "object", "properties": {"id": {"type": "string"}},
                                          "required": ["id"]}}
    assert capability.tool_call_validity(function("a", id="42"), schema)["valid"] is True
