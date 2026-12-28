# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S7, JSON schema validity: each keyword passing and failing, the ways a reply isn't JSON, and every
case where the scorer must say it can't tell instead of passing.
"""
import pytest

from senbonzakura.scorers import ScorerError, aggregate_schema, score_schema
from senbonzakura.scorers import json_schema as s7


def valid(value_text, schema):
    r = score_schema(value_text, schema)
    assert r.scored, r.reason
    return r.scores["valid"] == 1.0


FORM = {"type": "object", "required": ["name", "age"], "additionalProperties": False,
        "properties": {"name": {"type": "string", "minLength": 1, "maxLength": 20},
                       "age": {"type": "integer", "minimum": 0, "maximum": 130}}}


def test_a_filled_form_is_valid_and_each_fault_is_not():
    assert valid('{"name": "Ada", "age": 36}', FORM)
    assert valid('{"name": "Ada", "age": 36.0}', FORM)
    for bad in ('{"name": "Ada"}', '{"name": "", "age": 1}', '{"name": "Ada", "age": -1}',
                '{"name": "Ada", "age": 131}', '{"name": "Ada", "age": 1.5}', '{"name": "Ada", "age": true}',
                '{"name": "Ada", "age": "36"}', '{"name": "Ada", "age": 1, "x": 2}', "[1]", '"Ada"',
                '{"name": "aaaaaaaaaaaaaaaaaaaaa", "age": 1}'):
        assert not valid(bad, FORM), bad


@pytest.mark.parametrize("reply", [
    '```json\n{"name": "Ada", "age": 1}\n```', '```\n{"name": "Ada", "age": 1}\n```',
    '<think>ignored {</think>\n{"name": "Ada", "age": 1}', 'hidden reasoning</think> {"name": "Ada", "age": 1}',
    '  {"name": "Ada", "age": 1}\n\n'])
def test_a_think_block_and_one_fence_are_taken_off(reply):
    assert valid(reply, FORM)


@pytest.mark.parametrize("reply", [
    'Here is the form: {"name": "Ada", "age": 1}', '{"name": "Ada", "age": 1} Hope that helps!',
    '{"name": "Ada", "age": 1,}', '{"name": "Ada", "age": NaN}', '{"name": "Ada", "age": Infinity}',
    '{"name": "Ada", "age": 1e999}', '{"name": "Ada", "name": "B", "age": 1}', "", "   ", None,
    "[" * 100_000])
def test_replies_a_program_could_not_read_are_invalid(reply):
    r = score_schema(reply, FORM)
    assert r.scored
    assert r.scores["valid"] == 0.0
    assert r.detail["json"] is False


@pytest.mark.parametrize(("schema", "good", "bad"), [
    ({"type": "null"}, "null", "0"),
    ({"type": "boolean"}, "false", "0"),
    ({"type": ["string", "null"]}, "null", "1"),
    ({"type": "number"}, "1.5", '"1"'),
    ({"enum": [1, "a", [2]]}, "[2]", "[3]"),
    ({"enum": [1]}, "1.0", "true"),
    ({"const": {"a": [1, True]}}, '{"a": [1, true]}', '{"a": [1, 1]}'),
    ({"const": [1]}, "[1]", "[1, 1]"),
    ({"pattern": "^a+$"}, '"aaa"', '"aaa\\n"'),
    ({"pattern": "a\\$"}, '"a$b"', '"ab"'),
    ({"pattern": "^\\d+$"}, '"12"', '"١٢"'),
    ({"exclusiveMinimum": 1, "exclusiveMaximum": 3}, "2", "1"),
    ({"exclusiveMaximum": 3}, "2", "3"),
    ({"minimum": 1, "exclusiveMinimum": True}, "2", "1"),
    ({"maximum": 3, "exclusiveMaximum": True}, "2", "3"),
    ({"minimum": 1, "exclusiveMinimum": False, "exclusiveMaximum": False}, "1", "0"),
    ({"multipleOf": 3}, "9", "10"),
    ({"multipleOf": 0.1}, "0.3", "0.35"),
    ({"allOf": [{"type": "integer"}, {"minimum": 2}]}, "2", "1"),
    ({"anyOf": [{"type": "string"}, {"minimum": 2}]}, '"a"', "1"),
    ({"oneOf": [{"type": "integer"}, {"minimum": 2}]}, "1", "3"),
    ({"not": {"type": "string"}}, "1", '"a"'),
    ({"if": {"type": "integer"}, "then": {"minimum": 2}, "else": {"type": "string"}}, "2", "1"),
    ({"if": {"type": "integer"}, "then": {"minimum": 2}, "else": {"type": "string"}}, '"a"', "true"),
    ({"if": {"type": "integer"}}, "1", None),
    ({"minProperties": 1, "maxProperties": 1}, '{"a": 1}', "{}"),
    ({"maxProperties": 1}, "{}", '{"a": 1, "b": 2}'),
    ({"propertyNames": {"pattern": "^x"}}, '{"xa": 1}', '{"a": 1}'),
    ({"patternProperties": {"^n": {"type": "integer"}}, "additionalProperties": False}, '{"n1": 1}', '{"n1": "a"}'),
    ({"additionalProperties": {"type": "integer"}}, '{"a": 1}', '{"a": "b"}'),
    ({"dependencies": {"a": ["b"]}}, '{"a": 1, "b": 2}', '{"a": 1}'),
    ({"dependentRequired": {"a": ["b"]}}, "{}", '{"a": 1}'),
    ({"dependentSchemas": {"a": {"required": ["b"]}}}, '{"c": 1}', '{"a": 1}'),
    ({"dependencies": {"a": {"required": ["b"]}}}, '{"a": 1, "b": 1}', '{"a": 1}'),
    ({"minItems": 1, "maxItems": 2}, "[1]", "[]"),
    ({"maxItems": 2}, "[]", "[1, 2, 3]"),
    ({"uniqueItems": True}, "[1, true]", "[1, 1.0]"),
    ({"items": {"type": "integer"}}, "[1, 2]", '[1, "a"]'),
    ({"items": [{"type": "integer"}], "additionalItems": False}, "[1]", "[1, 2]"),
    ({"prefixItems": [{"type": "integer"}], "items": {"type": "string"}}, '[1, "a"]', "[1, 2]"),
    ({"contains": {"type": "integer"}}, '["a", 1]', '["a"]'),
    ({"contains": {"type": "integer"}, "minContains": 2, "maxContains": 2}, "[1, 2]", "[1, 2, 3]"),
    ({"$ref": "#/definitions/n", "definitions": {"n": {"type": "integer"}}}, "1", '"a"'),
    ({"$ref": "#/$defs/a~1b", "$defs": {"a/b": {"type": "integer"}}}, "1", '"a"'),
    ({"$ref": "#thing", "$defs": {"x": {"$anchor": "thing", "type": "integer"}}}, "1", '"a"'),
    ({"$ref": "#/anyOf/0", "anyOf": [{"type": "integer"}]}, "1", '"a"'),
    ({"type": "object", "properties": {"child": {"$ref": "#"}}}, '{"child": {"child": {}}}', '{"child": 1}'),
    ({"format": "email"}, '"not an address"', None),
    (True, "1", None),
])
def test_each_keyword(schema, good, bad):
    assert valid(good, schema)
    if bad is not None:
        assert not valid(bad, schema)


@pytest.mark.parametrize(("draft", "passes"), [
    ("http://json-schema.org/draft-04/schema#", True), ("http://json-schema.org/draft-07/schema#", True),
    ("https://json-schema.org/draft/2020-12/schema", False), (None, False), (7, False)])
def test_keywords_beside_a_ref_are_ignored_only_by_the_old_drafts(draft, passes):
    schema = {"$ref": "#/definitions/n", "definitions": {"n": {"type": "integer"}}, "minimum": 5}
    if draft is not None:
        schema["$schema"] = draft
    assert valid("1", schema) is passes
    assert not valid('"a"', schema)


def test_the_false_schema_passes_nothing_and_text_schemas_are_read():
    assert not valid("1", False)
    assert valid("1", '{"type": "integer"}')


@pytest.mark.parametrize("schema", [
    {"unevaluatedProperties": False}, {"$ref": "http://example.com/x"}, {"$ref": "#/nope"}, {"$ref": "#nope"},
    {"$ref": "#/a/9", "a": []}, {"$ref": 3}, {"type": "decimal"}, {"pattern": "\\p{L}"}, {"pattern": 3},
    {"patternProperties": {"(": {}}}, {"allOf": {}}, {"properties": []}, {"items": [1]}, {"not": 3},
    {"dependencies": {"a": 3}}, {"properties": {"a": {"$dynamicRef": "#x"}}}, {"patternProperties": 3},
    {"dependencies": 3}])
def test_a_schema_that_cannot_be_checked_is_indeterminate(schema):
    r = score_schema("{}", schema)
    assert not r.scored
    assert r.reason == "unsupported_schema"
    assert r.detail["why"]
    with pytest.raises(ScorerError):
        s7.validate({}, schema)


def test_a_huge_schema_is_indeterminate(monkeypatch):
    monkeypatch.setattr(s7, "MAX_STEPS", 3)
    assert score_schema("1", {"allOf": [{}, {}, {}, {}]}).reason == "unsupported_schema"


def test_a_keyword_with_a_value_of_the_wrong_shape_is_indeterminate():
    assert score_schema("1", {"minimum": "a"}).reason == "unsupported_schema"
    assert score_schema("1", {"multipleOf": 0}).reason == "unsupported_schema"
    with pytest.raises(ScorerError):
        s7.validate(1, {"minimum": "a"})


def test_runaway_recursion_is_indeterminate():
    loop = {"anyOf": [{"$ref": "#"}, {"$ref": "#"}]}
    assert score_schema("1", loop).reason == "schema_too_expensive"
    with pytest.raises(ScorerError):
        s7.validate(1, loop)


def test_unique_items_on_a_huge_list_is_bounded():
    reply = "[" + ",".join(str(i) for i in range(2000)) + "]"
    assert score_schema(reply, {"uniqueItems": True}).reason == "schema_too_expensive"


def test_a_pattern_is_not_run_over_a_huge_string():
    reply = '"' + "a" * (s7.MAX_PATTERN_INPUT + 1) + '"'
    assert score_schema(reply, {"pattern": "a"}).reason == "pattern_input_too_long"


def test_very_large_numbers():
    assert not valid("1" + "0" * 400, {"multipleOf": 0.5})
    assert valid("1" + "0" * 400, {"multipleOf": 5})


def test_cut_off_and_oversize_replies_are_indeterminate():
    assert score_schema('{"a": 1', FORM, truncated=True).reason == "truncated"
    assert score_schema(" " * 500_000, FORM).reason == "too_long"


@pytest.mark.parametrize(("args", "kw"), [
    ((3, {}), {}), (("1", 3), {}), (("1", "{"), {}), (("1", {}), {"truncated": 1})])
def test_a_caller_mistake_is_loud(args, kw):
    with pytest.raises(ScorerError):
        score_schema(*args, **kw)


def test_validate_names_what_failed():
    assert s7.validate({"name": "a", "age": 1}, FORM) is None
    assert s7.validate({"name": "a", "age": -1}, FORM) == "age: minimum"
    assert s7.validate({"name": "a"}, FORM) == "required age"


def test_the_aggregate_counts_and_says_when_it_cannot_be_quoted():
    good = score_schema('{"name": "a", "age": 1}', FORM)
    bad = score_schema("no", FORM)
    agg = aggregate_schema([good, bad])
    assert (agg["correct"], agg["scored"], agg["acc"], agg["not_json"]) == (1, 2, 0.5, 1)
    assert "not_quotable" not in agg
    cut = score_schema("{", FORM, truncated=True)
    assert "not_quotable" in aggregate_schema([good, cut])
    assert aggregate_schema([cut])["acc"] is None


def test_the_result_records_the_scorer():
    d = score_schema("1", {}).to_dict()
    assert (d["scorer"], d["scorer_version"]) == ("s7-json-schema", "1.0.0")
