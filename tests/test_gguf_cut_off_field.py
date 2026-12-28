# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A reply is cut off when the server says so under either name it has used.

Older llama.cpp builds send `stopped_limit`, and newer ones send `stop_type`, which is "limit" when the reply reached
its budget. The meaning of "cut off" is the same under both, so a reply is cut off if either says so, and a server that
names neither is refused rather than read as finished.
"""
import pytest

from senbonzakura.ggufrun import GgufRunError
from tests.test_gguf_generated_route import bare_runner


def _reply(monkeypatch, fields):
    runner = bare_runner(monkeypatch, lambda path, payload: {"content": "text", **fields})
    return runner.reply_detail("prompt")


@pytest.mark.parametrize(("fields", "cut"), [
    ({"stopped_limit": True}, True),          # old field only, cut off
    ({"stopped_limit": False}, False),       # old field only, finished
    ({"stop_type": "limit"}, True),          # new field only, cut off
    ({"stop_type": "eos"}, False),           # new field only, finished
    ({"stopped_limit": True, "stop_type": "limit"}, True),   # both agree: cut off
    ({"stopped_limit": False, "stop_type": "eos"}, False),   # both agree: finished
    ({"stopped_limit": False, "stop_type": "limit"}, True),  # they disagree: either says cut off
    ({"stopped_limit": True, "stop_type": "eos"}, True),
])
def test_a_reply_is_cut_off_if_either_field_says_so(monkeypatch, fields, cut):
    assert _reply(monkeypatch, fields) == ("text", cut)


@pytest.mark.parametrize("fields", [
    {},                                       # neither field
    {"stop": True, "truncated": False},       # other fields do not count
])
def test_a_server_that_names_neither_field_is_refused_and_nothing_is_scored(monkeypatch, fields):
    with pytest.raises(GgufRunError, match="did not say whether"):
        _reply(monkeypatch, fields)


@pytest.mark.parametrize("fields", [
    {"stopped_limit": "yes"},
    {"stopped_limit": 1},
])
def test_an_old_field_that_is_not_a_yes_or_no_is_refused(monkeypatch, fields):
    with pytest.raises(GgufRunError, match="not a yes or no"):
        _reply(monkeypatch, fields)


@pytest.mark.parametrize("fields", [
    {"stop_type": 3},
    {"stop_type": None, "stopped_limit": None},
])
def test_a_new_field_that_is_not_a_word_is_refused(monkeypatch, fields):
    with pytest.raises(GgufRunError, match="did not say whether"):
        _reply(monkeypatch, fields)
