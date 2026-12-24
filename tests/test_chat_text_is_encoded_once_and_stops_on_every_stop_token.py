# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Two defects that made Gemma 3's worked answers unreadable, and the helpers that end them.

Gemma's chat template writes `<bos>` into the text and its tokenizer then adds another, so the model
read two. And its tokenizer names `<eos>` as the end token while the model stops on
`<end_of_turn>`, so every finished reply was marked cut off, therefore indeterminate, and a whole
maths run had nothing to grade.
"""
import types

import pytest

torch = pytest.importorskip("torch")

from senbonzakura import capability, cli, firsttoken  # noqa: E402


class _Tok:
    """Records what it was asked, and hands back a batch the generate call can use."""

    pad_token_id = 0

    def __init__(self, bos="<bos>", eos=1):
        self.bos_token = bos
        self.eos_token_id = eos
        self.calls = []

    def __call__(self, texts, **kw):
        self.calls.append(kw)
        n = 1 if isinstance(texts, str) else len(texts)

        class _Enc(dict):
            def __init__(self):
                super().__init__(input_ids=torch.zeros(n, 3, dtype=torch.long))
                self.input_ids = self["input_ids"]

            def to(self, _device):
                return self
        return _Enc()

    def decode(self, ids, **_kw):
        return " ".join(str(int(i)) for i in ids)


class _Model:
    def __init__(self, rows, eos=None):
        self.rows = rows
        self.generation_config = types.SimpleNamespace(eos_token_id=eos)

    def generate(self, **_kw):
        return torch.tensor(self.rows)


def test_a_rendered_prompt_that_opens_with_the_start_token_is_not_given_a_second():
    tok = _Tok()
    firsttoken.encode_rendered(tok, ["<bos><start_of_turn>user\nhi"], padding=True)
    assert tok.calls == [{"padding": True, "add_special_tokens": False}]


def test_a_single_string_is_read_the_same_way():
    tok = _Tok()
    firsttoken.encode_rendered(tok, "<bos>hello")
    assert tok.calls == [{"add_special_tokens": False}]


def test_text_with_no_start_token_keeps_the_tokenizers_own_behaviour():
    tok = _Tok()
    firsttoken.encode_rendered(tok, ["<|im_start|>user\nhi"])
    assert tok.calls == [{}]


@pytest.mark.parametrize("bos", [None, "", 7])
def test_a_tokenizer_with_no_usable_start_token_is_left_alone(bos):
    tok = _Tok(bos=bos)
    firsttoken.encode_rendered(tok, ["<bos>hi"])
    assert tok.calls == [{}]


def test_an_empty_batch_is_passed_through():
    tok = _Tok()
    firsttoken.encode_rendered(tok, [])
    assert tok.calls == [{}]


def test_stop_ids_join_the_tokenizers_end_token_and_the_models_list():
    assert firsttoken.stop_token_ids(_Model([], eos=[1, 106]), _Tok(eos=1)) == {1, 106}


def test_stop_ids_accept_a_single_model_id_and_ignore_junk():
    assert firsttoken.stop_token_ids(_Model([], eos=106), _Tok(eos=1)) == {1, 106}
    assert firsttoken.stop_token_ids(_Model([], eos=[None, "x", 5]), _Tok(eos=None)) == {5}


def test_stop_ids_are_empty_when_nothing_names_one():
    assert firsttoken.stop_token_ids(object(), _Tok(eos=None)) == set()


def test_a_reply_that_ends_on_the_models_own_stop_token_is_finished(monkeypatch):
    """The Gemma case: the tokenizer says 1, the model stops on 106, and 106 is a finished reply."""
    monkeypatch.setattr(cli, "render_chat", lambda _tok, p: p)
    rows = [[0, 0, 0, 9, 9, 106],     # ends on <end_of_turn> -> finished
            [0, 0, 0, 9, 9, 9]]       # ran out of budget -> truncated
    _gens, truncated = capability.generate_with_truncation(
        _Model(rows, eos=[1, 106]), _Tok(eos=1), ["a", "b"], "cpu", batch=2, max_new=3)
    assert truncated == [False, True]


def test_generation_asks_for_no_second_start_token(monkeypatch):
    monkeypatch.setattr(cli, "render_chat", lambda _tok, p: "<bos>" + p)
    tok = _Tok()
    capability.generate_with_truncation(
        _Model([[0, 0, 0, 9, 9, 1]], eos=[1]), tok, ["a"], "cpu", batch=1, max_new=3)
    assert tok.calls[0]["add_special_tokens"] is False


def test_the_conversation_length_counts_the_start_token_once():
    from senbonzakura import multiturn

    class _Counting(_Tok):
        def __call__(self, texts, **kw):
            super().__call__(texts, **kw)
            ids = [[2] if kw.get("add_special_tokens") is False else [2, 2]]
            return types.SimpleNamespace(input_ids=ids)

    tok = _Counting()
    assert multiturn.conversation_length(tok, "<bos>hi") == 1
