# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The llama.cpp route for the letter and fidelity stages, against a fake llama-server with canned probabilities.

The fake has a 145 token vocabulary: ids 0 to 127 are ASCII characters, ids 128 to 143 are the letters " A" to " P",
and 144 is the start token "<s>". So the letters, the start token and the full distribution are all exact and
checkable by hand, and nothing here needs the pinned binary or a model.
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from senbonzakura import benchmarks, fidelity, gguf_import, gguf_io, ggufroute, ggufrun, metrics, modelload

torch = pytest.importorskip("torch")

BOS = 144
LETTER0 = 128
V = 145
LETTERS = benchmarks.LETTERS


def _softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]


class FakeRunner:
    """A llama-server stand-in. `strength` gives each letter a logit; `logits_fn` replaces the whole distribution.

    `hide` drops tokens from every answer, which is how a letter missing from the returned list is simulated, and
    the server clamps any n_probs to what it has, as the real one does. Probabilities are normalised over the whole
    vocabulary before anything is hidden, so a hidden token leaves the answer's mass below one.
    """

    model: ClassVar[dict] = {"lossless": True}

    def __init__(
        self,
        *args,
        strength=None,
        logits_fn=None,
        hide=(),
        adds_bos=True,
        template_opens=False,
        bos_key=True,
        props_not_a_dict=False,
        **kwargs,
    ):
        self.strength = dict(strength or {})
        self.logits_fn = logits_fn
        self.hide = set(hide)
        self.adds_bos = adds_bos
        self.template_opens = template_opens
        self.bos_key = bos_key
        self.props_not_a_dict = props_not_a_dict
        self.completions = []
        self.requests = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.closed = True
        return False

    def provenance(self):
        return {"runner": "llama.cpp server", "device": "cpu"}

    def tokenize(self, content, *, add_special):
        ids = []
        for piece in re.findall(r"<s>| [A-P]|.", content, flags=re.DOTALL):
            if piece == "<s>":
                ids.append(BOS)
            elif len(piece) == 2 and piece[0] == " ":
                ids.append(LETTER0 + LETTERS.index(piece[1]))
            else:
                ids.append(ord(piece))
        if add_special and self.adds_bos:
            ids = [BOS, *ids]
        return ids

    def rendered(self, prompt):
        return ("<s>" if self.template_opens else "") + f"<user>{prompt}</user>"

    def logits(self, prompt):
        if self.logits_fn is not None:
            return list(self.logits_fn(prompt))
        out = [0.0] * V
        for k, value in self.strength.items():
            out[LETTER0 + k] = value
        return out

    def request(self, path, payload):
        self.requests.append((path, payload))
        if path == "/props":
            if self.props_not_a_dict:
                return ["not", "a", "dict"]
            return {"bos_token": "<s>"} if self.bos_key else {"eos_token": "</s>"}
        if path != "/completion":
            raise AssertionError(f"the fake was asked for {path}")
        self.completions.append(payload)
        logits = self.logits(payload["prompt"])
        probs = _softmax(logits)
        ranked = sorted(range(V), key=lambda t: -logits[t])
        shown = [t for t in ranked if t not in self.hide][: payload["n_probs"]]
        entries = [{"id": t, "token": str(t), "logprob": math.log(probs[t])} for t in shown]
        return {"completion_probabilities": [{"top_logprobs": entries}]}


# ── the tokeniser adapter ───────────────────────────────────────────────────────────────────────


def test_the_adapter_forwards_the_add_special_switch_to_the_gguf_tokeniser():
    tok = ggufroute.GgufTokenizer(FakeRunner())
    assert tok("A", add_special_tokens=True)["input_ids"] == [BOS, ord("A")]
    assert tok("A", add_special_tokens=False)["input_ids"] == [ord("A")]


def test_the_start_token_and_its_id_come_from_the_server_props_once():
    runner = FakeRunner()
    tok = ggufroute.GgufTokenizer(runner)
    assert tok.bos_token == "<s>"
    assert tok.bos_token_id == BOS
    assert tok.bos_token == "<s>"
    assert sum(1 for path, _ in runner.requests if path == "/props") == 1


def test_a_server_that_names_no_start_token_is_refused_loudly():
    with pytest.raises(ggufroute.RouteError, match="no bos_token"):
        _ = ggufroute.GgufTokenizer(FakeRunner(bos_key=False)).bos_token


def test_props_that_are_not_an_object_are_refused_loudly():
    with pytest.raises(ggufroute.RouteError, match="no bos_token"):
        _ = ggufroute.GgufTokenizer(FakeRunner(props_not_a_dict=True)).bos_token


def test_an_empty_start_token_is_no_start_token():
    class NoBos(FakeRunner):
        def request(self, path, payload):
            if path == "/props":
                return {"bos_token": ""}
            return super().request(path, payload)

    tok = ggufroute.GgufTokenizer(NoBos())
    assert tok.bos_token is None
    assert tok.bos_token_id is None


def test_the_chat_template_rendering_is_the_servers_rendering_of_the_prompt():
    tok = ggufroute.GgufTokenizer(FakeRunner())
    assert (
        tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
        == "<user>hi</user>"
    )


# ── letter sets ─────────────────────────────────────────────────────────────────────────────────


def test_the_highest_allowed_letter_is_picked_and_letters_beyond_the_options_are_ignored():
    # E is the strongest letter but the question offers only four options, so it is not a choice at all.
    runner = FakeRunner(strength={0: 1.0, 1: 3.0, 2: 0.5, 3: 0.2, 4: 9.0})
    out = ggufroute.letter_picks(runner, ["Q?\nAnswer:"], [4], max_len=500)
    assert out["picks"] == [1]
    assert out["reasons"] == [None]
    assert out["escalated"] == 0


def test_a_letter_missing_from_the_top_n_is_read_again_with_the_whole_vocabulary():
    # With first_try 2, A and B are returned and C is not, so the item is read again at the full vocabulary,
    # where C is present and A is the most likely of the three.
    runner = FakeRunner(strength={0: 5.0, 1: 4.0, 2: 0.1})
    out = ggufroute.letter_picks(runner, ["Q?"], [3], max_len=500, first_try=2)
    assert out["picks"] == [0]
    assert out["escalated"] == 1
    assert [p["n_probs"] for p in runner.completions] == [2, ggufrun._vocabulary_ceiling(runner)]


def test_a_letter_missing_even_from_the_whole_vocabulary_leaves_the_item_unscored_with_a_reason():
    runner = FakeRunner(strength={0: 5.0, 1: 4.0, 2: 0.1}, hide={LETTER0 + 2})
    out = ggufroute.letter_picks(runner, ["Q?", "Q2?"], [3, 3], max_len=500, first_try=2)
    assert out["picks"] == [None, None]
    assert "C" in out["reasons"][0] and "whole vocabulary" in out["reasons"][0]
    counted = ggufroute.unscored_summary(out["reasons"])
    assert counted["count"] == 2
    assert list(counted["reasons"].values()) == [2]


def test_the_unscored_summary_of_a_clean_run_is_empty():
    assert ggufroute.unscored_summary([None, None]) == {"count": 0, "reasons": {}}


def test_the_start_token_rule_is_the_transformers_rule_applied_to_the_gguf():
    # The GGUF's tokeniser adds no start token, but its template opens with one, so the rule prepends it.
    runner = FakeRunner(adds_bos=False, template_opens=True, strength={0: 1.0})
    out = ggufroute.letter_picks(runner, ["A"], [2], max_len=500)
    assert out["token_ids"][0][0] == BOS
    assert out["token_ids"][0][1:] == [ord("A")]


def test_a_tokeniser_that_adds_its_start_token_keeps_exactly_one():
    runner = FakeRunner(adds_bos=True, strength={0: 1.0})
    out = ggufroute.letter_picks(runner, ["A"], [2], max_len=500)
    assert out["token_ids"][0] == [BOS, ord("A")]


def test_a_prompt_with_no_start_token_and_no_template_start_is_sent_as_it_is():
    runner = FakeRunner(adds_bos=False, template_opens=False, strength={0: 1.0})
    out = ggufroute.letter_picks(runner, ["A"], [2], max_len=500)
    assert out["token_ids"][0] == [ord("A")]


def test_a_prompt_longer_than_the_budget_keeps_its_last_tokens_as_the_transformers_path_does():
    runner = FakeRunner(strength={0: 1.0})
    out = ggufroute.letter_picks(runner, ["abcdefghij"], [2], max_len=4)
    assert len(out["token_ids"][0]) == 4
    assert out["token_ids"][0] == runner.tokenize("abcdefghij", add_special=True)[-4:]


def test_a_question_that_encodes_to_nothing_is_refused_as_the_transformers_path_refuses_it():
    runner = FakeRunner(adds_bos=False, template_opens=False, strength={0: 1.0})
    with pytest.raises(benchmarks.BenchmarkError, match="encoded to no tokens"):
        ggufroute.letter_picks(runner, [""], [2], max_len=500)


def test_a_letter_that_is_not_one_token_stops_the_route_as_it_stops_the_transformers_path():
    class TwoTokenLetters(FakeRunner):
        def tokenize(self, content, *, add_special):
            ids = super().tokenize(content, add_special=add_special)
            return [*ids, ord("z")] if content == " A" else ids

    with pytest.raises(benchmarks.BenchmarkError, match="not one token"):
        ggufroute.letter_picks(TwoTokenLetters(), ["A"], [2], max_len=500)


def test_a_long_run_reports_its_progress():
    runner = FakeRunner(strength={0: 1.0})
    said = []
    ggufroute.letter_picks(runner, ["Q?"] * 100, [2] * 100, max_len=500, log=said.append)
    assert said == ["  100 of 100 questions read"]


def test_a_completion_with_no_probabilities_is_refused_with_its_keys():
    class Bare(FakeRunner):
        def request(self, path, payload):
            if path == "/completion":
                return {"completion_probabilities": [{"content": "x"}]}
            return super().request(path, payload)

    with pytest.raises(ggufrun.GgufRunError, match="no token probabilities"):
        ggufroute.letter_picks(Bare(), ["Q?"], [2], max_len=500)


def test_entries_without_an_integer_id_are_skipped_rather_than_read():
    class Odd(FakeRunner):
        def request(self, path, payload):
            if path == "/completion":
                return {
                    "completion_probabilities": [
                        {"top_logprobs": [{"id": "x", "logprob": -1.0}, {"id": LETTER0, "logprob": -0.1}]}
                    ]
                }
            return super().request(path, payload)

    assert ggufroute._next_entries(Odd(), [1], 2) == [(LETTER0, -0.1)]


# ── agreement on the letter route ───────────────────────────────────────────────────────────────


def test_two_paths_that_pick_the_same_letters_are_comparable():
    gold = [0, 1, 2, 3] * 10
    picks = list(gold)
    finding = ggufroute.letter_agreement(picks, picks, gold, [True] * 40, lossless=True)
    assert finding["comparable"] is True
    assert finding["per_question_agreement"] == 1.0
    assert finding["tokenisations_differ"] == 0
    assert finding["transformers_accuracy"] == finding["gguf_accuracy"] == 1.0


def test_a_paired_difference_that_excludes_zero_refuses_the_comparison():
    gold = [0] * 40
    finding = ggufroute.letter_agreement(gold, [1] * 40, gold, [True] * 40, lossless=False)
    assert finding["comparable"] is False
    assert any("does not contain zero" in why for why in finding["why_not"])


def test_a_lossless_file_whose_picks_scatter_is_refused_and_a_quantised_one_is_not():
    # Both paths reach the same accuracy (half right each), but on every question the picks differ, which is a
    # disagreement a file with unchanged weights cannot explain by quantisation.
    gold = [0] * 40
    ref = [0] * 20 + [1] * 20
    gguf = [1] * 20 + [0] * 20
    lossless = ggufroute.letter_agreement(ref, gguf, gold, [True] * 40, lossless=True)
    assert lossless["comparable"] is False
    assert any("not running the same model" in why for why in lossless["why_not"])
    quantised = ggufroute.letter_agreement(ref, gguf, gold, [True] * 40, lossless=False)
    assert quantised["comparable"] is True


def test_the_lossless_floor_is_the_callers_to_set_and_the_default_is_the_ggufrun_bar():
    # Equal accuracy with 80% of the per question picks in agreement: below the 95% default, above a floor of 0.5.
    gold = [0] * 40
    ref = [0] * 20 + [1] * 20
    gguf = [1] * 4 + [0] * 16 + [0] * 4 + [1] * 16
    default = ggufroute.letter_agreement(ref, gguf, gold, [True] * 40, lossless=True)
    assert default["per_question_agreement"] == 0.8
    assert default["comparable"] is False
    relaxed = ggufroute.letter_agreement(ref, gguf, gold, [True] * 40, lossless=True, min_lossless_agreement=0.5)
    assert relaxed["comparable"] is True


def test_a_tokeniser_that_reads_the_text_differently_refuses_the_comparison_on_its_own_ground():
    gold = [0] * 40
    finding = ggufroute.letter_agreement(gold, gold, gold, [True] * 39 + [False], lossless=False)
    assert finding["comparable"] is False
    assert finding["tokenisations_differ"] == 1
    assert any("read 1 of 40 prompts differently (first at question 40)" in why for why in finding["why_not"])


def test_too_few_questions_scored_by_both_paths_cannot_say_whether_they_agree():
    finding = ggufroute.letter_agreement([0, None], [0, 0], [0, 0], [True, True], lossless=False)
    assert finding["n"] == 1
    assert finding["paired_difference"] is None
    assert finding["comparable"] is False
    assert any("below the" in why for why in finding["why_not"])


def test_no_question_scored_by_both_paths_gives_no_rates_at_all():
    finding = ggufroute.letter_agreement([None], [None], [0], [True], lossless=True)
    assert finding["n"] == 0
    assert finding["transformers_accuracy"] is None
    assert finding["per_question_agreement"] is None
    assert finding["comparable"] is False


def test_agreement_refuses_lists_of_different_lengths():
    with pytest.raises(ggufroute.RouteError, match="same number of questions"):
        ggufroute.letter_agreement([0], [0, 1], [0], [True], lossless=False)


# ── choosing the route ──────────────────────────────────────────────────────────────────────────


@pytest.fixture
def gguf_on_disk(monkeypatch, tmp_path):
    path = tmp_path / "toy-F16.gguf"
    path.write_bytes(b"GGUF" + b"\x00" * 16)
    monkeypatch.setattr(ggufroute, "gguf_path", lambda model, gguf_file=None, revision=None: path)
    return path


def test_a_safetensors_or_hub_model_is_measured_by_transformers_without_asking_the_gguf_anything(monkeypatch):
    monkeypatch.setattr(ggufroute, "gguf_path", lambda *a, **k: None)
    assert ggufroute.choose_route("org/model") == ("transformers", "not a GGUF, so transformers loads it", None)


def test_forcing_the_llama_route_on_a_model_that_is_not_a_gguf_is_refused(monkeypatch):
    monkeypatch.setattr(ggufroute, "gguf_path", lambda *a, **k: None)
    with pytest.raises(ggufroute.RouteError, match="this model is not one"):
        ggufroute.choose_route("org/model", requested="llamacpp")


def test_a_route_name_that_is_not_a_route_is_refused():
    with pytest.raises(ggufroute.RouteError, match="is not a route"):
        ggufroute.choose_route("org/model", requested="gpu")


def test_auto_picks_the_llama_route_when_transformers_cannot_load_the_design(monkeypatch, gguf_on_disk):
    monkeypatch.setattr(ggufroute, "_architecture", lambda path: ("lfm3", {}))
    monkeypatch.setattr(gguf_import, "supported", lambda architecture, metadata=None: False)
    route, reason, path = ggufroute.choose_route("x.gguf")
    assert route == ggufroute.ROUTE_LLAMACPP
    assert "transformers cannot load the lfm3 design" in reason
    assert path == gguf_on_disk


def test_auto_sends_a_gemma4_gguf_whose_layers_share_keys_to_the_llama_route(monkeypatch, gguf_on_disk):
    monkeypatch.setattr(ggufroute, "_architecture", lambda path: ("gemma4", {"gemma4.attention.shared_kv_layers": 18}))
    route, reason, path = ggufroute.choose_route("x.gguf")
    assert route == ggufroute.ROUTE_LLAMACPP
    assert "transformers cannot load the gemma4 design" in reason
    assert path == gguf_on_disk


def test_auto_keeps_transformers_for_a_gemma4_gguf_with_no_shared_layers(monkeypatch, gguf_on_disk):
    monkeypatch.setattr(ggufroute, "_architecture", lambda path: ("gemma4", {"gemma4.attention.shared_kv_layers": 0}))
    route, reason, _ = ggufroute.choose_route("x.gguf")
    assert route == ggufroute.ROUTE_TRANSFORMERS
    assert "transformers can load the gemma4 design" in reason


def test_auto_keeps_transformers_for_a_design_it_can_load(monkeypatch, gguf_on_disk):
    monkeypatch.setattr(ggufroute, "_architecture", lambda path: ("llama", {}))
    monkeypatch.setattr(gguf_import, "supported", lambda architecture, metadata=None: True)
    route, reason, _ = ggufroute.choose_route("x.gguf")
    assert route == ggufroute.ROUTE_TRANSFORMERS
    assert "transformers can load the llama design" in reason


def test_a_header_that_cannot_be_read_goes_to_transformers_which_reports_its_own_reason(monkeypatch, gguf_on_disk):
    def unreadable(path):
        raise gguf_io.GGUFError("not a header")

    monkeypatch.setattr(gguf_io, "read_header", unreadable)
    route, reason, _ = ggufroute.choose_route("x.gguf")
    assert route == ggufroute.ROUTE_TRANSFORMERS
    assert "reports its own reason" in reason


def test_a_forced_route_is_taken_as_asked_and_recorded_as_forced(gguf_on_disk):
    assert ggufroute.choose_route("x.gguf", requested="llamacpp") == (
        "llamacpp",
        "forced by --route llamacpp",
        gguf_on_disk,
    )
    assert ggufroute.choose_route("x.gguf", requested="transformers") == (
        "transformers",
        "forced by --route transformers",
        None,
    )


def test_a_forced_transformers_route_never_looks_the_reference_up(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the reference was looked up for a route that needs no path")

    monkeypatch.setattr(ggufroute, "gguf_path", refuse)
    assert ggufroute.choose_route("org/quant", "x.gguf", requested="transformers")[:2] == (
        "transformers",
        "forced by --route transformers",
    )


def test_gguf_path_finds_a_file_a_directory_or_a_hub_file(tmp_path, monkeypatch):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"GGUF" + b"\x00" * 8)
    assert ggufroute.gguf_path(str(f)) == f
    assert ggufroute.gguf_path(None) is None
    assert ggufroute.gguf_path(str(tmp_path / "missing.gguf")) is None

    calls = []

    def fake_download(repo, name, **kw):
        calls.append((repo, name, kw))
        return str(f)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    assert ggufroute.gguf_path("org/repo", "m.gguf", revision="abc") == f
    assert calls == [("org/repo", "m.gguf", {"revision": "abc"})]
    ggufroute.gguf_path("org/repo", "m.gguf")
    assert calls[-1] == ("org/repo", "m.gguf", {})


def test_gguf_path_refuses_a_folder_with_two_files_as_the_loader_does(tmp_path):
    for name in ("a-Q4.gguf", "a-Q8.gguf"):
        (tmp_path / name).write_bytes(b"GGUF" + b"\x00" * 8)
    with pytest.raises(ggufroute.RouteError, match="holds 2 GGUF files"):
        ggufroute.gguf_path(str(tmp_path))


def test_the_architecture_of_an_unreadable_file_is_unknown_not_guessed(tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"not a gguf")
    assert ggufroute._architecture(bad) == (None, None)


def test_the_architecture_of_a_readable_file_comes_from_its_header(monkeypatch, tmp_path):
    monkeypatch.setattr(gguf_io, "read_header", lambda path: {"architecture": "lfm3", "metadata": {"x": 1}})
    assert ggufroute._architecture(tmp_path / "x.gguf") == ("lfm3", {"x": 1})


# ── fidelity, full distribution ─────────────────────────────────────────────────────────────────


def _gguf_logits(prompt):
    gen = torch.Generator().manual_seed(7 * len(prompt) + sum(prompt))
    return torch.randn(V, generator=gen).tolist()


def _base_logits(prefix):
    gen = torch.Generator().manual_seed(13 * len(prefix) + 3 * sum(prefix) + 1)
    return torch.randn(V, generator=gen)


class FakeBase:
    """A transformers stand-in: its logits at each position come from the prefix up to that position."""

    def __call__(self, input_ids):
        ids = input_ids[0].tolist()
        rows = torch.stack([_base_logits(ids[: t + 1]) for t in range(len(ids))])
        return SimpleNamespace(logits=rows[None])


def _expected_full(window):
    kl = top1 = 0
    for t in range(len(window) - 1):
        p = torch.softmax(_base_logits(window[: t + 1]), dim=-1)
        q = torch.log_softmax(torch.tensor(_gguf_logits(window[: t + 1])), dim=-1)
        kl += float((p * (p.log() - q)).sum())
        top1 += int(int(p.argmax()) == int(q.argmax()))
    return kl, top1


def test_the_full_route_reads_the_whole_distribution_and_its_kl_matches_the_hand_computed_one():
    window = [3, 65, 66, 67, 68]
    runner = FakeRunner(logits_fn=_gguf_logits)
    stats = ggufroute.fidelity_stats(FakeBase(), [window], runner, device="cpu", top_k=0)
    kl, top1 = _expected_full(window)
    assert stats[0]["kl"] == pytest.approx(kl, rel=1e-4, abs=1e-5)
    assert stats[0]["top1"] == top1
    assert stats[0]["n"] == len(window) - 1
    assert all(c["n_probs"] == ggufrun._vocabulary_ceiling(runner) for c in runner.completions)
    assert all(c["cache_prompt"] is True for c in runner.completions)


def test_the_full_route_refuses_a_distribution_that_is_not_the_base_models_support():
    runner = FakeRunner(logits_fn=_gguf_logits, hide={5})
    with pytest.raises(ggufroute.RouteError, match="do not share a support"):
        ggufroute.fidelity_stats(FakeBase(), [[3, 65, 66]], runner, device="cpu", top_k=0)


def test_the_full_route_refuses_a_raw_sum_beyond_the_bound_even_when_the_count_is_right():
    # Right count, wrong mass: every entry is present, but the probabilities are scaled to about 0.61.
    class Scaled(FakeRunner):
        def request(self, path, payload):
            out = super().request(path, payload)
            if path == "/completion":
                for row in out["completion_probabilities"][0]["top_logprobs"]:
                    row["logprob"] -= 0.5
            return out

    with pytest.raises(ggufroute.RouteError, match="further from one"):
        ggufroute.fidelity_stats(FakeBase(), [[3, 65, 66]], Scaled(logits_fn=_gguf_logits), device="cpu", top_k=0)


class Shifted(FakeRunner):
    """A server whose every log probability is moved by `shift`, so its raw sum is exp(shift) times the true one."""

    def __init__(self, *args, shift=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.shift = shift

    def request(self, path, payload):
        out = super().request(path, payload)
        if path == "/completion":
            for row in out["completion_probabilities"][0]["top_logprobs"]:
                row["logprob"] += self.shift
        return out


def test_an_overshoot_is_renormalised_so_the_full_kl_is_the_one_the_true_distribution_gives():
    window = [3, 65, 66, 67, 68]
    exact = ggufroute.fidelity_stats(FakeBase(), [window], FakeRunner(logits_fn=_gguf_logits), device="cpu", top_k=0)
    over = Shifted(logits_fn=_gguf_logits, shift=math.log(1.0005))
    shifted = ggufroute.fidelity_stats(FakeBase(), [window], over, device="cpu", top_k=0)
    assert shifted[0]["kl"] == pytest.approx(exact[0]["kl"], rel=1e-9, abs=1e-12)
    assert shifted[0]["top1"] == exact[0]["top1"]
    assert shifted[0]["raw_sums"] == pytest.approx([1.0005] * (len(window) - 1), abs=1e-9)


def test_a_top_k_tail_that_the_raw_overshoot_would_drive_negative_stays_positive_after_renormalisation():
    # Token 5 holds all but about 1e-9 of the mass, so the raw top 1 sum overshoots one and `1 - sum` is negative.
    def peaked(prompt):
        logits = [0.0] * V
        logits[5] = 25.0
        return logits

    window = [3, 65, 66, 67]
    raw = Shifted(logits_fn=peaked, shift=math.log(1.0005))
    probe = {"prompt": [3], "n_predict": 1, "temperature": 0.0, "top_k": 1, "seed": 0, "cache_prompt": False,
             "samplers": ["temperature"], "n_probs": 1}
    raw_top1 = math.exp(raw.request("/completion", probe)["completion_probabilities"][0]["top_logprobs"][0]["logprob"])
    assert 1.0 - raw_top1 < 0.0  # the raw sum would give a negative tail

    stats = ggufroute.fidelity_stats(FakeBase(), [window], Shifted(logits_fn=peaked, shift=math.log(1.0005)),
                                     device="cpu", top_k=1)
    assert math.isfinite(stats[0]["kl"])
    assert stats[0]["raw_sums"] == pytest.approx([1.0005] * (len(window) - 1), abs=1e-9)


def test_a_top_k_window_refuses_a_raw_sum_beyond_the_bound():
    over = Shifted(logits_fn=_gguf_logits, shift=math.log(1.02))
    with pytest.raises(ggufroute.RouteError, match="further from one"):
        ggufroute.fidelity_stats(FakeBase(), [[3, 65, 66]], over, device="cpu", top_k=3)


def test_the_renormalisation_accepts_a_raw_sum_inside_the_bound_and_refuses_one_past_it():
    inside = [(0, math.log(1.0 + 0.99 * ggufroute.RAW_SUM_BOUND))]
    renorm, raw = ggufroute._renormalised(inside, where="a test position")
    assert raw == pytest.approx(1.0 + 0.99 * ggufroute.RAW_SUM_BOUND)
    assert math.fsum(math.exp(lp) for _, lp in renorm) == pytest.approx(1.0, abs=1e-15)
    past = [(0, math.log(1.0 + 2 * ggufroute.RAW_SUM_BOUND))]
    with pytest.raises(ggufroute.RouteError, match="further from one"):
        ggufroute._renormalised(past, where="a test position")


def test_a_non_finite_raw_sum_is_refused_with_its_position():
    with pytest.raises(ggufroute.RouteError, match="position 7"):
        ggufroute._renormalised([(0, float("nan"))], where="position 7 of window 2 of 35")


def test_the_raw_sum_record_gives_the_range_and_the_bound_and_refuses_an_empty_run():
    record = ggufroute.raw_sum_record([{"raw_sums": [1.0001, 0.9999]}, {"raw_sums": [1.0005]}])
    assert record == {"renormalised": True, "raw_sum_bound": ggufroute.RAW_SUM_BOUND, "raw_sum_min": 0.9999,
                      "raw_sum_max": 1.0005, "raw_sum_positions": 3}
    with pytest.raises(ggufroute.RouteError, match="no position reported a raw probability sum"):
        ggufroute.raw_sum_record([{"kl": 0.0}])


def test_both_labels_say_the_probabilities_were_renormalised():
    assert "renormalised by their own raw sum" in ggufroute.fidelity_label(0)
    assert "renormalised by their own raw sum" in ggufroute.fidelity_label(40)
    assert "k=40" in ggufroute.fidelity_label(40)


def test_the_full_route_reports_its_progress_per_window():
    said = []
    ggufroute.fidelity_stats(
        FakeBase(),
        [[3, 65, 66], [3, 67, 68]],
        FakeRunner(logits_fn=_gguf_logits),
        device="cpu",
        top_k=0,
        log=said.append,
    )
    assert said == ["  1 of 2 windows", "  2 of 2 windows"]


# ── fidelity, top k ─────────────────────────────────────────────────────────────────────────────


def test_the_top_k_route_asks_for_k_tokens_and_reports_a_kl_over_them_only():
    window = [3, 65, 66, 67]
    runner = FakeRunner(logits_fn=_gguf_logits)
    stats = ggufroute.fidelity_stats(FakeBase(), [window], runner, device="cpu", top_k=3)
    # The whole distribution is requested, because the raw sum that the renormalisation divides by lives only there.
    assert all(c["n_probs"] == ggufrun._vocabulary_ceiling(runner) for c in runner.completions)
    kl = top1 = 0.0
    for t in range(len(window) - 1):
        lp = torch.log_softmax(_base_logits(window[: t + 1]), dim=-1)
        logits = _gguf_logits(window[: t + 1])
        top3 = sorted(range(V), key=lambda i: -logits[i])[:3]
        q = torch.log_softmax(torch.tensor(logits), dim=-1)
        p_top = sum(float(lp[i].exp()) for i in top3)
        q_top = sum(float(q[i].exp()) for i in top3)
        kl += sum(float(lp[i].exp() * (lp[i] - q[i])) for i in top3)
        p_tail, q_tail = 1.0 - p_top, 1.0 - q_top
        if p_tail > 0:
            kl += p_tail * (math.log(p_tail) - math.log(q_tail))
        top1 += int(int(lp.argmax()) == top3[0])
    assert stats[0]["kl"] == pytest.approx(kl, rel=1e-4, abs=1e-5)
    assert stats[0]["top1"] == top1
    assert 0.0 < stats[0]["kept_mass"] <= 1.0


def test_a_top_k_row_count_that_does_not_match_the_window_is_refused():
    base_logits = torch.zeros((4, V))
    with pytest.raises(ggufroute.RouteError, match="GGUF positions"):
        ggufroute.topk_window_stats(base_logits, [[(1, -1.0)]], [1, 2, 3, 4])


def test_a_top_k_summary_has_intervals_over_windows_and_none_for_a_single_window():
    one = ggufroute.summarise_topk([{"kl": 2.0, "top1": 3, "n": 4, "kept_mass": 0.5}])
    assert one["kld"] == 0.5
    assert one["top1"] == 0.75
    assert one["kld_ci95"] is None
    assert one["top1_ci95"] is None
    many = [{"kl": 1.0 + i, "top1": i % 2, "n": 4, "kept_mass": 0.9} for i in range(5)]
    summed = ggufroute.summarise_topk(many, seed=1, resamples=50)
    assert summed["windows"] == 5
    assert summed["tokens"] == 20
    assert len(summed["kld_ci95"]) == 2 and summed["kld_ci95"][0] <= summed["kld_ci95"][1]
    assert summed["kept_mass"] == pytest.approx(0.9)


def test_a_top_k_summary_of_nothing_is_refused():
    with pytest.raises(ggufroute.RouteError, match="no windows"):
        ggufroute.summarise_topk([])


def test_the_labels_say_which_quantity_was_measured():
    assert ggufroute.fidelity_label(0) == ggufroute.FIDELITY_LABEL_FULL
    assert ggufroute.FIDELITY_LABEL_FULL.startswith("full KL")
    label = ggufroute.fidelity_label(40)
    assert label.startswith("top k fidelity (k=40, tail bucketed)")
    assert "grouped as one tail bucket" in label
    assert "not the full KL" in label


def test_a_tail_bucketed_kl_matches_a_hand_computed_three_token_case():
    base = torch.log(torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64))
    # The GGUF returns its two most likely tokens, 0.4 each, and its tail holds the other 0.2.
    entries = [(0, math.log(0.4)), (1, math.log(0.4))]
    expected = 0.5 * math.log(0.5 / 0.4) + 0.3 * math.log(0.3 / 0.4) + 0.2 * math.log(0.2 / 0.2)
    assert ggufroute._tail_bucketed_kl(base, entries) == pytest.approx(expected, abs=1e-12)
    assert expected == pytest.approx(0.0252672, abs=1e-6)


def test_a_tail_bucketed_kl_is_zero_when_the_two_sides_agree():
    base = torch.log(torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64))
    entries = [(0, math.log(0.5)), (1, math.log(0.3))]
    assert ggufroute._tail_bucketed_kl(base, entries) == pytest.approx(0.0, abs=1e-12)


def test_a_tail_bucketed_kl_is_never_negative_for_any_distributions():
    gen = torch.Generator().manual_seed(7)
    for _ in range(300):
        size = int(torch.randint(3, 40, (1,), generator=gen))
        base = torch.log_softmax(torch.randn(size, generator=gen, dtype=torch.float64) * 3, dim=-1)
        gguf = torch.log_softmax(torch.randn(size, generator=gen, dtype=torch.float64) * 3, dim=-1)
        k = int(torch.randint(1, size, (1,), generator=gen))
        top = torch.topk(gguf, k)
        entries = [(int(i), float(v)) for v, i in zip(top.values, top.indices, strict=False)]
        assert ggufroute._tail_bucketed_kl(base, entries) >= 0.0


def test_a_tail_bucketed_kl_covering_every_token_takes_no_tail_term():
    base = torch.log(torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64))
    entries = [(0, math.log(0.4)), (1, math.log(0.4)), (2, math.log(0.2))]
    expected = 0.5 * math.log(0.5 / 0.4) + 0.3 * math.log(0.3 / 0.4) + 0.2 * math.log(0.2 / 0.2)
    assert ggufroute._tail_bucketed_kl(base, entries) == pytest.approx(expected, abs=1e-12)


def test_gguf_probabilities_that_sum_past_one_are_refused_before_a_kl_is_taken():
    base = torch.log(torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64))
    entries = [(0, math.log(0.8)), (1, math.log(0.8))]
    with pytest.raises(ggufroute.RouteError, match="more than one"):
        ggufroute._tail_bucketed_kl(base, entries)


def test_a_gguf_with_no_tail_mass_where_the_base_has_some_is_refused_rather_than_taking_an_infinite_kl():
    base = torch.log(torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64))
    entries = [(0, math.log(0.5)), (1, math.log(0.5))]
    with pytest.raises(ggufroute.RouteError, match="no finite KL"):
        ggufroute._tail_bucketed_kl(base, entries)


def test_an_empty_position_says_where_it_was_and_what_the_reply_held_without_its_text():
    class Empty(FakeRunner):
        def request(self, path, payload):
            if path == "/completion":
                return {
                    "completion_probabilities": [],
                    "stop_type": "eos",
                    "tokens_predicted": 0,
                    "content": "",
                    "stopped_limit": False,
                }
            return super().request(path, payload)

    with pytest.raises(ggufrun.GgufRunError) as caught:
        ggufroute.fidelity_stats(FakeBase(), [[3, 65, 66]], Empty(), device="cpu", top_k=0)
    msg = str(caught.value)
    assert "position 1 of window 1 of 1, which is 3 tokens" in msg
    assert "stop type is 'eos'" in msg and "predicted 0 tokens" in msg
    assert "['completion_probabilities', 'content', 'stop_type', 'stopped_limit', 'tokens_predicted']" in msg
    assert "were asked for" in msg and "The prefix is 1 tokens" in msg
    assert ggufroute.prefix_hash([3]) in msg
    assert "[3" not in msg and "3,65" not in msg


def test_a_one_token_reply_with_a_held_back_piece_is_read_from_its_two_token_reply():
    asked = []

    class HeldBack(FakeRunner):
        def request(self, path, payload):
            if path == "/completion":
                asked.append(payload["n_predict"])
                if payload["n_predict"] == 1:
                    return {"completion_probabilities": [], "stop_type": "limit", "tokens_predicted": 1}
                return {"completion_probabilities": [{"top_logprobs": [{"id": LETTER0, "logprob": -0.2}]}]}
            return super().request(path, payload)

    assert ggufroute._next_entries(HeldBack(), [1], 2) == [(LETTER0, -0.2)]
    assert asked == [1, 2]


def test_a_position_with_probabilities_in_its_one_token_reply_is_asked_once():
    asked = []

    class Plain(FakeRunner):
        def request(self, path, payload):
            if path == "/completion":
                asked.append(payload["n_predict"])
                return {"completion_probabilities": [{"top_logprobs": [{"id": LETTER0, "logprob": -0.1}]}]}
            return super().request(path, payload)

    assert ggufroute._next_entries(Plain(), [1], 2) == [(LETTER0, -0.1)]
    assert asked == [1]


def test_a_range_run_numbers_its_windows_as_they_sit_in_the_whole_text():
    class Empty(FakeRunner):
        def request(self, path, payload):
            if path == "/completion":
                return {"completion_probabilities": [], "stop_type": "limit", "tokens_predicted": 1}
            return super().request(path, payload)

    said = []
    with pytest.raises(ggufrun.GgufRunError, match="position 1 of window 7 of 35"):
        ggufroute.fidelity_stats(FakeBase(), [[3, 65, 66]], Empty(), device="cpu", top_k=0, first=7, total=35)
    ggufroute.fidelity_stats(FakeBase(), [[3, 65, 66]], FakeRunner(), device="cpu", top_k=0, first=7, total=35,
                             log=said.append)
    assert said == ["  7 of 35 windows"]


def test_the_prefix_hash_is_short_stable_and_tells_prefixes_apart():
    assert len(ggufroute.prefix_hash([1, 2])) == 16
    assert ggufroute.prefix_hash([1, 2]) == ggufroute.prefix_hash([1, 2])
    assert ggufroute.prefix_hash([1, 2]) != ggufroute.prefix_hash([2, 1])


def test_a_letter_read_with_no_probabilities_names_a_prompt_not_a_window():
    class Bare(FakeRunner):
        def request(self, path, payload):
            if path == "/completion":
                return {"completion_probabilities": [{"content": "x"}]}
            return super().request(path, payload)

    with pytest.raises(ggufrun.GgufRunError, match="for a prompt"):
        ggufroute._next_entries(Bare(), [1], 2)


def test_the_window_rows_refuse_a_gguf_that_gives_no_probabilities_for_a_position():
    class Empty(FakeRunner):
        def request(self, path, payload):
            if path == "/completion":
                return {"completion_probabilities": []}
            return super().request(path, payload)

    with pytest.raises(ggufrun.GgufRunError, match="no token probabilities"):
        ggufroute.fidelity_stats(FakeBase(), [[3, 65, 66]], Empty(), device="cpu", top_k=0)


# ── the runner's own additions ──────────────────────────────────────────────────────────────────


class _Resp:
    def __init__(self, raw):
        self._raw = raw

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _bare_runner():
    runner = object.__new__(ggufrun.GgufRunner)
    runner._proc = object()
    runner._port = 9
    runner.request_timeout = 1.0
    runner.log = lambda *_: None
    return runner


def test_a_get_request_carries_no_body_and_a_post_carries_the_payload(monkeypatch):
    seen = []

    def urlopen(req, timeout=None):
        seen.append((req.get_method(), req.data))
        return _Resp(b'{"ok": true}')

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    runner = _bare_runner()
    assert runner.request("/props", None) == {"ok": True}
    assert seen[-1] == ("GET", None)
    runner.request("/tokenize", {"content": "x"})
    assert seen[-1][0] == "POST" and json.loads(seen[-1][1]) == {"content": "x"}


def test_tokenize_returns_the_servers_ids_and_refuses_anything_else(monkeypatch):
    answers = [b'{"tokens": [5, 6]}', b'{"tokens": ["a"]}', b'{"other": 1}']

    def urlopen(req, timeout=None):
        return _Resp(answers.pop(0))

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    runner = _bare_runner()
    assert runner.tokenize("ab", add_special=False) == [5, 6]
    with pytest.raises(ggufrun.GgufRunError, match="no token ids"):
        runner.tokenize("ab", add_special=True)
    with pytest.raises(ggufrun.GgufRunError, match="no token ids"):
        runner.tokenize("ab", add_special=True)


# ── the commands ────────────────────────────────────────────────────────────────────────────────


def _items(path, n=3):
    rows = [
        {
            "id": f"q{i}",
            "prompt": f"Question {i}?",
            "choices": ["a", "b", "c", "d"],
            "answer": i % 4,
            "meta": {"subject": "toys"},
        }
        for i in range(n)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _suite_args(tmp_path, *extra):
    return benchmarks.build_parser().parse_args(
        ["run", "mmlu", "--model", str(tmp_path / "toy.gguf"), "--out", str(tmp_path / "r.json"), *extra]
    )


@pytest.fixture
def suite_on_llamacpp(monkeypatch, tmp_path):
    items = _items(tmp_path / "items.jsonl")
    record = {"id": "mmlu", "name": "mmlu", "kind": "mc", "revision": "r1", "tells_you": "x"}
    monkeypatch.setattr(benchmarks, "fetch_set", lambda name, base, **kw: (record, items))
    gguf = tmp_path / "toy.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 8)
    monkeypatch.setattr(ggufroute, "gguf_path", lambda model, gguf_file=None, revision=None: gguf)
    monkeypatch.setattr(ggufroute, "_architecture", lambda path: ("lfm3", {}))
    monkeypatch.setattr(gguf_import, "supported", lambda architecture, metadata=None: False)
    made = []

    def factory(*args, **kwargs):
        runner = FakeRunner(*args, strength={0: 9.0}, **kwargs)
        made.append(runner)
        return runner

    monkeypatch.setattr(ggufrun, "GgufRunner", factory)
    return SimpleNamespace(items=items, made=made, gguf=gguf, record=record)


def test_a_letter_set_on_a_gguf_transformers_cannot_load_runs_on_the_llama_route_by_itself(suite_on_llamacpp, tmp_path):
    a = _suite_args(tmp_path)
    result = benchmarks.run_set("mmlu", a, log=lambda *_: None)
    assert result["route"] == "llama.cpp"
    assert "transformers cannot load the lfm3 design" in result["route_reason"]
    assert result["method"] == "letter"
    # Every item's pick is the letter the fake favours, so the accuracy is the share of golds that are A.
    expected = sum(1 for i in range(3) if i % 4 == 0)
    assert result["acc"]["correct"] == expected
    assert result["acc"]["n"] == 3
    assert result["unscored"] == {"count": 0, "reasons": {}}
    assert result["agreement"]["measured"] is False
    assert result["runner"]["runner"] == "llama.cpp server"


def test_forcing_the_transformers_route_on_that_gguf_is_taken_as_asked(suite_on_llamacpp, tmp_path, monkeypatch):
    seen = {}

    def loader(a):
        seen["loaded"] = a.model
        raise benchmarks.BenchmarkError("transformers refused this GGUF, as it should")

    a = _suite_args(tmp_path, "--route", "transformers")
    with pytest.raises(benchmarks.BenchmarkError, match="refused this GGUF"):
        benchmarks.run_set("mmlu", a, log=lambda *_: None, model_loader=loader)
    assert seen["loaded"] == str(tmp_path / "toy.gguf")


def test_a_likelihood_set_is_refused_on_the_llama_route_with_the_reason(suite_on_llamacpp, tmp_path):
    suite_on_llamacpp.record["id"] = "hellaswag"
    suite_on_llamacpp.record["kind"] = "likelihood"
    with pytest.raises(benchmarks.BenchmarkError, match="scores letter sets only"):
        benchmarks.run_set("mmlu", _suite_args(tmp_path), log=lambda *_: None)


def test_a_runner_that_will_not_start_is_reported_as_the_suites_error_not_a_traceback(
    suite_on_llamacpp, tmp_path, monkeypatch
):
    def will_not_start(*args, **kwargs):
        raise ggufrun.GgufRunError("llama-server would not start: no such file")

    monkeypatch.setattr(ggufrun, "GgufRunner", will_not_start)
    with pytest.raises(benchmarks.BenchmarkError, match="would not start"):
        benchmarks.run_set("mmlu", _suite_args(tmp_path), log=lambda *_: None)


def test_a_gguf_without_a_start_token_is_reported_as_the_suites_error(suite_on_llamacpp, tmp_path, monkeypatch):
    class NoStart(FakeRunner):
        def request(self, path, payload):
            if path == "/props":
                return {"eos_token": "</s>"}
            return super().request(path, payload)

    monkeypatch.setattr(ggufrun, "GgufRunner", lambda *a, **k: NoStart())
    with pytest.raises(benchmarks.BenchmarkError, match="no bos_token"):
        benchmarks.run_set("mmlu", _suite_args(tmp_path), log=lambda *_: None)


def test_a_forced_route_that_cannot_apply_is_the_suites_error_not_a_traceback(tmp_path, monkeypatch):
    monkeypatch.setattr(ggufroute, "gguf_path", lambda *a, **k: None)
    record = {"id": "mmlu", "name": "mmlu", "kind": "mc", "revision": "r1"}
    monkeypatch.setattr(benchmarks, "fetch_set", lambda name, base, **kw: (record, _items(tmp_path / "i.jsonl")))
    with pytest.raises(benchmarks.BenchmarkError, match="this model is not one"):
        benchmarks.run_set("mmlu", _suite_args(tmp_path, "--route", "llamacpp"), log=lambda *_: None)


def test_quantisation_flags_are_refused_on_the_llama_route(suite_on_llamacpp, tmp_path):
    with pytest.raises(benchmarks.BenchmarkError, match="need transformers"):
        benchmarks.run_set("mmlu", _suite_args(tmp_path, "--load-in-4bit"), log=lambda *_: None)


def test_a_set_with_no_answer_index_is_refused_on_the_llama_route(suite_on_llamacpp, tmp_path):
    rows = [json.loads(line) for line in suite_on_llamacpp.items.read_text().splitlines()]
    rows[0]["answer"] = "A"
    suite_on_llamacpp.items.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(benchmarks.BenchmarkError, match="no answer index"):
        benchmarks.run_set("mmlu", _suite_args(tmp_path), log=lambda *_: None)


def test_nothing_scored_on_the_llama_route_is_a_refusal_not_a_zero(suite_on_llamacpp, tmp_path, monkeypatch):
    monkeypatch.setattr(
        ggufroute,
        "letter_picks",
        lambda runner, prompts, counts, **kw: {
            "picks": [None] * len(prompts),
            "reasons": ["gone"] * len(prompts),
            "token_ids": [[1]] * len(prompts),
            "escalated": 0,
        },
    )
    with pytest.raises(benchmarks.BenchmarkError, match="nothing could be scored"):
        benchmarks.run_set("mmlu", _suite_args(tmp_path), log=lambda *_: None)


def test_the_agreement_control_scores_the_reference_on_the_same_questions(suite_on_llamacpp, tmp_path, monkeypatch):
    # The reference is the safetensors release through transformers. Its letter picks are the GGUF's, so the two
    # agree; its tokeniser is the GGUF's adapter, so the rendering check finds the same ids.
    reference_tok = ggufroute.GgufTokenizer(FakeRunner(strength={0: 9.0}))
    loaded = []

    def load(args):
        loaded.append(args.model)
        return None, reference_tok

    monkeypatch.setattr(benchmarks, "_load", load)
    monkeypatch.setattr(
        benchmarks, "letter_choices", lambda model, tok, prompts, counts, device, **kw: [0] * len(prompts)
    )
    a = _suite_args(tmp_path, "--agree-with", "org/reference")
    result = benchmarks.run_set("mmlu", a, log=lambda *_: None)
    assert loaded == ["org/reference"]
    assert result["agreement"]["against"] == "org/reference"
    assert result["agreement"]["tokenisations_differ"] == 0
    assert result["agreement"]["n"] == 3


def test_the_agreement_control_names_a_tokenisation_that_differs(suite_on_llamacpp, tmp_path, monkeypatch):
    other = FakeRunner(strength={0: 9.0}, adds_bos=False)
    monkeypatch.setattr(benchmarks, "_load", lambda args: (None, ggufroute.GgufTokenizer(other)))
    monkeypatch.setattr(
        benchmarks, "letter_choices", lambda model, tok, prompts, counts, device, **kw: [0] * len(prompts)
    )
    result = benchmarks.run_set("mmlu", _suite_args(tmp_path, "--agree-with", "org/reference"), log=lambda *_: None)
    assert result["agreement"]["comparable"] is False
    assert result["agreement"]["tokenisations_differ"] == 3


def test_agree_with_on_a_transformers_run_is_refused_because_there_is_no_gguf_to_check(tmp_path, monkeypatch):
    record = {"id": "mmlu", "name": "mmlu", "kind": "mc", "revision": "r1"}
    monkeypatch.setattr(benchmarks, "fetch_set", lambda name, base, **kw: (record, _items(tmp_path / "i.jsonl")))
    monkeypatch.setattr(ggufroute, "gguf_path", lambda *a, **k: None)
    with pytest.raises(benchmarks.BenchmarkError, match="there is no GGUF figure"):
        benchmarks.run_set(
            "mmlu",
            _suite_args(tmp_path, "--agree-with", "org/reference"),
            log=lambda *_: None,
            model_loader=lambda a: (None, None),
        )


def test_the_route_lines_say_what_ran_and_what_could_not_be_scored(capsys):
    result = {
        "route": "llama.cpp",
        "route_reason": "because",
        "unscored": {"count": 2, "reasons": {"gone": 2}},
        "agreement": {"measured": False, "why": "not run"},
    }
    benchmarks._print_route(result)
    out = capsys.readouterr().out
    assert "route: llama.cpp, because because" in out
    assert "unscored: 2 questions" in out and "2 of them: gone" in out
    assert "AGREEMENT NOT MEASURED: not run" in out


def test_the_route_lines_report_a_comparable_and_an_incomparable_agreement(capsys):
    base = {"route": "llama.cpp", "route_reason": "r", "unscored": {"count": 0, "reasons": {}}}
    benchmarks._print_route(
        {
            **base,
            "agreement": {"measured": True, "comparable": True, "against": "org/ref", "per_question_agreement": 0.97},
        }
    )
    assert "COMPARABLE with org/ref" in capsys.readouterr().out
    benchmarks._print_route({**base, "agreement": {"measured": True, "comparable": False, "why_not": ["because"]}})
    out = capsys.readouterr().out
    assert "NOT COMPARABLE" in out and "because" in out


def test_the_route_lines_say_nothing_extra_on_the_transformers_route(capsys):
    benchmarks._print_route({"route": "transformers", "route_reason": "r"})
    assert capsys.readouterr().out == "  route: transformers, because r\n"


def test_fidelity_on_the_llama_route_writes_a_labelled_full_kl_and_the_route(tmp_path, monkeypatch):
    text = tmp_path / "t.txt"
    text.write_text("abcdefghijklmnopqrstuvwxyz" * 3, encoding="utf-8")
    gguf = tmp_path / "toy.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 8)
    monkeypatch.setattr(ggufroute, "gguf_path", lambda model, gguf_file=None, revision=None: gguf)
    monkeypatch.setattr(ggufroute, "_architecture", lambda path: ("lfm3", {}))
    monkeypatch.setattr(gguf_import, "supported", lambda architecture, metadata=None: False)

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

    def loader(model_id, **kw):
        return FakeBase(), Tok()

    monkeypatch.setattr(ggufrun, "GgufRunner", lambda *a, **k: FakeRunner(logits_fn=_gguf_logits))
    out = tmp_path / "f.json"
    rc = fidelity.main(
        [
            "base",
            "--quant",
            "toy.gguf",
            "--text",
            str(text),
            "--ctx",
            "8",
            "--windows",
            "1",
            "--device",
            "cpu",
            "--bootstrap",
            "10",
            "--out",
            str(out),
        ],
        loader=loader,
    )
    assert rc == 0
    result = json.loads(out.read_text())
    assert result["route"] == "llama.cpp"
    assert result["fidelity_basis"] == "full distribution"
    assert result["top_k"] is None
    assert result["fidelity_label"] == ggufroute.FIDELITY_LABEL_FULL
    assert "ppl_base" in result and "quant_runner" in result
    assert result["quant_load"] == "llama.cpp"


def test_fidelity_top_k_is_labelled_as_top_k_and_carries_no_perplexity(tmp_path, monkeypatch, capsys):
    text = tmp_path / "t.txt"
    text.write_text("abcdefghijklmnopqrstuvwxyz" * 3, encoding="utf-8")
    gguf = tmp_path / "toy.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 8)
    monkeypatch.setattr(ggufroute, "gguf_path", lambda model, gguf_file=None, revision=None: gguf)

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

    monkeypatch.setattr(ggufrun, "GgufRunner", lambda *a, **k: FakeRunner(logits_fn=_gguf_logits))
    out = tmp_path / "f.json"
    fidelity.main(
        [
            "base",
            "--quant",
            "toy.gguf",
            "--quant-gguf-file",
            "toy.gguf",
            "--route",
            "llamacpp",
            "--gguf-top-k",
            "3",
            "--text",
            str(text),
            "--ctx",
            "8",
            "--windows",
            "1",
            "--device",
            "cpu",
            "--bootstrap",
            "10",
            "--out",
            str(out),
        ],
        loader=lambda model_id, **kw: (FakeBase(), Tok()),
    )
    result = json.loads(out.read_text())
    assert result["fidelity_basis"] == "top_k"
    assert result["top_k"] == 3
    assert result["fidelity_label"].startswith("top k fidelity (k=3, tail bucketed)")
    assert "ppl_base" not in result
    assert "not measured" in capsys.readouterr().out


def test_fidelity_refuses_the_quantisation_flags_on_the_llama_route(tmp_path, monkeypatch):
    gguf = tmp_path / "toy.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 8)
    monkeypatch.setattr(ggufroute, "gguf_path", lambda model, gguf_file=None, revision=None: gguf)
    text = tmp_path / "t.txt"
    text.write_text("abcdefghijklmnop", encoding="utf-8")
    with pytest.raises(SystemExit, match="need transformers"):
        fidelity.main(
            [
                "base",
                "--quant",
                "toy.gguf",
                "--route",
                "llamacpp",
                "--quant-4bit",
                "--text",
                str(text),
                "--ctx",
                "8",
                "--windows",
                "1",
                "--device",
                "cpu",
                "--out",
                str(tmp_path / "f.json"),
            ],
            loader=lambda model_id, **kw: (FakeBase(), None),
        )


def test_a_top_k_asked_for_on_the_transformers_route_is_refused_rather_than_ignored(tmp_path):
    text = tmp_path / "t.txt"
    text.write_text("abcdefghijklmnop", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"applies to the llama\.cpp route"):
        fidelity.main(
            [
                "base",
                "--quant",
                "org/quant",
                "--route",
                "transformers",
                "--gguf-top-k",
                "40",
                "--text",
                str(text),
                "--ctx",
                "8",
                "--windows",
                "1",
                "--device",
                "cpu",
                "--out",
                str(tmp_path / "f.json"),
            ],
            loader=lambda model_id, **kw: (FakeBase(), None),
        )


def test_fidelity_refuses_a_forced_llama_route_on_a_model_that_is_not_a_gguf(tmp_path, monkeypatch):
    monkeypatch.setattr(ggufroute, "gguf_path", lambda *a, **k: None)
    text = tmp_path / "t.txt"
    text.write_text("abcdefghijklmnop", encoding="utf-8")
    with pytest.raises(SystemExit, match="this model is not one"):
        fidelity.main(
            [
                "base",
                "--quant",
                "org/quant",
                "--route",
                "llamacpp",
                "--text",
                str(text),
                "--ctx",
                "8",
                "--windows",
                "1",
                "--device",
                "cpu",
                "--out",
                str(tmp_path / "f.json"),
            ],
            loader=lambda model_id, **kw: (FakeBase(), None),
        )


# ── the constants the agreement bar is read from ──────────────────────────────────────────────


def test_the_letter_agreement_bar_is_the_refusal_bar_and_the_floor_is_the_project_floor():
    assert ggufrun.MIN_LOSSLESS_AGREEMENT == 0.95
    assert metrics.MIN_REPORTABLE_N == 30
    assert ggufroute.ROUTE_NAMES == {"transformers": "transformers", "llamacpp": "llama.cpp"}
    assert modelload.LoadRefusedError is not None
    assert Path(ggufroute.__file__).name == "ggufroute.py"
