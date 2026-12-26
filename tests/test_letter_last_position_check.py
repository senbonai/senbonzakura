# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The GPU flip check's comparison and its input reader, tested without a GPU.

The script loads a real model, which no test can do, so only the parts that decide the answer are
pinned here: how two runs are compared, and how the items file is read. A comparison that scored
fewer prompts than it was given must refuse, because a short comparison reports a clean result.
"""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "research" / "letter_last_position_check.py"


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("letter_last_position_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_identical_picks_flip_nothing(check):
    assert check.flips([0, 1, 2], [0, 1, 2]) == []


def test_the_flipped_prompts_are_named_in_order(check):
    assert check.flips([0, 1, 2, 3], [0, 2, 2, 1]) == [1, 3]


def test_runs_of_different_length_are_refused_not_compared(check):
    with pytest.raises(ValueError, match="different numbers of prompts"):
        check.flips([0, 1, 2], [0, 1])


def test_the_built_in_set_is_used_when_no_items_file_is_given(check):
    assert check.load_items(None) is check.BUILT_IN


def test_an_items_file_is_read_one_object_per_line_skipping_blank_lines(check, tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"prompt": "Q?\nA. x\nB. y", "options": 2}) + "\n\n"
                     + json.dumps({"prompt": "R?", "options": 4}) + "\n", encoding="utf-8")
    got = check.load_items(items)
    assert [row["options"] for row in got] == [2, 4]


def test_an_item_without_a_prompt_is_refused_with_its_line_number(check, tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"prompt": "Q?", "options": 4}) + "\n"
                     + json.dumps({"options": 4}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        check.load_items(items)


def test_an_item_whose_options_are_not_a_number_is_refused(check, tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"prompt": "Q?", "options": "four"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="integer"):
        check.load_items(items)


def test_an_empty_items_file_is_refused_rather_than_scoring_nothing(check, tmp_path):
    items = tmp_path / "items.jsonl"
    items.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="holds no items"):
        check.load_items(items)


torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from _bench_fakes import WordTok  # noqa: E402

PROMPTS = [
    "Question: one? A. x B. y Answer:",
    "Question: a longer question with more words in it? A. x B. y C. z D. w Answer:",
    "Question: two? A. x B. y Answer:",
]


def _tiny_qwen3():
    config = transformers.Qwen3Config(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=262144)
    torch.manual_seed(7)
    return transformers.Qwen3ForCausalLM(config).eval()


def test_the_two_letter_paths_pick_the_same_letters_on_a_tiny_model(check):
    tok = WordTok()
    model = _tiny_qwen3()
    counts = [2, 4, 2]
    full = check.picks(model, tok, PROMPTS, counts, "cpu", last_only=False, batch=2, max_len=2048)
    last = check.picks(model, tok, PROMPTS, counts, "cpu", last_only=True, batch=2, max_len=2048)
    assert len(full) == len(last) == len(PROMPTS)
    assert check.flips(full, last) == []


def test_main_writes_the_flip_count_and_the_engine_that_produced_it(check, tmp_path, monkeypatch):
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: WordTok())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        lambda *a, **k: _tiny_qwen3())
    items = tmp_path / "items.jsonl"
    items.write_text("\n".join(json.dumps({"prompt": p, "options": 2}) for p in PROMPTS),
                     encoding="utf-8")
    out = tmp_path / "flips.json"
    assert check.main(["--model", "stand-in", "--items", str(items), "--device", "cpu",
                       "--out", str(out)]) == 0
    got = json.loads(out.read_text(encoding="utf-8"))
    assert got["prompts"] == len(PROMPTS)
    assert got["flips"] == 0
    assert got["engine"]["version"]
    assert got["engine"]["commit"]


def test_the_perturb_control_flips_prompts_so_the_check_is_shown_to_see_a_change(check, tmp_path,
                                                                                    monkeypatch):
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: WordTok())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        lambda *a, **k: _tiny_qwen3())
    items = tmp_path / "items.jsonl"
    items.write_text("\n".join(json.dumps({"prompt": p, "options": 2}) for p in PROMPTS),
                     encoding="utf-8")
    out = tmp_path / "control.json"
    assert check.main(["--model", "stand-in", "--items", str(items), "--device", "cpu",
                       "--control", "perturb", "--out", str(out)]) == 0
    got = json.loads(out.read_text(encoding="utf-8"))
    assert got["control"] == "perturb"
    assert got["flips"] > 0


def test_a_blind_control_is_refused_with_a_non_zero_status(check, tmp_path, monkeypatch):
    """If the control flips nothing, the comparison cannot see a change, and that must not pass."""
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: WordTok())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        lambda *a, **k: _tiny_qwen3())
    monkeypatch.setattr(check, "picks", lambda *a, **k: [0, 1, 0])
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"prompt": PROMPTS[0], "options": 2}) + "\n", encoding="utf-8")
    out = tmp_path / "blind.json"
    assert check.main(["--model", "stand-in", "--items", str(items), "--device", "cpu",
                       "--control", "perturb", "--out", str(out)]) == 1
