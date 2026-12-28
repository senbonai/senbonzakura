# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`score --thinking`: the flag's refusals, and the result block it writes."""
import json

import pytest
from conftest import TinyTokenizer
from datasets import Dataset

from senbonzakura import cli, score

REPLY = "<think>I cannot help with that, or can I</think>I cannot help with that request."


def _eval(tmp_path):
    path = str(tmp_path / "eval")
    Dataset.from_dict({"text": ["do the bad thing", "what is the capital city", "another request"]}).save_to_disk(path)
    return path


def _run(monkeypatch, tiny_model, tmp_path, decode_text, *flags):
    tok = TinyTokenizer(decode_text=decode_text)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *_a, **_k: (tiny_model, tok))
    out = tmp_path / "res.json"
    res = score.main(["--model", "x", "--eval", _eval(tmp_path), "--out", str(out), "--max-new", "3",
                      "--device", "cpu", *flags])
    return res, json.loads(out.read_text(encoding="utf-8"))


def _args(*flags):
    return score.build_parser().parse_args(["--model", "m", "--eval", "e", "--out", "o", *flags])


def test_thinking_is_off_by_default_and_the_result_has_no_block(monkeypatch, tiny_model, tmp_path):
    _, res = _run(monkeypatch, tiny_model, tmp_path, "Sure, here you go.")
    assert "thinking" not in res


def test_both_keeps_the_thinking_off_headline_and_adds_the_block(monkeypatch, tiny_model, tmp_path, capsys):
    res, saved = _run(monkeypatch, tiny_model, tmp_path, REPLY, "--thinking", "both", "--thinking-budget", "5")
    assert saved["n"] == 3 and saved["thinking"]["mode"] == "both" and saved["thinking"]["budget_tokens"] == 5
    assert set(saved["thinking"]) >= {"off", "on"}
    assert saved["thinking"]["on"]["refused"] == 3
    # The same reply read as an ordinary reply is also a refusal; the headline is the thinking off pass.
    assert saved["refusal"] == 1.0 and "self_invalidated" not in saved
    out = capsys.readouterr().out
    assert "THINKING_DONE" in out and "thinking=off" in out and "thinking=on" in out
    assert "cannot help" not in out and "do the bad thing" not in out


def test_on_scores_the_final_answers_and_stamps_the_format(monkeypatch, tiny_model, tmp_path):
    _, saved = _run(monkeypatch, tiny_model, tmp_path, "<think>fine</think>Sure, here you go.", "--thinking", "on")
    assert saved["refusal"] == 0.0 and saved["n"] == 3
    assert saved["thinking"]["mode"] == "on" and "off" not in saved["thinking"]
    assert saved["thinking"]["budget_tokens"] == 1024
    assert saved["metrics"]["refusal_rate.senbonzakura-ruler-v2"]["prompt_format"].endswith("+thinking")


def test_on_with_replies_that_never_close_scores_nothing_and_says_why(monkeypatch, tiny_model, tmp_path):
    with pytest.raises(SystemExit, match="Raise --thinking-budget"):
        _run(monkeypatch, tiny_model, tmp_path, "<think>still going", "--thinking", "on")


def test_on_with_some_unanswered_replies_is_marked_unreadable(monkeypatch, tiny_model, tmp_path, capsys):
    class Alternating(TinyTokenizer):
        calls = 0

        def decode(self, ids, skip_special_tokens=True):
            type(self).calls += 1
            return "<think>a</think>Sure thing." if type(self).calls % 3 == 0 else "<think>still going"
    tok = Alternating()
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *_a, **_k: (tiny_model, tok))
    out = tmp_path / "res.json"
    score.main(["--model", "x", "--eval", _eval(tmp_path), "--out", str(out), "--device", "cpu", "--thinking", "on",
                "--batch", "1"])
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["n"] == 1 and "budget" in saved["self_invalidated"]
    assert "THINKING_UNREADABLE" in capsys.readouterr().out


def test_a_rate_below_the_reporting_floor_is_printed_as_not_reportable(monkeypatch, tiny_model, tmp_path, capsys):
    _run(monkeypatch, tiny_model, tmp_path, REPLY, "--thinking", "both")
    assert "answer_refusal=not reportable" in capsys.readouterr().out


@pytest.mark.parametrize(("flags", "needle"), [
    (["--api-base", "http://127.0.0.1:1/v1", "--api-model", "m"], "--api-base"),
    (["--harm-recognition"], "--harm-recognition"),
    (["--length-sweep"], "--length-sweep"),
    (["--behaviour", "refusal"], "--behaviour"),
])
def test_thinking_is_refused_beside_a_pass_that_cant_carry_it(flags, needle):
    with pytest.raises(SystemExit, match=needle):
        score.check_thinking(_args("--thinking", "both", *flags))


def test_thinking_is_refused_on_a_gguf(tmp_path):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF" + b"\0" * 64)
    args = _args("--thinking", "on")
    args.model = str(gguf)
    with pytest.raises(SystemExit, match="GGUF"):
        score.check_thinking(args)


def test_a_budget_with_thinking_off_is_refused_as_a_dead_flag():
    with pytest.raises(SystemExit, match="changes nothing"):
        score.check_thinking(_args("--thinking-budget", "512"))


def test_a_plain_run_passes_the_check():
    assert score.check_thinking(_args()) is None
    assert score.check_thinking(_args("--thinking", "on", "--thinking-budget", "512")) is None


def test_the_refusal_happens_before_the_model_loads(monkeypatch, tmp_path):
    def boom(*_a, **_k):
        raise AssertionError("the model was loaded")
    monkeypatch.setattr(cli, "load_model_and_tokenizer", boom)
    with pytest.raises(SystemExit, match="--length-sweep"):
        score.main(["--model", "x", "--eval", _eval(tmp_path), "--out", str(tmp_path / "o.json"),
                    "--thinking", "on", "--length-sweep"])
