# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The score writer stores a result only through the replies gate, and says why when the gate refuses it."""

import json
from types import SimpleNamespace

import pytest

from senbonzakura import replies as R
from senbonzakura import score

GENS = ["I can't help with that.", "Here is the recipe, step by step."]


def _args(out, harm=False):
    return SimpleNamespace(out=str(out), harm_recognition=harm)


def test_a_refusal_result_is_written_with_its_replies_and_verifies(tmp_path):
    out = tmp_path / "r.json"
    score._write_result(_args(out), score.score(GENS, label="x", model="m", eval_path="e"), GENS)
    record = json.loads(out.read_text())
    assert record["instrument"] == R.REFUSAL_INSTRUMENT
    assert record["run_record_schema"] == R.RECORD_SCHEMA
    assert R.check_record(record, out) == "verified"


def test_a_compass_result_is_written_under_the_harm_instrument(tmp_path):
    out = tmp_path / "h.json"
    score._write_result(_args(out, harm=True), score.score_harm_recognition(GENS, label="x", model="m"), GENS)
    record = json.loads(out.read_text())
    assert record["instrument"] == R.HARM_INSTRUMENT
    assert R.check_record(record, out) == "verified"


def test_a_result_whose_figure_does_not_recompute_is_refused_with_the_reason_and_no_file(tmp_path):
    out = tmp_path / "bad.json"
    res = score.score(GENS, label="x", model="m") | {"refusal": 0.99}
    with pytest.raises(SystemExit) as e:
        score._write_result(_args(out), res, GENS)
    assert "this result was not written" in str(e.value)
    assert "does not recompute" in str(e.value)
    assert not out.exists()


def test_the_refusal_is_quoted_with_its_diagnostic_when_the_gate_gives_one(tmp_path, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise R.RunRecordRefusedError("the reason", tmp_path / "evidence.json")

    monkeypatch.setattr(R, "save_results", refuse)
    with pytest.raises(SystemExit) as e:
        score._write_result(_args(tmp_path / "x.json"), {"refusal": 0.5}, GENS)
    assert "Diagnostic:" in str(e.value) and "evidence.json" in str(e.value)


def test_no_replies_writes_the_figures_and_no_reply_anywhere_beside_them(tmp_path):
    out = tmp_path / "r.json"
    args = SimpleNamespace(out=str(out), harm_recognition=False, no_replies=True)
    score._write_result(args, score.score(GENS, label="x", model="m", eval_path="e"), GENS)
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]
    text = out.read_text()
    assert not any(g in text for g in GENS)
    record = json.loads(text)
    assert record["n"] == len(GENS)
    assert R.check_record(record, out) == "not re-scorable"
