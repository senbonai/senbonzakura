"""The report reads a `suite run` result, and says which corpus each set of figures came from.

Found 2026-12-25: `report --capability` turned a suite result into "0/0" with no word of warning, and
one Corpus heading listed the search's digests directly under refusal figures from another corpus.
"""

import json

import pytest

from senbonzakura import modelcard

SUITE = {"benchmark": "gsm8k", "headline": "acc", "task": "maths", "n_items": 1285, "indeterminate": 240,
         "acc": {"correct": 1045, "n": 1045, "rate": 0.8134, "ci95": [0.79, 0.83]}}


def _write(tmp_path, doc):
    p = tmp_path / "result.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def test_a_suite_result_is_read_as_a_capability_run(tmp_path):
    cap = modelcard.load_capability(_write(tmp_path, SUITE))
    assert cap == {"task": "maths", "eval": "gsm8k",
                   "summary": {"n": 1285, "correct": 1045, "graded": 1045, "indeterminate": 240}}


def test_the_card_shows_the_suite_accuracy_and_no_empty_figure(tmp_path):
    page = "\n".join(modelcard.build(None, modelcard.load_capability(_write(tmp_path, SUITE))))
    assert "0/0" not in page and "1045" in page


def test_a_capability_run_passes_through_unchanged(tmp_path):
    doc = {"task": "numeric", "eval": "x", "summary": {"n": 3, "correct": 2, "graded": 3}}
    assert modelcard.load_capability(_write(tmp_path, doc)) == doc


def test_no_capability_file_is_no_capability():
    assert modelcard.load_capability(None) is None


def test_a_file_that_is_neither_shape_is_refused_by_name(tmp_path):
    p = _write(tmp_path, {"benchmark": "gsm8k", "headline": "acc"})
    with pytest.raises(SystemExit, match="neither a capability") as stop:
        modelcard.load_capability(p)
    assert str(p) in str(stop.value)
