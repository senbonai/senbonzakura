"""The run record may carry re-measures, each with the machine that made its figures (one column per run)."""

import json
from types import SimpleNamespace

import pytest

from senbonzakura import hubcard

MAIN = {
    "provider": "Runpod",
    "gpu": "RTX PRO 4000 Blackwell",
    "engine_version": "0.5.1",
    "measurement_seconds": 13333.2,
    "gguf_repo": "senbonzakura-ai/LFM3-1.7B-Senbonzakura-Abliterated-GGUF",
    "gguf_files": [{"name": "LFM3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf", "bytes": 1099628704}],
}
REMEASURE = {
    "figures": "MMLU-Redux 2.0 (letter choice)",
    "provider": "Runpod",
    "gpu": "RTX A4000",
    "engine_version": "0.5.1",
    "measurement_seconds": 1262,
}


FULL = {
    **MAIN,
    "collection": "https://huggingface.co/collections/senbonzakura-ai/lfm-6b2e6a738cf01cb0b0b600c3",
}


def _write(tmp_path, data):
    record = tmp_path / hubcard.RUN_FILE
    record.write_text(json.dumps(data), encoding="utf-8")
    return record


def _facts(run):
    return SimpleNamespace(run=run, weight_bytes=3_460_000_000)


def _table(run):
    return "\n".join(hubcard._run_lines(_facts(run), "LFM3-1.7B-Senbonzakura-Abliterated"))


def test_a_run_without_remeasures_keeps_the_two_column_table():
    text = _table(MAIN)
    assert "| | |\n|---|---|\n" in text
    assert "| **Graphics card** | RTX PRO 4000 Blackwell |" in text
    assert "Re-measure" not in text


def test_each_remeasure_gets_its_own_column_with_its_own_machine():
    text = _table({**MAIN, "figures": "Every figure but MMLU-Redux", "remeasures": [REMEASURE]})
    assert "| | Main run | Re-measure |" in text
    assert "| **Figures** | Every figure but MMLU-Redux | MMLU-Redux 2.0 (letter choice) |" in text
    assert "| **Graphics card** | RTX PRO 4000 Blackwell | RTX A4000 |" in text
    assert "| **Measurement time** | 3 hours 42 minutes | 21 minutes |" in text


def test_the_main_run_without_a_figures_line_says_every_other_figure():
    text = _table({**MAIN, "remeasures": [REMEASURE]})
    assert "| **Figures** | Every other figure | MMLU-Redux 2.0 (letter choice) |" in text


@pytest.mark.parametrize(
    "broken",
    [
        {"figures": ""},
        {"gpu": "RTX;A4000"},
        {"measurement_seconds": 0},
        {"provider": None},
    ],
)
def test_a_malformed_remeasure_is_refused_by_name(tmp_path, broken):
    data = {**FULL, "remeasures": [{**REMEASURE, **broken}]}
    with pytest.raises(hubcard.CardRefused, match="malformed remeasures"):
        hubcard._run_record(data, _write(tmp_path, data))


def test_a_well_formed_run_record_with_a_remeasure_is_accepted(tmp_path):
    data = {**FULL, "remeasures": [REMEASURE]}
    assert hubcard._run_record(data, _write(tmp_path, data))["remeasures"] == [REMEASURE]


def test_a_remeasure_list_that_is_not_a_list_is_refused(tmp_path):
    data = {**FULL, "remeasures": REMEASURE}
    with pytest.raises(hubcard.CardRefused, match="malformed remeasures"):
        hubcard._run_record(data, _write(tmp_path, data))
