# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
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


def test_the_formats_section_is_kept_and_no_measured_section_is_written():
    text = _table(MAIN)
    assert "## Formats" in text
    assert "## How it was measured" not in text
    assert "| **Graphics card** |" not in text
    assert "| **Compute provider** |" not in text


def test_a_record_with_remeasures_writes_no_measured_section():
    text = _table({**MAIN, "figures": "Every figure but MMLU-Redux", "remeasures": [REMEASURE]})
    assert "## How it was measured" not in text
    assert "Re-measure" not in text
    assert "RTX A4000" not in text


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
