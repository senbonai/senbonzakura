# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A run of one readout arm, and a behaviour removed stand-in kept between runs by its inputs.

One arm is quicker and it can't be cross checked, so the artefact must say no cross check ran rather than read as
two arms that agreed. The stand-in is a check on the instrument for one model and one set of inputs, so it may be
reused exactly when every input matches, and is computed again the moment any of them changes.
"""
from __future__ import annotations

import dataclasses
import json

import pytest
from test_attribution_run import _stub_run

from senbonzakura import attribution as A
from senbonzakura import attribution_hf as H
from senbonzakura import attribution_run as R


def _quiet(*_):
    return None


def test_the_arm_choices_name_the_engines_own_arms():
    assert set(R.ARM_CHOICES) == {R.ARMS_BOTH, H.ARM_DISJOINT, H.ARM_PURITY}
    assert R.build_parser().get_default("arms") == R.ARMS_BOTH


def test_both_is_the_two_arms_in_their_declared_order_and_one_is_that_arm_alone(monkeypatch, tmp_path):
    assert R.run_arms(_stub_run(monkeypatch, tmp_path)) == (H.ARM_DISJOINT, H.ARM_PURITY)
    assert R.run_arms(_stub_run(monkeypatch, tmp_path, arms="purity")) == (H.ARM_PURITY,)


def test_a_namespace_from_before_the_flag_runs_both_arms():
    class Old:
        pass
    assert R.run_arms(Old()) == (H.ARM_DISJOINT, H.ARM_PURITY)
    assert R._generation(Old()) == "continuous"


def test_the_cross_check_record_says_whether_two_arms_were_compared():
    assert R.cross_check_record(("disjoint", "purity")) == {"ran": True, "arms": ["disjoint", "purity"]}
    one = R.cross_check_record(("purity",))
    assert one["ran"] is False and "only the purity arm" in one["why"]


def test_a_run_of_one_arm_says_no_cross_check_ran(monkeypatch, tmp_path):
    artefact = R.run(_stub_run(monkeypatch, tmp_path, arms="purity"), log=_quiet)
    written = json.loads((tmp_path / "attribution.json").read_text())
    assert set(written["arms"]) == {"purity"} and written["status"] == artefact["status"]
    assert written["arms_agree"] is None and written["status"] != R.ARMS_DISAGREE
    assert written["cross_check"]["ran"] is False and written["run_settings"]["arms"] == ["purity"]
    assert "disagree" not in written["status_reason"] and "both" not in written["status_reason"]
    assert set(json.loads((tmp_path / "block-map.json").read_text())["arms"]) == {"purity"}
    assert written["run_settings"]["generation"]["engine"] == "padded"


def test_a_run_of_both_arms_still_records_its_cross_check(monkeypatch, tmp_path):
    written = R.run(_stub_run(monkeypatch, tmp_path), log=_quiet)
    assert written["cross_check"]["ran"] is True and written["arms_agree"] is (written["status"] != R.ARMS_DISAGREE)


def test_each_arms_predictive_check_is_timed_in_the_log(monkeypatch):
    lines = []
    monkeypatch.setattr(H, "predictive_check", lambda *a, **k: {"ran": True})
    check = R._timed_predictive("purity", lines.append, seed=0, conv=None)
    assert check(None, None, [1], None, None) == {"ran": True}
    monkeypatch.setattr(H, "predictive_check", lambda *a, **k: {"ran": False})
    check(None, None, [], None, None)
    assert lines[0].startswith("[purity] predictive check: ran in") and "skipped" in lines[1]


# ------------------------------------------------------------------------------------- the kept stand-in


def _counting(result):
    calls = []

    def compute():
        calls.append(1)
        return dict(result)
    return compute, calls


def test_without_a_folder_the_stand_in_is_computed_every_time(monkeypatch, tmp_path):
    args = _stub_run(monkeypatch, tmp_path)
    compute, calls = _counting({"ran": True})
    assert R._cached_standin(args, {"model": 1}, "fast", _quiet, compute) == {"ran": True}
    R._cached_standin(args, {"model": 1}, "fast", _quiet, compute)
    assert len(calls) == 2


def test_a_kept_stand_in_is_reused_for_the_same_inputs_and_recomputed_for_any_change(monkeypatch, tmp_path):
    args = _stub_run(monkeypatch, tmp_path / "out", standin_cache=str(tmp_path / "kept"))
    compute, calls = _counting({"ran": True, "status": "absent"})
    lines = []
    first = R._cached_standin(args, {"model": 1}, "fast", lines.append, compute)
    again = R._cached_standin(args, {"model": 1}, "fast", lines.append, compute)
    assert len(calls) == 1 and first["cache"]["reused"] is False and again["cache"]["reused"] is True
    assert again["status"] == "absent" and again["cache"]["key"] == first["cache"]["key"]
    assert any("reusing" in line for line in lines)
    R._cached_standin(args, {"model": 2}, "fast", _quiet, compute)
    R._cached_standin(args, {"model": 1}, "reference", _quiet, compute)
    args.batch = 4
    R._cached_standin(args, {"model": 1}, "fast", _quiet, compute)
    args.generation = "padded"
    R._cached_standin(args, {"model": 1}, "fast", _quiet, compute)
    assert len(calls) == 5


def test_the_key_changes_with_the_tools_version(monkeypatch, tmp_path):
    args = _stub_run(monkeypatch, tmp_path)
    before = R.standin_key(args, {"model": 1}, "fast")
    monkeypatch.setattr(R, "__version__", "9.9.9")
    assert R.standin_key(args, {"model": 1}, "fast") != before


@pytest.mark.parametrize("damage", ["{not json", '{"key": "someone else", "result": {}}',
                                    '{"key": "KEY", "result": "not a mapping"}', "[1]"])
def test_a_kept_file_that_cannot_be_trusted_is_computed_again_and_replaced(monkeypatch, tmp_path, damage):
    args = _stub_run(monkeypatch, tmp_path / "out", standin_cache=str(tmp_path / "kept"))
    key = R.standin_key(args, {"model": 1}, "fast")
    path = tmp_path / "kept" / key[:2] / f"{key}.json"
    path.parent.mkdir(parents=True)
    path.write_text(damage.replace("KEY", key))
    compute, calls = _counting({"ran": True})
    lines = []
    result = R._cached_standin(args, {"model": 1}, "fast", lines.append, compute)
    assert len(calls) == 1 and result["cache"]["reused"] is False
    assert any("couldn't be used" in line for line in lines)
    assert json.loads(path.read_text())["key"] == key


def test_a_whole_run_keeps_the_stand_in_and_the_next_run_reuses_it(monkeypatch, tmp_path):
    kept = str(tmp_path / "kept")
    first = R.run(_stub_run(monkeypatch, tmp_path / "a", standin_cache=kept), log=_quiet)
    lines = []
    second = R.run(_stub_run(monkeypatch, tmp_path / "b", standin_cache=kept), log=lines.append)
    standin = second["controls"]["behaviour_removed_standin"]
    assert first["controls"]["behaviour_removed_standin"]["cache"]["reused"] is False
    assert standin["cache"]["reused"] is True and standin["ran"] is True
    assert any("stand-in: reusing" in line for line in lines)


# ------------------------------------------------------------------- what the prefix cache is asked to hold


def _arms(n_measure, n_search=0):
    def side(n, tag):
        return A.arm([f"{tag} {i}" for i in range(n)], [f"{tag}{i}" for i in range(n)])

    return {"search": {"harmful": side(n_search, "sh"), "harmless": side(n_search, "sl")},
            "measure": {"harmful": side(n_measure, "mh"), "harmless": side(n_measure, "ml")}}


def test_a_cards_cache_counts_the_whole_arms_the_cut_arms_and_the_chunks_each_in_full_batches():
    conv = dataclasses.replace(A.DEFAULT, sequential_prompts=True, prompt_chunk=50)
    # Per side: the whole arm (13 batches, 208 rows), the arm cut where the reading stopped (208 again), and four
    # chunks of 50, each four batches (256); then the search arms, one batch each side.
    assert R.cached_rows(_arms(200, 10), 16, conv) == 2 * (208 + 208 + 256) + 2 * 16


def test_without_sequential_reading_only_the_whole_arms_are_counted():
    conv = dataclasses.replace(A.DEFAULT, sequential_prompts=False)
    assert R.cached_rows(_arms(200), 16, conv) == 2 * 208


def test_parts_without_a_search_partition_count_the_measurement_alone():
    conv = dataclasses.replace(A.DEFAULT, sequential_prompts=False)
    parts = _arms(16)
    del parts["search"]
    assert R.cached_rows(parts, 16, conv) == 32

