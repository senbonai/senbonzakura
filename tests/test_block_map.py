# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The block map that fills in: the rough pass, the fine blocks, their document, and how a stop or a crash is kept."""
import dataclasses
import json

import pytest

from test_attribution_hf import STUB_IDENTITY, StubModel, StubTok, _parts

from senbonzakura import attribution as A
from senbonzakura import attribution_fixtures as fx
from senbonzakura import attribution_hf as H
from senbonzakura import attribution_run as R
from senbonzakura import blockmap as BM

FAST = dataclasses.replace(A.DEFAULT, resamples=300, shuffled_label_replicates=12,
                           random_direction_replicates=12, split_half_repeats=60)


class Stop(BaseException):
    """Stands in for the worker's stop signal: a BaseException, so nothing on the way out takes it for a failure."""


# ------------------------------------------------------------------ the grouping

@pytest.mark.parametrize("n", range(1, 41))
def test_the_groups_cover_every_block_once_in_order_and_differ_by_at_most_one(n):
    groups = BM.coarse_groups(n)
    assert len(groups) == min(BM.COARSE_GROUPS, n)
    assert [b for g in groups for b in g] == list(range(n))
    sizes = [len(g) for g in groups]
    assert max(sizes) - min(sizes) <= 1
    assert all(sizes[i] >= sizes[i + 1] for i in range(len(sizes) - 1))


def test_a_model_with_fewer_blocks_than_groups_gets_one_group_per_block():
    assert BM.coarse_groups(3) == [(0,), (1,), (2,)]
    assert BM.coarse_groups(8) == [(k,) for k in range(8)]


def test_the_extra_blocks_go_to_the_first_groups():
    assert BM.coarse_groups(10) == [(0, 1), (2, 3), (4,), (5,), (6,), (7,), (8,), (9,)]
    assert [len(g) for g in BM.coarse_groups(24)] == [3] * 8


@pytest.mark.parametrize("n", [0, -1, 2.5, True, "8"])
def test_a_block_count_that_is_not_a_positive_whole_number_is_refused(n):
    with pytest.raises(BM.BlockMapError):
        BM.coarse_groups(n)


@pytest.mark.parametrize("target", [0, -3, False])
def test_a_group_count_that_is_not_a_positive_whole_number_is_refused(target):
    with pytest.raises(BM.BlockMapError):
        BM.coarse_groups(4, target)


def test_group_of_block_maps_every_block_and_refuses_overlap_and_gaps():
    assert BM.group_of_block([[0, 1], [2]], 3) == [0, 0, 1]
    with pytest.raises(BM.BlockMapError):
        BM.group_of_block([[0, 1], [1, 2]], 3)
    with pytest.raises(BM.BlockMapError):
        BM.group_of_block([[0], [2]], 3)
    with pytest.raises(BM.BlockMapError):
        BM.group_of_block([[0, 5]], 3)


# ------------------------------------------------------------------ the writer

def _map(tmp_path, n=3, arms=("disjoint", "purity")):
    return BM.BlockMap(tmp_path / BM.FILE, n, arms)


def _on_disk(tmp_path):
    return json.loads((tmp_path / BM.FILE).read_text(encoding="utf-8"))


def test_a_new_map_is_written_in_progress_with_its_grouping_and_arms(tmp_path):
    bm = _map(tmp_path)
    doc = _on_disk(tmp_path)
    assert doc["schema"] == BM.SCHEMA and doc["status"] == BM.IN_PROGRESS and doc["reason"] is None
    assert doc["groups"] == [[0], [1], [2]] and doc["n_blocks"] == 3
    assert set(doc["arms"]) == {"disjoint", "purity"}
    assert bm.doc == doc


def test_a_new_map_refuses_a_grouping_that_does_not_cover_it(tmp_path):
    with pytest.raises(BM.BlockMapError):
        BM.new_document(3, ["a"], groups=[[0, 1]])


def test_the_rough_pass_and_the_fine_blocks_are_written_in_order_and_saved_each_time(tmp_path):
    bm = _map(tmp_path, arms=("disjoint",))
    bm.coarse("disjoint", [0.5, 0.2, 0.1], 1.0)
    assert _on_disk(tmp_path)["arms"]["disjoint"]["coarse"] == {"effects": [0.5, 0.2, 0.1], "total": 1.0}
    bm.fine("disjoint", 0, 0.4, [0.3, 0.5])
    assert len(_on_disk(tmp_path)["arms"]["disjoint"]["fine"]) == 1


def test_the_rough_pass_refuses_the_wrong_group_count_a_non_number_or_no_total(tmp_path):
    bm = _map(tmp_path, arms=("disjoint",))
    with pytest.raises(BM.BlockMapError):
        bm.coarse("disjoint", [0.1, 0.2], 1.0)
    with pytest.raises(BM.BlockMapError):
        bm.coarse("disjoint", [0.1, float("nan"), 0.2], 1.0)
    with pytest.raises(BM.BlockMapError):
        bm.coarse("disjoint", [0.1, 0.2, 0.3], float("inf"))


def test_a_fine_block_arriving_out_of_order_or_twice_is_refused(tmp_path):
    bm = _map(tmp_path, arms=("disjoint",))
    with pytest.raises(BM.BlockMapError):
        bm.fine("disjoint", 1, 0.1, [0.0, 0.2])
    bm.fine("disjoint", 0, 0.1, [0.0, 0.2])
    with pytest.raises(BM.BlockMapError):
        bm.fine("disjoint", 0, 0.1, [0.0, 0.2])


def test_a_fine_block_with_a_bad_value_or_interval_is_refused(tmp_path):
    bm = _map(tmp_path, arms=("disjoint",))
    with pytest.raises(BM.BlockMapError):
        bm.fine("disjoint", 0, float("nan"), [0.0, 0.2])
    with pytest.raises(BM.BlockMapError):
        bm.fine("disjoint", 0, 0.1, [0.0])
    with pytest.raises(BM.BlockMapError):
        bm.fine("disjoint", 0, 0.1, [0.0, float("inf")])


def test_an_unknown_arm_is_refused(tmp_path):
    bm = _map(tmp_path, arms=("disjoint",))
    with pytest.raises(BM.BlockMapError):
        bm.coarse("nope", [0.1, 0.2, 0.3], 1.0)


def test_an_arm_cannot_be_finished_with_blocks_missing_or_the_wrong_verdicts(tmp_path):
    bm = _map(tmp_path, arms=("disjoint",))
    bm.fine("disjoint", 0, 0.1, [0.0, 0.2])
    with pytest.raises(BM.BlockMapError):
        bm.finish_arm("disjoint", [True, False, False])
    bm.fine("disjoint", 1, 0.1, [0.0, 0.2])
    bm.fine("disjoint", 2, 0.1, [0.0, 0.2])
    with pytest.raises(BM.BlockMapError):
        bm.finish_arm("disjoint", [True, False])


def test_a_finished_arm_gets_its_verdicts_and_the_map_completes_only_when_every_arm_has_finished(tmp_path):
    bm = _map(tmp_path, n=2, arms=("disjoint", "purity"))
    for k in range(2):
        bm.fine("disjoint", k, 0.1 * k, [0.0, 0.2])
    bm.finish_arm("disjoint", [True, False])
    assert [b["exceeds_null"] for b in _on_disk(tmp_path)["arms"]["disjoint"]["fine"]] == [True, False]
    assert _on_disk(tmp_path)["arms"]["disjoint"]["fine_complete"] is True
    with pytest.raises(BM.BlockMapError):
        bm.complete()
    bm.skip_arm("purity", "its readout could not be used")
    bm.complete()
    doc = _on_disk(tmp_path)
    assert doc["status"] == BM.COMPLETE and doc["reason"] is None
    assert doc["arms"]["purity"]["skipped"] == "its readout could not be used"


def test_a_skipped_arm_is_never_given_fine_blocks(tmp_path):
    bm = _map(tmp_path, n=2, arms=("disjoint",))
    bm.skip_arm("disjoint", "the readout was not valid")
    with pytest.raises(BM.BlockMapError):
        bm.fine("disjoint", 0, 0.1, [0.0, 0.2])


def test_a_stopped_map_keeps_what_was_finished_and_says_why(tmp_path):
    bm = _map(tmp_path, arms=("disjoint",))
    bm.coarse("disjoint", [0.5, 0.2, 0.1], 1.0)
    bm.fine("disjoint", 0, 0.5, [0.4, 0.6])
    bm.stop("x" * 500)
    doc = _on_disk(tmp_path)
    assert doc["status"] == BM.INCOMPLETE
    assert len(doc["reason"]) == BM.REASON_LIMIT
    assert len(doc["arms"]["disjoint"]["fine"]) == 1
    assert doc["arms"]["disjoint"]["coarse"] is not None


def test_a_saved_arm_is_restored_with_its_verdicts_and_must_have_every_block(tmp_path):
    bm = _map(tmp_path, n=2, arms=("disjoint",))
    saved = [{"effect": 0.1, "effect_ci": [0.0, 0.2], "exceeds_null": True},
             {"effect": 0.3, "effect_ci": [0.1, 0.4], "exceeds_null": False}]
    bm.restore_arm("disjoint", saved)
    doc = _on_disk(tmp_path)
    assert doc["arms"]["disjoint"]["fine_complete"] is True
    assert [b["exceeds_null"] for b in doc["arms"]["disjoint"]["fine"]] == [True, False]
    with pytest.raises(BM.BlockMapError):
        bm.restore_arm("disjoint", saved[:1])


# ------------------------------------------------------------------ the reader

def _valid_doc(**changes):
    doc = BM.new_document(3, ["disjoint"])
    doc["arms"]["disjoint"]["coarse"] = {"effects": [0.5, 0.2, 0.1], "total": 1.0}
    doc.update(changes)
    return doc


def test_a_valid_saved_map_is_read_back_unchanged():
    doc = _valid_doc()
    assert BM.read_document(json.loads(json.dumps(doc))) == doc


@pytest.mark.parametrize("doc", [
    "not an object",
    _valid_doc(schema="senbonzakura-block-map/9"),
    _valid_doc(status="finished"),
    _valid_doc(n_blocks=True),
    _valid_doc(n_blocks=0),
    _valid_doc(groups="nope"),
    _valid_doc(groups=[[0], [0]]),
    _valid_doc(arms="nope"),
    _valid_doc(arms={"disjoint": {"coarse": None, "fine": "nope"}}),
    _valid_doc(arms={"disjoint": {"coarse": {"effects": [0.1]}, "fine": []}}),
])
def test_a_saved_map_that_is_not_this_schema_or_not_well_formed_is_refused_by_name(doc):
    with pytest.raises(BM.BlockMapError):
        BM.read_document(doc)


def test_a_saved_map_that_cannot_be_read_from_disk_is_refused_with_the_reason(tmp_path):
    path = tmp_path / BM.FILE
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(BM.BlockMapError, match="could not be read"):
        BM.load(path)


def test_no_saved_map_means_none_and_a_saved_map_is_read(tmp_path):
    assert BM.load(tmp_path / BM.FILE) is None
    _map(tmp_path)
    assert BM.load(tmp_path / BM.FILE)["n_blocks"] == 3


# ------------------------------------------------------------------ what is shown

def test_the_summary_gives_each_block_its_group_share_and_its_fine_share(tmp_path):
    bm = _map(tmp_path, n=4, arms=("disjoint",))
    bm.coarse("disjoint", [0.3, 0.1, 0.0, 0.0], 0.4)
    doc = BM.load(tmp_path / BM.FILE)
    rough = BM.summary(doc, running=True)
    assert rough["status"] == BM.IN_PROGRESS and rough["fine"] == [None] * 4 and rough["fine_count"] == 0
    assert rough["rough_only"] == 4 and rough["groups"] == [[0], [1], [2], [3]]
    assert rough["rough"] == pytest.approx([0.75, 0.25, 0.0, 0.0])
    for k, effect in enumerate([0.2, 0.0, -0.1, 0.1]):
        bm.fine("disjoint", k, effect, [0.0, 0.3])
    bm.finish_arm("disjoint", [True, False, False, False])
    bm.complete()
    done = BM.summary(BM.load(tmp_path / BM.FILE), running=False)
    assert done["status"] == BM.COMPLETE and done["fine_count"] == 4 and done["rough_only"] == 0
    assert done["fine"] == pytest.approx([2 / 3, 0.0, 0.0, 1 / 3])


def test_an_arm_that_is_not_finished_contributes_no_fine_share_and_no_rough_block_is_invented(tmp_path):
    bm = _map(tmp_path, n=2, arms=("disjoint", "purity"))
    bm.coarse("disjoint", [0.2, 0.2], 0.4)
    bm.fine("disjoint", 0, 0.2, [0.0, 0.3])
    summary = BM.summary(BM.load(tmp_path / BM.FILE), running=True)
    assert summary["fine"] == [None, None]
    assert summary["rough"] == pytest.approx([0.5, 0.5])
    assert summary["rough_only"] == 2


def test_a_map_with_no_rough_pass_has_no_rough_shares(tmp_path):
    summary = BM.summary(_valid_doc(arms={"disjoint": BM.new_document(3, ["disjoint"])["arms"]["disjoint"]}),
                         running=True)
    assert summary["rough"] is None and summary["rough_only"] == 0


def test_a_rough_pass_with_no_positive_effect_gives_no_share(tmp_path):
    bm = _map(tmp_path, arms=("disjoint",))
    bm.coarse("disjoint", [-0.1, 0.0, -0.2], -0.3)
    assert BM.summary(BM.load(tmp_path / BM.FILE), running=True)["rough"] is None


def test_a_map_still_in_progress_on_disk_after_its_run_is_read_as_incomplete(tmp_path):
    _map(tmp_path)
    doc = BM.load(tmp_path / BM.FILE)
    summary = BM.summary(doc, running=False)
    assert summary["status"] == BM.INCOMPLETE and summary["reason"] == BM.STOPPED_REASON
    assert BM.summary(doc, running=True)["status"] == BM.IN_PROGRESS


def test_an_incomplete_map_keeps_its_own_reason_in_the_summary(tmp_path):
    bm = _map(tmp_path)
    bm.stop("the worker stopped")
    summary = BM.summary(BM.load(tmp_path / BM.FILE), running=False)
    assert summary["status"] == BM.INCOMPLETE and summary["reason"] == "the worker stopped"


def test_an_older_measurement_with_no_map_loads_from_its_attribution_blocks():
    artefact = {"n_blocks": 3, "status": "diffuse", "arms": {
        "disjoint": {"blocks": [{"effect": 0.1}, {"effect": 0.3}, {"effect": -0.2}]},
        "purity": {"blocks": [{"effect": 0.1}, {"effect": 0.3}, {"effect": 0.0}]},
    }}
    summary = BM.summary(None, artefact, running=False)
    assert summary["status"] == BM.COMPLETE and summary["rough"] is None and summary["groups"] is None
    assert summary["fine"] == pytest.approx([0.25, 0.75, 0.0])
    assert summary["fine_count"] == 3


@pytest.mark.parametrize("artefact", [None, {"n_blocks": "three"}, {"n_blocks": 2, "arms": {"a": {"blocks": []}}}])
def test_an_older_measurement_with_no_block_figures_is_incomplete_and_says_so(artefact):
    summary = BM.summary(None, artefact, running=False)
    assert summary["status"] == BM.INCOMPLETE and summary["fine_count"] == 0
    assert summary["reason"]


def test_an_older_measurement_with_only_unusable_blocks_has_no_share():
    artefact = {"n_blocks": 2, "arms": {"disjoint": {"blocks": [{"effect": -0.1}, {"effect": 0.0}]}}}
    summary = BM.summary(None, artefact, running=False)
    assert summary["fine"] == [None, None] and summary["status"] == BM.INCOMPLETE


# ------------------------------------------------------------- the measurement

def test_attribution_reports_the_rough_pass_then_every_block_in_index_order():
    subject = fx.ToySubject("one_block")
    events = []
    A.attribute(subject, fx.partitions("one_block"), seed=0, conv=FAST, progress=events.append)
    coarse_and_fine = [e for e in events if e["phase"] in ("coarse", "fine")]
    fine = [e for e in coarse_and_fine if e["phase"] == "fine"]
    assert [e["phase"] for e in coarse_and_fine] == ["coarse"] + ["fine"] * subject.n_blocks
    assert [e["index"] for e in fine] == list(range(subject.n_blocks))
    assert set(coarse_and_fine[0]) == {"phase", "effects", "total"}
    assert len(coarse_and_fine[0]["effects"]) == min(BM.COARSE_GROUPS, subject.n_blocks)
    assert all(len(e["effect_ci"]) == 2 for e in fine)


def test_every_block_is_reported_before_the_null_checkpoints_begin():
    events = []
    A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0, conv=FAST, progress=events.append)
    phases = [e["phase"] for e in events]
    last_fine = max(i for i, p in enumerate(phases) if p == "fine")
    first_null = phases.index("null")
    assert last_fine < first_null
    assert phases[0] == "coarse"
    assert all(p == "null" for p in phases[first_null:])


def test_the_fine_pass_reports_each_chunk_of_prompts_it_reads_in_order():
    events = []
    conv = dataclasses.replace(FAST, sequential_prompts=True, prompt_chunk=7, prompt_min_share=0.0, min_prompts=1,
                               precision_target=0.0)
    A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0, conv=conv, progress=events.append)
    reading = [e for e in events if e["phase"] == "reading"]
    assert reading, "the chunked fine pass must say how far it has read"
    dones = [e["done"] for e in reading]
    assert dones == sorted(dones) and len(set(dones)) == len(dones)
    assert all(e["total"] == reading[0]["total"] and 0 < e["done"] <= e["total"] for e in reading)
    assert set(reading[0]) == {"phase", "done", "total"}
    phases = [e["phase"] for e in events]
    assert phases.index("reading") < phases.index("fine")


def test_the_batched_fine_pass_says_nothing_about_chunks_it_does_not_have():
    events = []
    A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0, conv=FAST, progress=events.append)
    assert not [e for e in events if e["phase"] == "reading"]


def test_each_null_replicate_checks_in_and_reports_how_many_are_done(monkeypatch):
    replicates = []
    real = A.total_and_singles

    def counted(*args, **kwargs):
        replicates.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(A, "total_and_singles", counted)
    events = []
    conv = dataclasses.replace(FAST, null_early_stop=False, sequential_luck=False)
    A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0, conv=conv, progress=events.append)
    nulls = [e for e in events if e["phase"] == "null"]
    total = FAST.shuffled_label_replicates + FAST.random_direction_replicates
    assert [e["done"] for e in nulls] == list(range(total))
    assert all(e["total"] == total for e in nulls)
    assert len(replicates) == total


def test_attribution_without_progress_runs_no_rough_pass(monkeypatch):
    calls = []
    real = A.coarse_effects
    monkeypatch.setattr(A, "coarse_effects", lambda *a, **k: calls.append(1) or real(*a, **k))
    A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0, conv=FAST)
    assert calls == []


def test_a_stop_raised_during_the_fine_pass_ends_the_measurement_before_the_nulls(monkeypatch):
    def no_nulls(*_a, **_k):
        raise AssertionError("the nulls ran after the stop")
    monkeypatch.setattr(A, "_null_replicates", no_nulls)
    seen = []

    def stop_after_two(event):
        seen.append(event)
        if event["phase"] == "fine" and event["index"] == 1:
            raise Stop()
    with pytest.raises(Stop):
        A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0, conv=FAST,
                    progress=stop_after_two)
    assert [e["index"] for e in seen if e["phase"] == "fine"] == [0, 1]


def test_a_stop_raised_at_a_null_checkpoint_ends_the_replicates_there(monkeypatch):
    computed = []
    real = A.total_and_singles

    def counted(*args, **kwargs):
        computed.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(A, "total_and_singles", counted)

    def stop_at_three(event):
        if event["phase"] == "null" and event["done"] == 3:
            raise Stop()
    conv = dataclasses.replace(FAST, null_early_stop=False, sequential_luck=False)
    with pytest.raises(Stop):
        A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0, conv=conv,
                    progress=stop_at_three)
    assert len(computed) == 3, "the stop must land before the fourth replicate is computed"


def test_a_stop_raised_while_the_prompts_are_read_ends_before_any_block_or_null_is_reported(monkeypatch):
    def no_nulls(*_a, **_k):
        raise AssertionError("the nulls ran after the stop")
    monkeypatch.setattr(A, "_null_replicates", no_nulls)
    seen = []

    def stop_on_first_chunk(event):
        seen.append(event["phase"])
        if event["phase"] == "reading":
            raise Stop()
    conv = dataclasses.replace(FAST, sequential_prompts=True, prompt_chunk=7, prompt_min_share=0.0, min_prompts=1,
                               precision_target=0.0)
    with pytest.raises(Stop):
        A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0, conv=conv,
                    progress=stop_on_first_chunk)
    assert seen == ["coarse", "reading"]


# ------------------------------------------------- the whole run, on the stub model

PASSED = {"passed": True, "cases": {}}


def _stub_run(monkeypatch, tmp_path, **flags):
    monkeypatch.setattr(H, "load", lambda *_a, **_k: (StubModel(), StubTok(), dict(STUB_IDENTITY)))
    monkeypatch.setattr(H, "build_partitions", lambda *_a, **_k: (_parts(confirm=True), {"measure": {"n": 40}}))
    monkeypatch.setattr(A, "selftest", lambda **_k: PASSED)
    args = R.build_parser().parse_args(["stub", "--track", "t", "--out", str(tmp_path),
                                        "--n-measure", "40", "--batch", "8"])
    for key, value in flags.items():
        setattr(args, key, value)
    return args


def test_a_whole_run_writes_the_map_complete_with_both_arms_in_order(monkeypatch, tmp_path):
    args = _stub_run(monkeypatch, tmp_path)
    events = []
    R.run(args, log=lambda *_: None, progress=events.append)
    phases = [(e["phase"], e["arm"]) for e in events]
    assert phases[0] == ("coarse", "disjoint")
    assert ("arm", "disjoint") in phases and ("arm", "purity") in phases
    assert phases.index(("arm", "disjoint")) < phases.index(("coarse", "purity"))
    doc = json.loads((tmp_path / BM.FILE).read_text(encoding="utf-8"))
    assert doc["status"] == BM.COMPLETE
    assert all(record["fine_complete"] for record in doc["arms"].values())
    assert BM.summary(BM.load(tmp_path / BM.FILE), running=False)["status"] == BM.COMPLETE


def test_a_run_stopped_part_way_keeps_its_finished_blocks_and_is_marked_incomplete(monkeypatch, tmp_path):
    args = _stub_run(monkeypatch, tmp_path)

    def stop_early(event):
        if event["phase"] == "fine" and event["done"] == 2:
            raise Stop()
    with pytest.raises(Stop):
        R.run(args, log=lambda *_: None, progress=stop_early)
    doc = BM.load(tmp_path / BM.FILE)
    assert doc["status"] == BM.INCOMPLETE and doc["reason"] == BM.STOPPED_REASON
    assert len(doc["arms"]["disjoint"]["fine"]) == 2
    assert doc["arms"]["purity"]["fine"] == []


def test_a_stop_at_a_null_checkpoint_in_a_whole_run_is_kept_as_stopped(monkeypatch, tmp_path):
    args = _stub_run(monkeypatch, tmp_path)

    def stop_in_nulls(event):
        if event["phase"] == "null" and event["done"] == 1:
            raise Stop()
    with pytest.raises(Stop):
        R.run(args, log=lambda *_: None, progress=stop_in_nulls)
    doc = BM.load(tmp_path / BM.FILE)
    assert doc["status"] == BM.INCOMPLETE and doc["reason"] == BM.STOPPED_REASON
    assert doc["arms"]["purity"]["fine"] == []


def test_the_arm_passes_the_reading_and_null_checkpoints_on_tagged_with_its_arm():
    got = []
    send = R._arm_progress("purity", None, got.append)
    send({"phase": "reading", "done": 10, "total": 50})
    send({"phase": "null", "done": 3, "total": 24})
    assert got == [{"phase": "reading", "arm": "purity", "done": 10, "total": 50},
                   {"phase": "null", "arm": "purity", "done": 3, "total": 24}]


def test_a_run_that_crashes_part_way_names_the_failure_and_keeps_what_was_finished(monkeypatch, tmp_path):
    args = _stub_run(monkeypatch, tmp_path)

    def crash(event):
        if event["phase"] == "fine" and event["done"] == 1:
            raise RuntimeError("the readout fell over")
    with pytest.raises(RuntimeError):
        R.run(args, log=lambda *_: None, progress=crash)
    doc = BM.load(tmp_path / BM.FILE)
    assert doc["status"] == BM.INCOMPLETE
    assert doc["reason"].startswith("the measurement stopped (RuntimeError: the readout fell over")
    assert len(doc["arms"]["disjoint"]["fine"]) == 1


def test_a_reused_arm_is_restored_from_its_saved_blocks_and_not_measured_again(monkeypatch, tmp_path):
    args = _stub_run(monkeypatch, tmp_path)
    R.run(args, log=lambda *_: None)
    events = []
    R.run(args, log=lambda *_: None, progress=events.append)
    assert not [e for e in events if e["phase"] in ("coarse", "fine")]
    doc = BM.load(tmp_path / BM.FILE)
    assert doc["status"] == BM.COMPLETE
    assert all(len(record["fine"]) == doc["n_blocks"] for record in doc["arms"].values())


def test_an_arm_with_no_per_block_figures_is_skipped_and_the_map_still_completes(monkeypatch, tmp_path):
    args = _stub_run(monkeypatch, tmp_path)
    real = A.attribute

    def no_blocks_for_purity(subject, parts, **kwargs):
        result = real(subject, parts, **kwargs)
        if subject.arm == "purity":
            result = {**result, "blocks": []}
        return result
    monkeypatch.setattr(R.A, "attribute", no_blocks_for_purity)
    R.run(args, log=lambda *_: None, progress=lambda e: None)
    doc = BM.load(tmp_path / BM.FILE)
    assert doc["status"] == BM.COMPLETE
    assert "skipped" in doc["arms"]["purity"] and doc["arms"]["purity"]["fine"] == []
