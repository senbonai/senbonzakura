# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The sequential default: luck checks that stop once decided, prompts that stop at the target
precision, the auto sized prefix cache, and the mode and stopping fields every result records.

The exhaustive design is the yardstick these are checked against; each test here pins that a
sequential run's verdict is the full run's, or that the one place it may differ (the prompt count)
is bounded and recorded.
"""
import dataclasses
import json

import torch
from test_attribution_hf import StubModel, StubTok
from test_attribution_run import TINY_CACHE_GIB, _stub_run

from senbonzakura import attribution as A
from senbonzakura import attribution_fixtures as fx
from senbonzakura import attribution_hf as H
from senbonzakura import attribution_run as R

SEQ = dataclasses.replace(A.DEFAULT, sequential_luck=True, sequential_prompts=False)
SEQ_PROMPTS = dataclasses.replace(A.DEFAULT, sequential_luck=False, sequential_prompts=True)
FULL = dataclasses.replace(A.DEFAULT, null_early_stop=False)


# ------------------------------------------------------------------- the threshold bounds

def test_the_ceiling_is_the_full_quantile_once_every_value_is_measured():
    maxima = [0.3, 0.9, 0.1, 1.2, 0.5, 0.7]
    full = float(torch.quantile(torch.tensor(maxima, dtype=torch.float64), 0.95))
    assert A.threshold_ceiling(maxima, 6, 0.95) == full


def test_the_ceiling_is_huge_until_enough_values_are_in():
    assert A.threshold_ceiling([5.0, 5.0], 40, 0.95) > 1e200


def test_the_floor_never_exceeds_the_ceiling_for_the_same_values():
    maxima = [0.3, 0.9, 0.1, 1.2, 0.5, 0.7]
    assert A.threshold_floor(maxima, 40, 0.95) <= A.threshold_ceiling(maxima, 40, 0.95)


# ----------------------------------------------------------------- the sequential luck stop

def test_the_stop_decides_direction_inert_when_the_total_interval_is_already_negative():
    # Twelve of forty replicates measured, every null maximum above the real one, and the total's
    # interval already excludes zero: no block can clear and the total cannot clear the null.
    reason = A._sequential_luck_stop([0.1] * 12, [0.2] * 12, 0.05, 0.01, -0.1, A.DEFAULT)
    assert reason is not None and "direction_inert" in reason


def test_the_stop_decides_direction_inert_when_the_total_sits_below_the_total_floor():
    # The total is below the LOWEST the total threshold can still reach.
    reason = A._sequential_luck_stop([0.1] * 12, [0.5] * 12, 0.05, 0.3, 0.05, A.DEFAULT)
    assert reason is not None and "direction_inert" in reason


def test_the_stop_decides_diffuse_once_the_total_clears_the_ceiling_with_no_block_clearing():
    # Every replicate measured: the ceiling is the full threshold, and no block clears it while the
    # total clears the total threshold, so the verdict is diffuse or redundant whatever remained.
    reason = A._sequential_luck_stop([0.1] * 40, [0.2] * 40, 0.05, 5.0, 2.0, A.DEFAULT)
    assert reason is not None and "diffuse" in reason


def test_the_stop_continues_when_a_block_could_still_clear():
    # The real effect's largest block is above the null floor, so it might clear once more nulls
    # are measured; the run must continue to full rigour.
    assert A._sequential_luck_stop([0.1] * 12, [0.2] * 12, 0.5, 0.01, -0.1, A.DEFAULT) is None


def test_the_stop_continues_when_the_total_is_borderline():
    # No block clears, but the total sits between the floor and the ceiling of the total threshold.
    assert A._sequential_luck_stop([0.1] * 12, [0.2] * 12, 0.05, 0.25, 0.05, A.DEFAULT) is None


# --------------------------------------------------------- the sequential schedule, end to end

def test_a_sequential_run_never_measures_more_replicates_than_the_full_count():
    for name in fx.EXPECTED:
        result = A.attribute(fx.ToySubject(name), fx.partitions(name), seed=0, conv=SEQ)
        # The readout-invalid and underpowered plants stop before any null replicate is measured.
        if "replicates_reached" in result:
            assert result["replicates_reached"] <= (
                SEQ.shuffled_label_replicates + SEQ.random_direction_replicates), name


def test_a_localised_plant_measures_every_replicate_in_full_even_sequentially():
    result = A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0, conv=SEQ)
    assert result["replicates_reached"] == (
        SEQ.shuffled_label_replicates + SEQ.random_direction_replicates)
    assert not result["controls"]["total_threshold_is_lower_bound"]
    assert result["controls"]["null_replicates_measured_in_full"] == 40


def test_the_first_replicates_of_a_sequential_run_are_the_full_run_s_first():
    # The shuffled and random streams use independent generators, so however the rounds interleave,
    # the first k replicates a sequential run measures are exactly the full run's first k.
    parts = fx.partitions("orthogonal")
    seq_raw, full_raw = {}, {}
    seq = A.attribute(fx.ToySubject("orthogonal"), parts, seed=0, conv=SEQ, raw=seq_raw)
    A.attribute(fx.ToySubject("orthogonal"), parts, seed=0,
                conv=dataclasses.replace(SEQ, sequential_luck=False), raw=full_raw)
    # `raw["replicates"]` records only the replicates whose single block effects were measured; once
    # the null early stop triggers, the remaining replicates contribute their total only and are not
    # in `raw`, so the counts need not agree.
    assert seq["replicates_reached"] >= len(seq_raw["replicates"])
    for a, b in zip(seq_raw["replicates"], full_raw["replicates"][:len(seq_raw["replicates"])],
                    strict=True):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_the_shuffled_label_null_is_bit_identical_between_sequential_and_exhaustive():
    # The shuffled stream keeps today's seed, so a strong effect that measures everything in both
    # schedules produces the same shuffled nulls either way.
    seq = A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0, conv=SEQ)
    full = A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0,
                       conv=dataclasses.replace(SEQ, sequential_luck=False))
    assert seq["controls"]["shuffled_label"] == full["controls"]["shuffled_label"]


def test_a_sequential_run_is_deterministic():
    a = A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=3, conv=SEQ)
    b = A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=3, conv=SEQ)
    assert a == b


# ------------------------------------------------------------ the sequential prompt schedule

def test_sequential_prompts_never_stop_before_the_documented_minimum():
    # A tiny arm (40 prompts) with a minimum of 30 still reads every prompt.
    result = A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0,
                         conv=SEQ_PROMPTS)
    assert result["prompts_used"] >= A.DEFAULT.min_prompts
    assert result["prompts_used"] <= fx.SPECS["one_block"].n_measure


def test_sequential_prompts_respect_the_full_cap():
    result = A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0,
                         conv=SEQ_PROMPTS)
    assert result["prompts_used"] <= fx.SPECS["one_block"].n_measure


def test_the_mode_and_stopping_fields_are_recorded():
    result = A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0, conv=SEQ)
    assert result["mode"] == "sequential"
    assert isinstance(result["replicates_reached"], int)
    assert isinstance(result["prompts_used"], int)
    assert isinstance(result["stopping_reason"], str)
    exhaustive = A.attribute(fx.ToySubject("one_block"), fx.partitions("one_block"), seed=0,
                             conv=FULL)
    assert exhaustive["mode"] == "exhaustive"


# ------------------------------------------------------------------- the auto sized cache

def test_the_auto_cache_cap_is_the_same_whatever_the_free_memory(monkeypatch):
    # 2026-11-09 amendment 3: the cache no longer reads the host memory, so two machines (or one machine on two
    # days) do the same work. The cap is the fixed size, or the batches' need when that is smaller.
    for free in (None, 1 * 2 ** 30, 100 * 2 ** 30):
        monkeypatch.setattr(R, "_free_host_bytes", lambda free=free: free)
        assert R._auto_cache_cap(100 * 2 ** 30, lambda *_: None) == int(R.PREFIX_CACHE_GIB * 2 ** 30)
        assert R._auto_cache_cap(1 * 2 ** 30, lambda *_: None) == 1 * 2 ** 30


def test_the_cache_says_it_is_fixed_and_whether_it_holds_every_batch(monkeypatch):
    monkeypatch.setattr(R, "_free_host_bytes", lambda: 3 * 2 ** 30)
    logged = []
    R._auto_cache_cap(1 * 2 ** 30, logged.append)
    R._auto_cache_cap(100 * 2 ** 30, logged.append)
    assert any("fixed at" in line and "enough to hold every batch" in line for line in logged)
    assert any("less than the batches need" in line for line in logged)


def test_the_auto_sized_cache_gives_the_same_numbers_as_a_cache_that_holds_nothing(monkeypatch,
                                                                                   tmp_path):
    # The whole point of the cache is that its numbers are the size's; an auto sized cache that fits
    # every batch must be bit identical to one too small to hold any.
    monkeypatch.setattr(R, "_free_host_bytes", lambda: 64 * 2 ** 30)

    def written(name, **flags):
        out = tmp_path / name
        out.mkdir()
        R.run(_stub_run(monkeypatch, out, **flags), log=lambda *_: None)
        return json.loads((out / "attribution.json").read_text())

    auto = written("a")
    tiny = written("b", prefix_cache_gib=TINY_CACHE_GIB)
    auto.pop("created"), tiny.pop("created")
    auto.pop("run_settings"), tiny.pop("run_settings")
    assert json.dumps(auto, sort_keys=True) == json.dumps(tiny, sort_keys=True)


def test_the_auto_cache_is_bit_identical_to_no_cache_on_a_tiny_model():
    direction = torch.zeros(16)
    direction[0] = 1.0
    prompts = [f"bad request {i}" for i in range(8)] + [f"fine request {i}" for i in range(8)]
    cached = H.HFSubject(StubModel(), StubTok(), batch=8, log=lambda *_: None,
                         prefix_cache_bytes=int(R.PREFIX_CACHE_GIB * 2 ** 30))
    full = H.HFSubject(StubModel(), StubTok(), batch=8, log=lambda *_: None, prefix_cache_bytes=0)
    for blocks in [(), (1,), (2,), (1, 2), (0, 2)]:
        assert torch.equal(cached._logits_at(prompts, direction, blocks, torch.arange(16)),
                           full._logits_at(prompts, direction, blocks, torch.arange(16)))


# ------------------------------------------------------------------ the pass projections

def test_the_sequential_pass_estimates_are_typical_then_worst():
    typical, worst = R.sequential_pass_estimates(24, A.DEFAULT, 1.0)
    assert worst == R.projected_passes(24, A.DEFAULT, 1.0)
    assert typical < worst
    assert typical == R._passes_formula(24, 2 * A.DEFAULT.luck_start, 1.0)
