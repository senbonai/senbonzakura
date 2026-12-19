# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The effective block count comes with an interval, from the same bootstrap draws as the block intervals.

The interval is what the pre-registration amendment of 2026-11-09 uses as its tolerance, so each
piece of it is pinned here: the batch formula agrees with the point formula row by row, a draw with
no positive effect counts every block, the interval reaches the verdict JSON and the reason text,
and a real run carries it.
"""
import pytest
import torch

from senbonzakura import attribution as A
from senbonzakura import attribution_fixtures as fx


def _per_row_point(boot):
    return torch.tensor([A.effective_blocks(row) for row in boot], dtype=torch.float64)


def test_the_batch_formula_agrees_with_the_point_formula_on_every_row():
    gen = torch.Generator().manual_seed(3)
    boot = torch.randn(200, 9, generator=gen, dtype=torch.float64) * 0.3 + 0.1
    expected = _per_row_point(boot)
    lo, hi = A.effective_blocks_interval(boot, 0.05)
    q_lo, q_hi = torch.quantile(expected, torch.tensor([0.025, 0.975], dtype=torch.float64))
    assert lo == pytest.approx(float(q_lo), abs=1e-9)
    assert hi == pytest.approx(float(q_hi), abs=1e-9)


def test_a_draw_with_no_positive_effect_counts_every_block():
    boot = torch.full((50, 6), -0.2, dtype=torch.float64)
    lo, hi = A.effective_blocks_interval(boot, 0.05)
    assert lo == pytest.approx(6.0) and hi == pytest.approx(6.0)


def test_one_block_carrying_everything_gives_an_interval_at_one():
    boot = torch.zeros(80, 5, dtype=torch.float64)
    boot[:, 2] = 1.0
    lo, hi = A.effective_blocks_interval(boot, 0.05)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_the_interval_widens_when_the_draws_spread_more():
    gen = torch.Generator().manual_seed(4)
    base = torch.rand(400, 8, generator=gen, dtype=torch.float64) + 0.05
    tight_lo, tight_hi = A.effective_blocks_interval(base * 0.2 + base.mean(1, keepdim=True) * 0.8, 0.05)
    wide_lo, wide_hi = A.effective_blocks_interval(base, 0.05)
    assert (wide_hi - wide_lo) > (tight_hi - tight_lo)


def test_the_reason_text_carries_the_interval_and_its_level(runs_for_reason):
    ev = {**runs_for_reason["evidence"], "n_eff": 4.0, "n_eff_interval": [3.5, 4.6], "exceeding": []}
    status, reason = A.classify(ev, A.DEFAULT, fx.N_BLOCKS)
    phrase = f"shared as if by 4.0 of {fx.N_BLOCKS} blocks (95% interval 3.5 to 4.6)."
    assert status == A.DIFFUSE
    assert phrase in reason
    localised = {**ev, "exceeding": [3], "n_eff": 4.0, "reliability": 1.0}
    status, reason = A.classify(localised, A.DEFAULT, fx.N_BLOCKS)
    assert status == A.LOCALISED
    assert phrase in reason


def test_a_real_run_reports_an_interval_that_brackets_its_own_bounds():
    subject = fx.ToySubject("spread")
    out = A.attribute(subject, fx.partitions("spread"), seed=0)
    lo, hi = out["evidence"]["n_eff_interval"]
    assert lo <= hi
    assert out["concentration"]["effective_blocks_interval"] == [lo, hi]
    assert out["concentration"]["interval_level"] == pytest.approx(0.95)
    assert f"({round(0.95 * 100)}% interval {lo:.1f} to {hi:.1f})" in out["status_reason"]


@pytest.fixture(scope="module")
def runs_for_reason():
    subject = fx.ToySubject("spread")
    return {"evidence": A.attribute(subject, fx.partitions("spread"), seed=0)["evidence"]}
