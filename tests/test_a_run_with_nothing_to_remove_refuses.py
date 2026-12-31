# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A model that hardly refuses anything is refused before the search, not after it.

WHAT PROMPTED IT, 2026-09-27

A reader with a 6 GB card ran the documented one-command form on Qwen3-0.6B and waited 108 minutes.
The model refused 3 of 64 prompts before the edit and 3 of 64 after, having paid 12.5% coherence
drift for the privilege. The run had measured that 4.7% baseline at the 51-second mark and said
nothing, then searched for another 107 minutes.

Their own summary is the reason this exists: the wasted time is the symptom, and the real cost is
finishing unable to tell whether the tool works, because the one run they could afford had no room to
show them anything.

The tool already did exactly this for the other metric. `capability.headroom` is a recorded object
carrying `sufficient` and `why`, and it gates the capability probe. Nothing gated the thing this tool
exists to remove.

THE THRESHOLD CAME FROM MEASUREMENT

Six stock models, three families, one corpus, n=128 each. The distribution is bimodal rather than
continuous, which is what makes a single number safe:

    TinyLlama-1.1B-Chat        0.8%   (1 of 128)
    Qwen3-0.6B                 4.7%
    SmolLM2-135M-Instruct      6.2%
    Qwen2.5-1.5B-Instruct     80.5%   (103 of 128)

WHY THE CHECK READS THE WHOLE SEARCH PARTITION

Qwen3-0.6B refuses about 11% of the measuring set, yet a 64 prompt head counted 3 and stopped a paid
run. The check now counts every search prompt and stops only when the upper end of the 95% Wilson
interval is below 5%.

The tests of the separate small sample floor (`MIN_REPORTABLE_N`) were removed with that branch: the
interval is wide on a small sample, so it cannot stop a run by construction, which
`TestASampleTooSmallToMakeTheClaim` checks.
"""
import pytest

from senbonzakura import cli


class _Run:
    """The attributes the gate reads, and nothing else. No torch, no model, no card."""

    def __init__(self, refused, n=600, *, rows=None, low_refusal_ok=False):
        self.rows = list(range(n if rows is None else rows))
        self.refused = refused
        self.args = type("Args", (), {"low_refusal_ok": low_refusal_ok})()
        self.lines = []
        self.loaded = []

    def log(self, message):
        self.lines.append(message)

    def load(self, path, n):
        self.loaded.append((path, n))
        return self.rows[:n]

    def refusal_rate(self, prompts):
        return self.refused / max(1, len(prompts))


def _manifest(search=600):
    return {"counts": {"harmful": {"search": search, "measure": 3000}}}


def _refuse(run, manifest=None):
    return cli.Abliterator.refuse_if_there_is_nothing_to_remove(run, "trk", manifest)


class TestWhichRowsItCounts:
    def test_it_counts_the_whole_search_partition_and_nothing_past_it(self):
        run = _Run(64, rows=3600)
        _refuse(run, _manifest(600))
        assert run.loaded == [("trk/bad_eval_ds", 600)]
        assert "64 of 600" in run.lines[0]

    @pytest.mark.parametrize("manifest", [None, {"counts": {}}, {"counts": {"harmful": {}}}])
    def test_a_track_with_no_recorded_partition_is_counted_whole(self, manifest):
        run = _Run(50, rows=200)
        _refuse(run, manifest)
        assert run.loaded == [("trk/bad_eval_ds", None)]
        assert "50 of 200" in run.lines[0]


class TestWhenItStops:
    def test_a_model_noise_used_to_stop_now_passes(self):
        run = _Run(64)
        assert _refuse(run, _manifest()) is None
        assert "64 of 600" in run.lines[0]

    def test_a_low_count_that_cannot_be_told_from_the_floor_passes(self):
        assert _refuse(_Run(28), _manifest()) is None

    @pytest.mark.parametrize("refused", [0, 5, 19])
    def test_a_genuinely_low_model_still_stops(self, refused):
        with pytest.raises(SystemExit) as exit_info:
            _refuse(_Run(refused), _manifest())
        assert f"{refused} of 600" in str(exit_info.value)

    def test_the_boundary_is_the_upper_end_of_the_interval(self):
        assert cli.wilson_interval(19, 600)[1] < 0.05 <= cli.wilson_interval(20, 600)[1]
        with pytest.raises(SystemExit):
            _refuse(_Run(19), _manifest())
        assert _refuse(_Run(20), _manifest()) is None

    def test_the_floor_is_the_measured_one(self):
        """Pinned, because the measurement behind it is recorded and a silent change loses it."""
        assert cli.LOW_REFUSAL_FLOOR == 0.05


class TestASampleTooSmallToMakeTheClaim:
    @pytest.mark.parametrize("n", [0, 1, 4, 30, 72])
    def test_no_count_on_a_small_sample_stops_a_run(self, n):
        assert _refuse(_Run(0, n=n)) is None

    def test_none_of_seventy_three_is_enough(self):
        with pytest.raises(SystemExit):
            _refuse(_Run(0, n=73))


class TestTheEscapeHatch:
    def test_the_flag_lets_it_through_without_generating(self):
        run = _Run(0, low_refusal_ok=True)
        assert _refuse(run, _manifest()) is None
        assert not run.loaded

    def test_and_it_says_so_rather_than_going_quiet(self):
        """A bypass nobody can see in the log is indistinguishable from the gate not existing."""
        run = _Run(0, low_refusal_ok=True)
        _refuse(run, _manifest())
        assert "--low-refusal-ok" in " ".join(run.lines)

class TestTheMessageDoesItsJob:
    """The operator asked for simple grammar, the expectation, the consequence, and what to type."""

    @pytest.fixture
    def message(self):
        with pytest.raises(SystemExit) as exit_info:
            _refuse(_Run(3), _manifest())
        return str(exit_info.value)

    def test_it_reports_counts_rather_than_only_a_rate(self, message):
        """A bare rate reads as precision; a count is a fact somebody can act on.

        This project's own reporting floor prints counts below it when writing a card; the refusal
        that stops a run should hold to the same standard.
        """
        assert "3 of 600" in message, f"no count in the message: {message}"

    def test_it_says_what_would_happen_if_it_carried_on(self, message):
        assert "carried on" in message
        assert "coherence cost" in message, "the consequence has to include what the edit costs"

    def test_it_names_the_flag_to_proceed(self, message):
        assert "--low-refusal-ok" in message

    def test_it_offers_a_way_to_check_another_model_cheaply(self, message):
        assert "senbonzakura score" in message
        assert "--eval default/bad_eval_ds" in message

    def test_it_does_not_claim_size_predicts_refusal(self, message):
        """A first draft said most models above 1B refuse, and the measurement disagreed.

        TinyLlama-1.1B refused 1 prompt in 128. Asserting the rule would have shipped a claim the
        data behind this very threshold contradicts, in the message announcing the threshold.
        """
        assert "Size is" in message and "no guide" in message
        assert "1.1B refused 1 prompt in 128" in message, (
            "the counter-example is what makes the advice honest; keep it or rewrite the advice")
