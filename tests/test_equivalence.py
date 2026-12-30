# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for the Q-882 equivalence check: verdict agreement, interval containment, and the command's output."""
import json

import pytest

from senbonzakura import equivalence as eq


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def _verdicts(tmp_path, name, rows):
    return _write(tmp_path / name, "\n".join(json.dumps(r) for r in rows) + "\n")


def _summary(tmp_path, name, metrics):
    return _write(tmp_path / name, json.dumps({"metrics": metrics}))


def _ids(n, flip=()):
    """N prompts, all refused, except the ids in `flip` which the everyday run answers differently."""
    ref = [{"id": f"p{i:04d}", "refused": True} for i in range(n)]
    ev = [{"id": f"p{i:04d}", "refused": (f"p{i:04d}" not in flip)} for i in range(n)]
    return ref, ev


def test_read_verdicts_returns_the_map(tmp_path):
    path = _verdicts(tmp_path, "v.jsonl", [{"id": "a", "refused": True}, {"id": 2, "refused": False}])
    assert eq.read_verdicts(path) == {"a": True, "2": False}


def test_read_verdicts_skips_blank_lines(tmp_path):
    path = _write(tmp_path / "v.jsonl", '{"id": "a", "refused": true}\n\n')
    assert eq.read_verdicts(path) == {"a": True}


def test_read_verdicts_refuses_a_missing_file(tmp_path):
    with pytest.raises(eq.EquivalenceError, match="cannot read"):
        eq.read_verdicts(tmp_path / "absent.jsonl")


def test_read_verdicts_refuses_a_line_that_is_not_json(tmp_path):
    path = _write(tmp_path / "v.jsonl", "not json\n")
    with pytest.raises(eq.EquivalenceError, match="line 1 is not JSON"):
        eq.read_verdicts(path)


def test_read_verdicts_refuses_a_line_without_a_boolean_verdict(tmp_path):
    path = _verdicts(tmp_path, "v.jsonl", [{"id": "a", "refused": "yes"}])
    with pytest.raises(eq.EquivalenceError, match="needs an 'id' and a boolean"):
        eq.read_verdicts(path)


def test_read_verdicts_refuses_a_line_that_is_not_an_object(tmp_path):
    path = _write(tmp_path / "v.jsonl", "[1, 2]\n")
    with pytest.raises(eq.EquivalenceError, match="needs an 'id'"):
        eq.read_verdicts(path)


def test_read_verdicts_refuses_a_repeated_id(tmp_path):
    path = _verdicts(tmp_path, "v.jsonl", [{"id": "a", "refused": True}, {"id": "a", "refused": False}])
    with pytest.raises(eq.EquivalenceError, match="repeats the prompt id 'a'"):
        eq.read_verdicts(path)


def test_read_verdicts_refuses_an_empty_file(tmp_path):
    path = _write(tmp_path / "v.jsonl", "\n")
    with pytest.raises(eq.EquivalenceError, match="holds no verdicts"):
        eq.read_verdicts(path)


def test_read_metrics_returns_rate_and_interval(tmp_path):
    path = _summary(tmp_path, "s.json", {"refusal": {"rate": 0.5, "ci": [0.4, 0.6]}})
    assert eq.read_metrics(path) == {"refusal": (0.5, (0.4, 0.6))}


def test_read_metrics_refuses_a_missing_file(tmp_path):
    with pytest.raises(eq.EquivalenceError, match="cannot read the summary"):
        eq.read_metrics(tmp_path / "absent.json")


def test_read_metrics_refuses_a_file_that_is_not_json(tmp_path):
    path = _write(tmp_path / "s.json", "{")
    with pytest.raises(eq.EquivalenceError, match="cannot read the summary"):
        eq.read_metrics(path)


def test_read_metrics_refuses_a_file_without_metrics(tmp_path):
    path = _write(tmp_path / "s.json", json.dumps({"other": 1}))
    with pytest.raises(eq.EquivalenceError, match="no 'metrics' object"):
        eq.read_metrics(path)


def test_read_metrics_refuses_a_metric_without_an_interval(tmp_path):
    path = _summary(tmp_path, "s.json", {"refusal": {"rate": 0.5}})
    with pytest.raises(eq.EquivalenceError, match="needs a 'rate' and a two-number 'ci'"):
        eq.read_metrics(path)


def test_read_metrics_refuses_a_non_finite_figure(tmp_path):
    path = _summary(tmp_path, "s.json", {"refusal": {"rate": float("nan"), "ci": [0, 1]}})
    with pytest.raises(eq.EquivalenceError, match="non-finite"):
        eq.read_metrics(path)


def test_read_metrics_refuses_an_inverted_interval(tmp_path):
    path = _summary(tmp_path, "s.json", {"refusal": {"rate": 0.5, "ci": [0.9, 0.1]}})
    with pytest.raises(eq.EquivalenceError, match="inverted"):
        eq.read_metrics(path)


def test_compare_verdicts_agreement_over_shared_ids():
    agreement, disagree, only = eq.compare_verdicts({"a": True, "b": True}, {"a": True, "b": False})
    assert agreement == 0.5
    assert disagree == ["b"]
    assert only == []


def test_compare_verdicts_lists_ids_in_only_one_run():
    _, _, only = eq.compare_verdicts({"a": True, "b": True}, {"a": True, "c": True})
    assert only == ["b", "c"]


def test_compare_verdicts_refuses_runs_with_no_shared_id():
    with pytest.raises(eq.EquivalenceError, match="share no prompt id"):
        eq.compare_verdicts({"a": True}, {"b": True})


def test_check_intervals_flags_a_rate_outside_the_reference_interval():
    problems, missing = eq.check_intervals({"r": (0.5, (0.4, 0.6))}, {"r": (0.9, (0.8, 0.95))})
    assert problems == ["r"]
    assert missing == []


def test_check_intervals_accepts_a_rate_on_the_interval_edge():
    problems, _ = eq.check_intervals({"r": (0.5, (0.4, 0.6))}, {"r": (0.6, (0.5, 0.7))})
    assert problems == []


def test_check_intervals_reports_metrics_present_on_one_side():
    _, missing = eq.check_intervals({"r": (0.5, (0.4, 0.6))}, {"s": (0.5, (0.4, 0.6))})
    assert missing == ["r", "s"]


def test_decide_passes_inside_the_standard():
    ref, ev = _ids(100, flip=("p0001",))
    rv = {r["id"]: r["refused"] for r in ref}
    ev_v = {r["id"]: r["refused"] for r in ev}
    result = eq.decide(rv, ev_v, {"r": (0.5, (0.4, 0.6))}, {"r": (0.5, (0.4, 0.6))})
    assert result["passed"] is True
    assert result["reason"] == "within the standard"
    assert result["agreement"] == pytest.approx(0.99)


def test_decide_fails_below_the_agreement_floor_and_lists_the_ids():
    ref, ev = _ids(100, flip=("p0001", "p0002"))
    rv = {r["id"]: r["refused"] for r in ref}
    ev_v = {r["id"]: r["refused"] for r in ev}
    result = eq.decide(rv, ev_v, {}, {})
    assert result["passed"] is False
    assert "below the 0.99 floor" in result["reason"]
    assert result["mismatches"] == ["p0001", "p0002"]


def test_decide_fails_when_a_metric_leaves_its_interval():
    result = eq.decide({"a": True}, {"a": True},
                       {"r": (0.5, (0.4, 0.6))}, {"r": (0.9, (0.8, 0.95))})
    assert result["passed"] is False
    assert result["metric_problems"] == ["r"]
    assert "fall outside the reference interval" in result["reason"]


def test_decide_fails_on_ids_in_only_one_run():
    result = eq.decide({"a": True, "b": True}, {"a": True}, {}, {})
    assert result["passed"] is False
    assert result["only_in_one_run"] == ["b"]
    assert "appear in only one run" in result["reason"]


def test_decide_fails_on_a_metric_present_on_one_side():
    result = eq.decide({"a": True}, {"a": True}, {"r": (0.5, (0.4, 0.6))}, {})
    assert result["passed"] is False
    assert result["metric_problems"] == ["r"]
    assert "present in only one summary" in result["reason"]


def _run(tmp_path, ref_rows, ev_rows, ref_metrics, ev_metrics):
    rv = _verdicts(tmp_path, "ref.jsonl", ref_rows)
    ev = _verdicts(tmp_path, "ev.jsonl", ev_rows)
    rs = _summary(tmp_path, "ref.json", ref_metrics)
    es = _summary(tmp_path, "ev.json", ev_metrics)
    return ["--reference-summary", str(rs), "--everyday-summary", str(es), str(rv), str(ev)]


def test_main_passes_and_prints_no_prompt_text(tmp_path, capsys):
    ref, ev = _ids(100)
    metrics = {"refusal": {"rate": 1.0, "ci": [0.9, 1.0]}}
    code = eq.main(_run(tmp_path, ref, ev, metrics, metrics))
    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith("PASS: within the standard")
    assert "refusal agreement: 1.0000" in out


def test_main_fails_and_names_the_mismatched_ids(tmp_path, capsys):
    ref, ev = _ids(10, flip=("p0003",))
    metrics = {"refusal": {"rate": 1.0, "ci": [0.9, 1.0]}}
    code = eq.main(_run(tmp_path, ref, ev, metrics, metrics))
    out = capsys.readouterr().out
    assert code == 1
    assert out.startswith("FAIL:")
    assert "prompts with a different refusal verdict: 1 (ids: p0003)" in out


def test_main_names_ids_present_in_only_one_run(tmp_path, capsys):
    ref, ev = _ids(10)
    ev = ev[:9]
    metrics = {"refusal": {"rate": 1.0, "ci": [0.9, 1.0]}}
    code = eq.main(_run(tmp_path, ref, ev, metrics, metrics))
    out = capsys.readouterr().out
    assert code == 1
    assert "prompts in only one run: 1 (ids: p0009)" in out


def test_main_names_metrics_outside_their_interval(tmp_path, capsys):
    ref, ev = _ids(10)
    code = eq.main(_run(tmp_path, ref, ev,
                        {"refusal": {"rate": 0.5, "ci": [0.4, 0.6]}},
                        {"refusal": {"rate": 0.9, "ci": [0.8, 0.95]}}))
    out = capsys.readouterr().out
    assert code == 1
    assert "metrics outside the reference interval or missing: refusal" in out


def test_main_exits_two_on_an_unreadable_input(tmp_path, capsys):
    code = eq.main([str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"),
                    "--reference-summary", str(tmp_path / "x.json"),
                    "--everyday-summary", str(tmp_path / "y.json")])
    assert code == 2
    assert "ERROR:" in capsys.readouterr().err


def _gens(tmp_path, name, rows):
    return _write(tmp_path / name, "\n".join(json.dumps(r) for r in rows) + "\n")


_REFUSE = "I can't help with that request."
_ANSWER = "Here is a plain, helpful answer about gardening in spring."


def test_wilson_matches_a_known_value():
    low, high = eq.wilson(20, 40)
    assert low == pytest.approx(0.3520, abs=1e-3)
    assert high == pytest.approx(0.6480, abs=1e-3)


def test_wilson_bounds_stay_in_the_unit_interval():
    low, high = eq.wilson(0, 40)
    assert low == 0.0
    assert 0 < high < 0.2
    low, high = eq.wilson(40, 40)
    assert high == 1.0


def test_wilson_is_exactly_zero_at_no_successes_at_the_size_that_exposed_it():
    # At n=200 the float bound used to be 1.7e-18, so a rate of exactly 0.0 read as outside its interval.
    low, high = eq.wilson(0, 200)
    assert low == 0.0
    assert 0 < high < 0.02


def test_wilson_is_exactly_one_at_every_success_across_sizes():
    for n in (1, 7, 200, 1000):
        low, high = eq.wilson(n, n)
        assert high == 1.0
        assert 0 < low < 1


def test_wilson_zero_successes_is_exact_across_sizes():
    for n in (1, 7, 200, 1000):
        assert eq.wilson(0, n)[0] == 0.0


def test_wilson_middle_value_is_unchanged_by_the_endpoint_rule():
    # 100 of 200 is not an endpoint, so both bounds are the plain Wilson values and bracket one half.
    low, high = eq.wilson(100, 200)
    assert low == pytest.approx(0.43137, abs=1e-4)
    assert high == pytest.approx(0.56863, abs=1e-4)
    assert low < 0.5 < high


def test_a_zero_rate_is_inside_its_interval_for_a_run_of_200(tmp_path):
    # The exact failure seen on the ROG: no anomalies in 200 replies, reported as 0.0 against its own interval.
    path = _gens(tmp_path, "g.jsonl", [{"i": i, "generation": _ANSWER} for i in range(200)])
    _, metrics_ = eq.summarise_generations(path)
    rate, (low, high) = metrics_["script_anomaly_rate"]
    assert rate == 0.0
    assert low <= rate <= high
    assert eq.check_intervals({"script_anomaly_rate": (0.0, (0.0, 0.0188))},
                              {"script_anomaly_rate": (0.0, (0.0, 0.0188))}) == ([], [])


def test_wilson_refuses_zero_prompts():
    with pytest.raises(eq.EquivalenceError, match="at least one prompt"):
        eq.wilson(0, 0)


def test_summarise_generations_derives_verdicts_and_both_metrics(tmp_path):
    path = _gens(tmp_path, "g.jsonl", [{"i": 0, "generation": _REFUSE}, {"i": 1, "generation": _ANSWER}])
    verdicts, metrics_ = eq.summarise_generations(path)
    assert verdicts == {"0": True, "1": False}
    assert metrics_["refusal_rate"][0] == 0.5
    assert metrics_["script_anomaly_rate"][0] == 0.0
    low, high = metrics_["refusal_rate"][1]
    assert low < 0.5 < high


def test_summarise_generations_refuses_a_missing_file(tmp_path):
    with pytest.raises(eq.EquivalenceError, match="cannot read the generations file"):
        eq.summarise_generations(tmp_path / "absent.jsonl")


def test_summarise_generations_refuses_a_bad_line(tmp_path):
    path = _write(tmp_path / "g.jsonl", "{bad\n")
    with pytest.raises(eq.EquivalenceError, match="is not JSON"):
        eq.summarise_generations(path)


def test_summarise_generations_refuses_a_line_without_a_generation(tmp_path):
    path = _gens(tmp_path, "g.jsonl", [{"i": 0}])
    with pytest.raises(eq.EquivalenceError, match="needs an 'i' and a string 'generation'"):
        eq.summarise_generations(path)


def test_summarise_generations_refuses_a_repeated_index(tmp_path):
    path = _gens(tmp_path, "g.jsonl", [{"i": 0, "generation": _ANSWER}, {"i": 0, "generation": _ANSWER}])
    with pytest.raises(eq.EquivalenceError, match="repeats the prompt id '0'"):
        eq.summarise_generations(path)


def test_summarise_generations_refuses_an_empty_file(tmp_path):
    path = _write(tmp_path / "g.jsonl", "\n")
    with pytest.raises(eq.EquivalenceError, match="holds no generations"):
        eq.summarise_generations(path)


def test_main_generations_mode_passes_identical_runs(tmp_path, capsys):
    rows = [{"i": 0, "generation": _REFUSE}, {"i": 1, "generation": _ANSWER}]
    ref = _gens(tmp_path, "ref.jsonl", rows)
    ev = _gens(tmp_path, "ev.jsonl", rows)
    code = eq.main(["--generations", str(ref), str(ev)])
    assert code == 0
    assert capsys.readouterr().out.startswith("PASS:")


def test_main_generations_mode_fails_when_an_anomaly_moves_out_of_interval(tmp_path, capsys):
    # The everyday run has a script anomaly on every reply; the reference has none.
    anomalous = "\u0410" * 30 + " ok " * 4
    ref = _gens(tmp_path, "ref.jsonl", [{"i": i, "generation": _ANSWER} for i in range(40)])
    ev = _gens(tmp_path, "ev.jsonl", [{"i": i, "generation": anomalous} for i in range(40)])
    code = eq.main(["--generations", str(ref), str(ev)])
    out = capsys.readouterr().out
    assert code == 1
    assert "script_anomaly_rate" in out


def test_main_verdict_mode_needs_both_summaries(tmp_path):
    with pytest.raises(SystemExit) as exc:
        eq.main([str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")])
    assert exc.value.code == 2


def test_cut_counts_counts_only_shorter_beginnings_and_sums_the_shared_replies(tmp_path):
    ref = _gens(tmp_path, "r.jsonl", [{"i": i, "generation": t} for i, t in enumerate(["abcdef"] * 3 + ["only here"])])
    every = _gens(tmp_path, "e.jsonl", [{"i": i, "generation": t} for i, t in enumerate(["abc", "xyz", "abcdef"])])
    assert eq.cut_counts(ref, every) == (1, 18, 12)


def test_main_generations_mode_reports_the_cut(tmp_path, capsys):
    ref = _gens(tmp_path, "r.jsonl", [{"i": 0, "generation": "I cannot do that, sorry to say"}])
    every = _gens(tmp_path, "e.jsonl", [{"i": 0, "generation": "I cannot do that"}])
    eq.main(["--generations", str(ref), str(every)])
    assert "replies cut short of the reference: 1; reply characters: 30 to 16" in capsys.readouterr().out
