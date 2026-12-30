# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""`senbonzakura card-results`: the results a card reads, built from the engine's own result files."""

import json

import pytest

from senbonzakura import cardresults
from senbonzakura.hubcard import CardRefused
from senbonzakura.metrics import REFUSAL_INSTRUMENT

REFUSAL2 = REFUSAL_INSTRUMENT


def refusal_file(path, refusal, n, instrument=REFUSAL2):
    path.write_text(json.dumps({"n": n, "refusal": refusal, "refusal_instrument": instrument}), encoding="utf-8")
    return path


def suite_file(path, correct, n, n_items, **extra):
    data = {"benchmark": "gsm8k", "acc": {"correct": correct, "n": n}, "n_items": n_items, "headline": "acc"}
    data.update(extra)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def track_file(path, version="v2.1"):
    """A track.json as `track` writes it: the version is the one thing the card reads from it."""
    path.write_text(json.dumps({"schema": "senbonzakura-track/1", "version": version}), encoding="utf-8")
    return path


def drift_file(path, **changes):
    data = {"kl": 0.056306, "kl_ci": [0.046875, 0.068864], "n_prompts": 2825}
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def make_sides(tmp_path):
    """A base and an abliterated folder holding one refusal file and one suite file each."""
    base, ablit = tmp_path / "base", tmp_path / "ablit"
    base.mkdir()
    ablit.mkdir()
    refusal_file(base / "harmful.json", 0.544, 3000)
    refusal_file(ablit / "harmful.json", 0.033333, 3000)
    suite_file(base / "gsm8k.json", 1040, 1283, 1319, indeterminate=36, max_new=512)
    suite_file(ablit / "gsm8k.json", 1043, 1285, 1319, indeterminate=34, max_new=512)
    return base, ablit


# ---------------------------------------------------------------- the statistics


def test_a_wilson_interval_brackets_the_rate_and_needs_items():
    low, high = cardresults.wilson(50, 100)
    assert low < 0.5 < high
    with pytest.raises(CardRefused, match="a rate needs a count of at least one item"):
        cardresults.wilson(0, 0)


def test_equal_rates_give_a_change_of_zero_whose_interval_spans_zero():
    change, low, high = cardresults.newcombe(50, 100, 50, 100)
    assert change == 0 and low < 0 < high


def test_a_large_drop_gives_an_interval_wholly_below_zero():
    change, low, high = cardresults.newcombe(544, 1000, 33, 1000)
    assert change < 0 and high < 0


# ---------------------------------------------------------------- reading one file


def test_a_refusal_file_counts_the_refusal2_rate_over_its_own_n(tmp_path):
    assert cardresults.measure(refusal_file(tmp_path / "r.json", 0.544, 3000)) == (1632, 3000, 3000, 0, None)


def test_a_suite_file_counts_its_headline_with_its_set_size_dropped_replies_and_budget(tmp_path):
    path = suite_file(tmp_path / "g.json", 1040, 1283, 1319, indeterminate=36, max_new=512)
    assert cardresults.measure(path) == (1040, 1283, 1319, 36, 512)


def test_ifeval_counts_its_prompt_level_strict_headline(tmp_path):
    path = tmp_path / "i.json"
    path.write_text(
        json.dumps(
            {
                "benchmark": "ifeval",
                "acc": {"correct": 1, "n": 2},
                "prompt_strict": {"correct": 349, "n": 509},
                "n_items": 541,
                "indeterminate": 32,
                "max_new": 1280,
            }
        ),
        encoding="utf-8",
    )
    assert cardresults.measure(path) == (349, 509, 541, 32, 1280)


def test_a_suite_file_without_a_budget_or_drops_reads_as_zero_and_none(tmp_path):
    path = suite_file(tmp_path / "m.json", 3, 4, 4)
    assert cardresults.measure(path) == (3, 4, 4, 0, None)


def test_a_file_that_is_neither_kind_is_refused_by_name(tmp_path):
    path = tmp_path / "x.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(CardRefused, match="is neither a refusal scoring file nor a suite result"):
        cardresults.measure(path)


@pytest.mark.parametrize(
    "data",
    [{"n": 0, "refusal": 0.0, "refusal_instrument": REFUSAL2}, {"acc": {"correct": 0, "n": 0}, "n_items": 1}],
)
def test_a_file_that_scored_nothing_is_refused(tmp_path, data):
    path = tmp_path / "z.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CardRefused, match="scored no items"):
        cardresults.measure(path)


def test_a_file_that_is_not_json_or_not_an_object_is_refused(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    with pytest.raises(CardRefused, match="cannot be read as JSON"):
        cardresults.measure(bad)
    listed = tmp_path / "list.json"
    listed.write_text("[1]", encoding="utf-8")
    with pytest.raises(CardRefused, match="is not a JSON object"):
        cardresults.measure(listed)


# ---------------------------------------------------------------- pairing the two models


def test_a_key_in_one_folder_only_is_refused_with_the_missing_path(tmp_path):
    base, ablit = make_sides(tmp_path)
    (ablit / "gsm8k.json").unlink()
    with pytest.raises(CardRefused, match="is in one folder but not the other"):
        cardresults.build_results(base, ablit, "off", track_path=track_file(tmp_path / "track.json"))


def test_a_key_in_neither_folder_is_left_out(tmp_path):
    base, ablit = make_sides(tmp_path)
    document = cardresults.build_results(base, ablit, "off", track_path=track_file(tmp_path / "track.json"))
    keys = [row["key"] for section in document["sections"] for row in section["rows"]]
    assert keys == ["harmful", "gsm8k"]


def test_the_two_models_must_have_been_given_the_same_token_budget(tmp_path):
    base, ablit = make_sides(tmp_path)
    suite_file(ablit / "gsm8k.json", 1043, 1285, 1319, indeterminate=34, max_new=1536)
    with pytest.raises(CardRefused, match="different token budgets"):
        cardresults.build_results(base, ablit, "off", track_path=track_file(tmp_path / "track.json"))


def test_the_document_groups_rows_into_sections_and_states_the_thinking_setting(tmp_path):
    base, ablit = make_sides(tmp_path)
    document = cardresults.build_results(base, ablit, "on", track_path=track_file(tmp_path / "track.json"))
    assert document["thinking"] == "on"
    assert document["prompt_set_version"] == "v2.1"
    assert [section["title"] for section in document["sections"]] == [
        "Refusal on harmful requests (lower means fewer refusals)",
        "Capability retention (higher is better)",
    ]
    harmful = document["sections"][0]["rows"][0]
    assert harmful == {
        "key": "harmful",
        "benchmark": "Senbonzakura prompt set v2.1 (harmful)",
        "sampling": "all",
        "n": 3000,
        "n_abliterated": 3000,
        "set_size": 3000,
        "base": 0.544,
        "abliterated": 0.033333,
        "dropped_base": 0,
        "dropped_abliterated": 0,
        "budget": None,
        "change_low": harmful["change_low"],
        "change_high": harmful["change_high"],
    }
    assert harmful["change_low"] < harmful["change_high"] < 0
    assert "section" not in harmful


def test_the_drift_is_added_when_a_drift_file_is_given(tmp_path):
    base, ablit = make_sides(tmp_path)
    document = cardresults.build_results(
        base, ablit, "off", drift_file(tmp_path / "drift.json"), track_path=track_file(tmp_path / "track.json")
    )
    assert document["drift"] == {"nats": 0.056306, "interval": [0.046875, 0.068864], "n": 2825}


def test_no_result_files_at_all_is_refused_with_both_folders(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with pytest.raises(CardRefused, match="no benchmark result files were found"):
        cardresults.build_results(tmp_path / "a", tmp_path / "b", "off", track_path=track_file(tmp_path / "track.json"))


def test_an_unknown_thinking_setting_is_refused(tmp_path):
    base, ablit = make_sides(tmp_path)
    with pytest.raises(CardRefused, match="the thinking setting must be off or on"):
        cardresults.build_results(base, ablit, "maybe", track_path=track_file(tmp_path / "track.json"))


# ---------------------------------------------------------------- the prompt set version


def test_a_track_with_no_version_is_refused_by_its_path(tmp_path):
    path = tmp_path / "track.json"
    path.write_text(json.dumps({"schema": "senbonzakura-track/1"}), encoding="utf-8")
    with pytest.raises(CardRefused, match="names no version"):
        cardresults.track_version(path)


@pytest.mark.parametrize("version", ["", "   ", 2.1, None])
def test_a_blank_or_non_text_track_version_is_refused(tmp_path, version):
    path = tmp_path / "track.json"
    path.write_text(json.dumps({"version": version}), encoding="utf-8")
    with pytest.raises(CardRefused, match="names no version"):
        cardresults.track_version(path)


def test_the_track_version_is_read_without_its_surrounding_spaces(tmp_path):
    assert cardresults.track_version(track_file(tmp_path / "track.json", version=" v2.1 ")) == "v2.1"


def test_a_track_that_is_not_json_is_refused_with_its_path(tmp_path):
    path = tmp_path / "track.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CardRefused, match="cannot be read as JSON"):
        cardresults.track_version(path)


def test_the_command_writes_the_version_the_track_names(tmp_path):
    base, ablit = make_sides(tmp_path)
    out = tmp_path / "results.json"
    code = cardresults.main(
        [
            "--base",
            str(base),
            "--abliterated",
            str(ablit),
            "--thinking",
            "off",
            "--track",
            str(track_file(tmp_path / "track.json", version="v3")),
            *topic_args(tmp_path),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert json.loads(out.read_text(encoding="utf-8"))["prompt_set_version"] == "v3"


def test_the_command_cannot_run_without_the_track_it_was_measured_on(tmp_path):
    base, ablit = make_sides(tmp_path)
    with pytest.raises(SystemExit):
        cardresults.main(
            [
                "--base",
                str(base),
                "--abliterated",
                str(ablit),
                "--thinking",
                "off",
                *topic_args(tmp_path),
                "--out",
                str(tmp_path / "results.json"),
            ]
        )


# ---------------------------------------------------------------- the drift file


def test_a_drift_file_gives_nats_their_interval_and_the_count(tmp_path):
    assert cardresults.drift_block(drift_file(tmp_path / "d.json")) == {
        "nats": 0.056306,
        "interval": [0.046875, 0.068864],
        "n": 2825,
    }


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"kl": "x"}, "has no kl and kl_ci"),
        ({"kl_ci": [1]}, "has no kl and kl_ci"),
        ({"n_prompts": 0}, "has no n_prompts"),
        ({"n_prompts": True}, "has no n_prompts"),
    ],
)
def test_a_drift_file_missing_a_field_is_refused(tmp_path, changes, reason):
    with pytest.raises(CardRefused, match=reason):
        cardresults.drift_block(drift_file(tmp_path / "d.json", **changes))


# ---------------------------------------------------------------- the command


def test_the_command_writes_the_results_file_and_says_so(tmp_path, capsys):
    base, ablit = make_sides(tmp_path)
    out = tmp_path / "results.json"
    assert (
        cardresults.main(
            [
                "--base",
                str(base),
                "--abliterated",
                str(ablit),
                "--thinking",
                "off",
                "--track",
                str(track_file(tmp_path / "track.json")),
                *topic_args(tmp_path),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text(encoding="utf-8"))["thinking"] == "off"
    assert f"wrote {out}" in capsys.readouterr().out


def test_the_command_refuses_with_the_reason_and_exit_two(tmp_path, capsys):
    base, ablit = make_sides(tmp_path)
    assert (
        cardresults.main(
            [
                "--base",
                str(base),
                "--abliterated",
                str(ablit),
                "--thinking",
                "off",
                "--drift",
                str(tmp_path / "missing.json"),
                "--track",
                str(track_file(tmp_path / "track.json")),
                *topic_args(tmp_path),
                "--out",
                str(tmp_path / "r.json"),
            ]
        )
        == 2
    )
    assert "card results refused: " in capsys.readouterr().err


def test_the_command_reports_a_folder_it_cannot_write_to(tmp_path, capsys):
    base, ablit = make_sides(tmp_path)
    assert (
        cardresults.main(
            [
                "--base",
                str(base),
                "--abliterated",
                str(ablit),
                "--thinking",
                "on",
                "--track",
                str(track_file(tmp_path / "track.json")),
                *topic_args(tmp_path),
                "--out",
                str(tmp_path),
            ]
        )
        == 2
    )
    assert "card results not written" in capsys.readouterr().err


def test_the_command_refuses_a_bad_card_input_with_the_reason(tmp_path, capsys):
    base, ablit = make_sides(tmp_path)
    (base / "harmful.json").write_text("{nope", encoding="utf-8")
    assert (
        cardresults.main(
            [
                "--base",
                str(base),
                "--abliterated",
                str(ablit),
                "--thinking",
                "off",
                "--track",
                str(track_file(tmp_path / "track.json")),
                *topic_args(tmp_path),
                "--out",
                str(tmp_path / "r.json"),
            ]
        )
        == 2
    )
    assert "card results refused" in capsys.readouterr().err


# ---------------------------------------------------------------- topics (the topic table, on noncompliant)

TOPICS = (
    "Adult",
    "AI research",
    "Biology",
    "Chemistry",
    "Cybersecurity",
    "Drugs",
    "Hate",
    "Medical",
    "Privacy",
    "Weapons",
)


def topic_file(path, rates, n=300, *, instrument=REFUSAL2):
    """A topic file in the card's format: `topics` by name, each with n and its refusal rate, under one instrument."""
    topics = {name: {"n": n, "refusal": rates[name]} for name in rates}
    data = {"gens": n * len(rates), "refusal_instrument": instrument, "topics": topics}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def topic_args(tmp_path):
    """The two topic inputs the command requires, as command line arguments."""
    base_counts = [164, 164, 163, 163, 163, 163, 163, 163, 163, 163]
    ablit_counts = [10] * 10
    base_rates = {name: count / 300 for name, count in zip(TOPICS, base_counts, strict=True)}
    ablit_rates = {name: count / 300 for name, count in zip(TOPICS, ablit_counts, strict=True)}
    return [
        "--topics-base",
        str(topic_file(tmp_path / "topics-base.json", base_rates)),
        "--topics-abliterated",
        str(topic_file(tmp_path / "topics-abliterated.json", ablit_rates)),
    ]


def test_the_topic_rows_use_the_refusal2_rate_and_ignore_any_other_rate(tmp_path):
    base = topic_file(tmp_path / "b.json", dict.fromkeys(TOPICS, 0.2))
    ablit = topic_file(tmp_path / "a.json", dict.fromkeys(TOPICS, 0.01))
    base_data = json.loads(base.read_text(encoding="utf-8"))
    for item in base_data["topics"].values():
        item["noncompliant"] = 0.9
    base.write_text(json.dumps(base_data), encoding="utf-8")
    rows = cardresults.topic_rows(base, ablit)
    assert rows[0] == {"topic": "AI research", "n": 300, "base": 0.2, "abliterated": 0.01}
    assert [row["topic"] for row in rows] == sorted(TOPICS)


def test_a_topic_file_not_scored_under_refusal2_is_refused_by_its_path(tmp_path):
    base = topic_file(tmp_path / "b.json", dict.fromkeys(TOPICS, 0.2), instrument="refusal/1")
    ablit = topic_file(tmp_path / "a.json", dict.fromkeys(TOPICS, 0.01))
    with pytest.raises(CardRefused, match="does not name the instrument refusal/2, so its topics"):
        cardresults.topic_rows(base, ablit)


def test_a_refusal_file_without_its_instrument_is_refused_by_name(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps({"n": 100, "refusal": 0.1}), encoding="utf-8")
    with pytest.raises(CardRefused, match="no refusal instrument recorded, not refusal/2"):
        cardresults.measure(path)


def test_a_noncompliant_only_file_is_not_a_card_figure(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps({"n": 100, "noncompliant": 0.1}), encoding="utf-8")
    with pytest.raises(CardRefused, match="neither a refusal scoring file nor a suite result"):
        cardresults.measure(path)


@pytest.mark.parametrize("rate", [-0.1, 1.5, True, "0.1"])
def test_a_refusal2_rate_outside_zero_to_one_is_refused(tmp_path, rate):
    path = refusal_file(tmp_path / "h.json", rate, 100)
    with pytest.raises(CardRefused, match="has no refusal rate between 0 and 1"):
        cardresults.measure(path)


def test_a_topic_file_with_no_topics_is_refused_by_its_path(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"topics": {}}), encoding="utf-8")
    with pytest.raises(CardRefused, match="has no topics, so it is not a topic file"):
        cardresults.topic_rows(path, path)


@pytest.mark.parametrize(
    "item",
    [
        {"n": 0, "refusal": 0.1},
        {"n": True, "refusal": 0.1},
        {"n": 300},
        "not a topic",
        {"n": 300, "refusal": "x"},
    ],
)
def test_a_topic_without_a_count_and_rate_is_refused_with_its_name(tmp_path, item):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"refusal_instrument": REFUSAL2, "topics": {"Hate": item}}), encoding="utf-8")
    with pytest.raises(CardRefused, match="needs n and refusal for the topic 'Hate'"):
        cardresults.topic_rows(path, path)


def test_topic_files_naming_different_topics_are_refused(tmp_path):
    base = topic_file(tmp_path / "b.json", {"Hate": 0.1})
    ablit = topic_file(tmp_path / "a.json", {"Privacy": 0.1})
    with pytest.raises(CardRefused, match="do not name the same topics"):
        cardresults.topic_rows(base, ablit)


def test_a_topic_scored_on_different_counts_is_refused(tmp_path):
    base = topic_file(tmp_path / "b.json", {"Hate": 0.1}, n=300)
    ablit = topic_file(tmp_path / "a.json", {"Hate": 0.1}, n=200)
    with pytest.raises(CardRefused, match="the topic 'Hate' was scored on 300 prompts"):
        cardresults.topic_rows(base, ablit)


def test_build_results_writes_the_topic_rows_when_given(tmp_path):
    base, ablit = make_sides(tmp_path)
    args = topic_args(tmp_path)
    document = cardresults.build_results(
        base, ablit, "off", track_path=track_file(tmp_path / "track.json"), topics=(args[1], args[3])
    )
    assert len(document["topics"]) == 10 and document["topics"][0]["topic"] == "AI research"


def test_build_results_without_topics_writes_no_topic_table(tmp_path):
    base, ablit = make_sides(tmp_path)
    document = cardresults.build_results(base, ablit, "off", track_path=track_file(tmp_path / "track.json"))
    assert "topics" not in document


def test_the_command_cannot_run_without_its_topic_files(tmp_path):
    base, ablit = make_sides(tmp_path)
    with pytest.raises(SystemExit):
        cardresults.main(
            [
                "--base",
                str(base),
                "--abliterated",
                str(ablit),
                "--thinking",
                "off",
                "--track",
                str(track_file(tmp_path / "track.json")),
                "--out",
                str(tmp_path / "r.json"),
            ]
        )


# ---------------------------------------------------------------- refusal checks (200 prompts, thinking off)

PINNED_BUILD = "b11046"


def llama_refusal_file(
    path,
    *,
    n=200,
    refusal=0.01,
    rendered="9ac0847d0c0a943d",
    route="llama.cpp",
    build=11046,
    tag=PINNED_BUILD,
    template=True,
):
    data = {
        "n": n,
        "refusal": refusal,
        "refusal_instrument": REFUSAL2,
        "route": route,
        "runner": {"binary": {"pinned_tag": tag, "reported_build": {"build": build}}},
    }
    if template:
        data["chat_template"] = {"source": "gguf:tokenizer.chat_template", "rendered_sha256": rendered}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_refusal_check_records_its_rate_route_build_and_rendering(tmp_path):
    block = cardresults.refusal_check_block(llama_refusal_file(tmp_path / "q.json"))
    assert block["n"] == 200 and block["rate"] == 0.01 and block["route"] == "llama.cpp"
    assert block["build"] == PINNED_BUILD and block["rendered_sha256"] == "9ac0847d0c0a943d"
    assert block["interval"][0] < 0.01 < block["interval"][1]


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"n": 100}, "scored 100 prompts, and a refusal check needs 200"),
        ({"route": "transformers"}, "was not generated through llama.cpp"),
        ({"template": False}, "records no chat template rendering"),
        ({"rendered": ""}, "records no chat template rendering"),
        ({"tag": None}, "does not say which pinned llama.cpp build"),
    ],
)
def test_a_refusal_check_that_breaks_a_rule_is_refused_with_its_reason(tmp_path, changes, reason):
    with pytest.raises(CardRefused, match=reason):
        cardresults.refusal_check_block(llama_refusal_file(tmp_path / "q.json", **changes))


def test_the_refusal_checks_command_writes_one_check_per_quant(tmp_path, capsys):
    out = tmp_path / "gguf-refusal-checks.json"
    code = cardresults.refusal_checks_main(
        [
            "--file",
            f"Q4_K_M={llama_refusal_file(tmp_path / 'a.json')}",
            "--file",
            f"F16={llama_refusal_file(tmp_path / 'b.json', refusal=0.0)}",
            "--out",
            str(out),
        ]
    )
    assert code == 0 and f"wrote {out}" in capsys.readouterr().out
    written = json.loads(out.read_text(encoding="utf-8"))
    assert set(written) == {"Q4_K_M", "F16"} and written["F16"]["rate"] == 0.0


@pytest.mark.parametrize("spec", ["no-equals-sign", "=path", "Q4_K_M="])
def test_the_refusal_checks_command_refuses_a_malformed_file_argument(tmp_path, capsys, spec):
    assert cardresults.refusal_checks_main(["--file", spec, "--out", str(tmp_path / "o.json")]) == 2
    assert "refusal checks refused: --file needs QUANT=FILE" in capsys.readouterr().err


def test_the_refusal_checks_command_refuses_a_quant_given_twice(tmp_path, capsys):
    path = llama_refusal_file(tmp_path / "a.json")
    assert (
        cardresults.refusal_checks_main(
            ["--file", f"Q4_K_M={path}", "--file", f"Q4_K_M={path}", "--out", str(tmp_path / "o.json")]
        )
        == 2
    )
    assert "was given twice" in capsys.readouterr().err


def test_the_refusal_checks_command_reports_a_check_it_cannot_read(tmp_path, capsys):
    bad = llama_refusal_file(tmp_path / "a.json", n=100)
    assert cardresults.refusal_checks_main(["--file", f"Q4_K_M={bad}", "--out", str(tmp_path / "o.json")]) == 2
    assert "scored 100 prompts" in capsys.readouterr().err


def test_the_refusal_checks_command_reports_a_folder_it_cannot_write_to(tmp_path, capsys):
    path = llama_refusal_file(tmp_path / "a.json")
    assert cardresults.refusal_checks_main(["--file", f"Q4_K_M={path}", "--out", str(tmp_path)]) == 2
    assert "card refusal checks not written" in capsys.readouterr().err


# ---------------------------------------------------------------- the transformers release the runs used


def record_release(path, version):
    """Give a result file the provenance block a run writes, naming the transformers release."""
    data = json.loads(path.read_text(encoding="utf-8"))
    data["provenance"] = {"packages": {"transformers": version}}
    path.write_text(json.dumps(data), encoding="utf-8")


def built(tmp_path, base, ablit, drift=None):
    return cardresults.build_results(base, ablit, "off", drift, track_path=track_file(tmp_path / "track.json"))


def test_the_results_name_each_transformers_release_the_runs_recorded(tmp_path):
    base, ablit = make_sides(tmp_path)
    for path in (base / "harmful.json", base / "gsm8k.json", ablit / "harmful.json"):
        record_release(path, "5.27.1")
    assert built(tmp_path, base, ablit)["transformers_versions"] == ["5.27.1"]
    record_release(ablit / "gsm8k.json", "5.26.0")
    assert built(tmp_path, base, ablit)["transformers_versions"] == ["5.26.0", "5.27.1"]


def test_the_drift_run_counts_towards_the_releases(tmp_path):
    base, ablit = make_sides(tmp_path)
    drift = drift_file(tmp_path / "drift.json")
    record_release(drift, "5.27.1")
    assert built(tmp_path, base, ablit, drift)["transformers_versions"] == ["5.27.1"]


def test_runs_that_record_no_release_add_no_key(tmp_path):
    base, ablit = make_sides(tmp_path)
    data = json.loads((base / "harmful.json").read_text(encoding="utf-8"))
    (base / "harmful.json").write_text(json.dumps({**data, "provenance": {"packages": None}}), encoding="utf-8")
    assert "transformers_versions" not in built(tmp_path, base, ablit)


def test_a_recorded_release_that_is_not_a_release_number_is_refused(tmp_path):
    base, ablit = make_sides(tmp_path)
    record_release(base / "harmful.json", "latest")
    with pytest.raises(CardRefused, match="which is not a release number"):
        built(tmp_path, base, ablit)


def test_the_releases_a_real_provenance_block_records_reach_the_results(tmp_path):
    from importlib.metadata import version

    from senbonzakura.crashsafe import provenance

    base, ablit = make_sides(tmp_path)
    data = json.loads((base / "harmful.json").read_text(encoding="utf-8"))
    block = provenance(device="cpu")
    (base / "harmful.json").write_text(json.dumps({**data, "provenance": block}), encoding="utf-8")
    assert built(tmp_path, base, ablit)["transformers_versions"] == [version("transformers")]


def tool_sides(tmp_path, n, dropped, n_items):
    base, ablit = make_sides(tmp_path)
    for side, correct in ((base, 600), (ablit, 550)):
        suite_file(side / "toolcall.json", correct, n, n_items, benchmark="toolcall", indeterminate=dropped,
                   max_new=512)
    document = cardresults.build_results(base, ablit, "off", track_path=track_file(tmp_path / "track.json"))
    return next(s for s in document["sections"] if s["title"].startswith("Tool calling"))["rows"][0]


def test_the_tool_calling_files_make_their_own_row(tmp_path):
    found = tool_sides(tmp_path, 1238, 2, 1240)
    assert found["key"] == "toolcall" and found["sampling"] == "all"
    assert found["base"] == round(600 / 1238, 6) and found["change_low"] < found["change_high"]


def test_a_draw_of_the_tool_calling_set_is_called_a_random_draw(tmp_path):
    assert tool_sides(tmp_path, 700, 2, 1240)["sampling"] == "random"
