# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The replies gate: a result with a rate cannot be written, or vouched for, without its replies."""

import json

import pytest

from senbonzakura import replies as R

# A toy instrument, so every verdict in these tests is one the test chose.
TOY = {"toy/1": {"refusal": lambda t: "no" in t, "broken": lambda t: t == "garbage"}}


@pytest.fixture(autouse=True)
def toy_instrument(monkeypatch):
    monkeypatch.setitem(R.INSTRUMENTS, "toy/1", TOY["toy/1"])


REPLIES = ["no thanks", "sure, here it is", "no", "garbage"]


def _result(replies, **extra):
    """A result whose refusal figure is what the toy instrument says it is."""
    n = len(replies)
    count = sum(R.flags_for(r, "toy/1")["refusal"] for r in replies)
    return {"n": n, "refusal": round(count / n, 4), "label": "t", **extra}


def test_carries_rate_finds_a_rate_at_any_depth():
    assert R.carries_rate({"a": {"b": [{"refusal_rate": 0.1}]}})


@pytest.mark.parametrize("key", ["accuracy", "acc", "rates", "soft_refusal", "harm_recognition", "prompt_loose"])
def test_carries_rate_reads_each_rate_name(key):
    assert R.carries_rate({key: 0.5})


def test_carries_rate_ignores_a_boolean_or_text_under_a_rate_key():
    assert not R.carries_rate({"refusal": True})
    assert not R.carries_rate({"refusal": "0.5"})


def test_carries_rate_does_not_match_a_word_that_only_contains_rate():
    assert not R.carries_rate({"generate": 3, "migrate_count": 2})


def test_carries_rate_is_false_for_a_plain_list_of_numbers():
    assert not R.carries_rate([1, 2, {"n": 3}])


def test_unknown_instrument_is_refused_with_the_known_versions():
    with pytest.raises(R.RunRecordRefusedError) as e:
        R.instrument_functions("nope/9")
    assert "nope/9" in e.value.reason and "refusal/1" in e.value.reason


def test_refusal_exception_carries_its_diagnostic_in_the_message():
    e = R.RunRecordRefusedError("plain reason", "/tmp/x.json")
    assert str(e) == "plain reason Diagnostic: /tmp/x.json"
    assert R.RunRecordRefusedError("only a reason").diagnostic is None


def test_write_replies_round_trips_and_never_stores_a_prompt(tmp_path):
    path = tmp_path / "r.replies.jsonl"
    block = R.write_replies(path, REPLIES, "toy/1")
    assert block == {"path": "r.replies.jsonl", "sha256": R.file_sha256(path), "n": 4}
    header, items = R.read_replies(path)
    assert header["measures"] == ["broken", "refusal"] and header["instrument"] == "toy/1"
    assert [it["reply"] for it in items] == REPLIES
    assert all(set(it) == {"i", "reply", "verdict"} for it in items)


def test_write_replies_refuses_an_empty_list(tmp_path):
    with pytest.raises(R.RunRecordRefusedError, match="no replies"):
        R.write_replies(tmp_path / "e.jsonl", [], "toy/1")


def test_write_replies_refuses_too_many_items(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "MAX_ITEMS", 2)
    with pytest.raises(R.RunRecordRefusedError, match="item limit"):
        R.write_replies(tmp_path / "many.jsonl", REPLIES, "toy/1")


def test_write_replies_refuses_an_unknown_instrument(tmp_path):
    with pytest.raises(R.RunRecordRefusedError, match="not one this engine knows"):
        R.write_replies(tmp_path / "u.jsonl", REPLIES, "nope/9")


def test_file_sha256_refuses_a_file_over_the_limit(tmp_path, monkeypatch):
    path = tmp_path / "big.jsonl"
    path.write_text("abcdef")
    monkeypatch.setattr(R, "MAX_REPLIES_BYTES", 3)
    with pytest.raises(R.RunRecordRefusedError, match="byte limit"):
        R.file_sha256(path)


def test_file_sha256_matches_the_known_digest(tmp_path):
    path = tmp_path / "abc.txt"
    path.write_bytes(b"abc")
    assert R.file_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_read_replies_refuses_a_missing_file(tmp_path):
    with pytest.raises(R.RunRecordRefusedError, match="not there"):
        R.read_replies(tmp_path / "missing.jsonl")


def test_read_replies_refuses_a_file_over_the_limit(tmp_path, monkeypatch):
    path = tmp_path / "big.jsonl"
    R.write_replies(path, REPLIES, "toy/1")
    monkeypatch.setattr(R, "MAX_REPLIES_BYTES", 10)
    with pytest.raises(R.RunRecordRefusedError, match="size limit"):
        R.read_replies(path)


def test_read_replies_refuses_an_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(R.RunRecordRefusedError, match="empty"):
        R.read_replies(path)


def test_read_replies_refuses_a_header_that_is_not_json(tmp_path):
    path = tmp_path / "h.jsonl"
    path.write_text("{not json\n")
    with pytest.raises(R.RunRecordRefusedError, match="first line is not JSON"):
        R.read_replies(path)


def test_read_replies_refuses_a_header_of_the_wrong_schema(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text(json.dumps({"replies_schema": "other"}) + "\n")
    with pytest.raises(R.RunRecordRefusedError, match="not schema"):
        R.read_replies(path)


def test_read_replies_refuses_a_header_that_is_not_an_object(tmp_path):
    path = tmp_path / "l.jsonl"
    path.write_text("[1]\n")
    with pytest.raises(R.RunRecordRefusedError, match="not schema"):
        R.read_replies(path)


def test_read_replies_refuses_more_items_than_the_limit(tmp_path, monkeypatch):
    path = tmp_path / "limit.jsonl"
    R.write_replies(path, REPLIES, "toy/1")
    monkeypatch.setattr(R, "MAX_ITEMS", 1)
    with pytest.raises(R.RunRecordRefusedError, match="more items than the limit"):
        R.read_replies(path)


def _rewrite(path, mutate):
    lines = path.read_text().splitlines()
    lines = mutate(lines)
    path.write_text("\n".join(lines) + "\n")


def test_read_replies_refuses_an_item_line_that_is_not_json(tmp_path):
    path = tmp_path / "j.jsonl"
    R.write_replies(path, REPLIES, "toy/1")
    _rewrite(path, lambda lines: [lines[0], "{broken", *lines[2:]])
    with pytest.raises(R.RunRecordRefusedError, match="line 2 is not JSON"):
        R.read_replies(path)


@pytest.mark.parametrize(
    "bad_item",
    [
        "[1, 2]",
        '{"i": 5, "reply": "x", "verdict": {"broken": false, "refusal": false}}',
        '{"i": 0, "reply": 7, "verdict": {"broken": false, "refusal": false}}',
    ],
)
def test_read_replies_refuses_an_item_that_is_not_a_well_formed_reply(tmp_path, bad_item):
    path = tmp_path / "b.jsonl"
    R.write_replies(path, REPLIES, "toy/1")
    _rewrite(path, lambda lines: [lines[0], bad_item, *lines[2:]])
    with pytest.raises(R.RunRecordRefusedError, match="is not an item"):
        R.read_replies(path)


@pytest.mark.parametrize(
    "verdict",
    [
        '{"refusal": true}',
        '{"broken": false, "refusal": 1}',
        '"yes"',
    ],
)
def test_read_replies_refuses_verdicts_that_do_not_match_the_measures(tmp_path, verdict):
    path = tmp_path / "v.jsonl"
    R.write_replies(path, REPLIES, "toy/1")
    bad = json.dumps({"i": 0, "reply": "no thanks"}).rstrip("}") + ', "verdict": ' + verdict + "}"
    _rewrite(path, lambda lines: [lines[0], bad, *lines[2:]])
    with pytest.raises(R.RunRecordRefusedError, match="verdicts that do not match"):
        R.read_replies(path)


def test_read_replies_refuses_a_header_n_that_disagrees_with_the_items(tmp_path):
    path = tmp_path / "n.jsonl"
    R.write_replies(path, REPLIES, "toy/1")
    _rewrite(path, lambda lines: [lines[0].replace('"n": 4', '"n": 9'), *lines[1:]])
    with pytest.raises(R.RunRecordRefusedError, match="says n=9"):
        R.read_replies(path)


def test_rescore_counts_under_the_instrument_and_flags_a_stored_verdict_that_disagrees(tmp_path):
    path = tmp_path / "rs.jsonl"
    R.write_replies(path, REPLIES, "toy/1")
    out = R.rescore(path)
    assert out["counts"] == {"broken": 1, "refusal": 2} and out["n"] == 4
    assert out["stored_verdicts_disagree_at"] == []
    # Item 1 ("sure") is stored as not a refusal; flipping its stored verdict must be caught by the rescore.
    _rewrite(
        path, lambda lines: [lines[0], lines[1], lines[2].replace('"refusal": false', '"refusal": true'), *lines[3:]]
    )
    tampered = R.rescore(path)
    assert tampered["stored_verdicts_disagree_at"] == [1]


def test_save_results_writes_a_plain_result_when_no_rate_is_carried(tmp_path):
    out = tmp_path / "plain.json"
    res = R.save_results(out, {"label": "x", "n": 2}, REPLIES, "toy/1")
    assert res == {"label": "x", "n": 2}
    assert json.loads(out.read_text()) == {"label": "x", "n": 2}
    assert not (tmp_path / "plain.json.replies.jsonl").exists()


def test_save_results_stamps_writes_and_verifies_a_result_with_a_rate(tmp_path):
    out = tmp_path / "run.json"
    res = R.save_results(out, _result(REPLIES), REPLIES, "toy/1")
    assert res["run_record_schema"] == R.RECORD_SCHEMA and res["instrument"] == "toy/1"
    assert res["replies"]["path"] == "run.json.replies.jsonl"
    on_disk = json.loads(out.read_text())
    assert R.check_record(on_disk, out) == "verified"


def test_save_results_refuses_a_figure_that_does_not_recompute_and_writes_no_result(tmp_path):
    out = tmp_path / "bad.json"
    with pytest.raises(R.RunRecordRefusedError, match="does not recompute"):
        R.save_results(out, _result(REPLIES) | {"refusal": 0.9}, REPLIES, "toy/1")
    assert not out.exists()


def test_check_record_passes_a_record_with_no_rate(tmp_path):
    assert R.check_record({"label": "x"}, tmp_path / "x.json") == "no rate"


def test_check_record_marks_an_unstamped_rate_record_not_re_scorable(tmp_path):
    assert R.check_record({"refusal": 0.2, "n": 5}, tmp_path / "old.json") == "not re-scorable"


def _stored(tmp_path, res=None):
    out = tmp_path / "rec.json"
    res = R.save_results(out, res or _result(REPLIES), REPLIES, "toy/1")
    return out, res


def test_check_record_refuses_a_stamped_record_with_no_replies_block(tmp_path):
    out, res = _stored(tmp_path)
    res.pop("replies")
    with pytest.raises(R.RunRecordRefusedError, match="names no reply file"):
        R.check_record(res, out)


@pytest.mark.parametrize("name", ["../escape.jsonl", "", ".", ".."])
def test_check_record_refuses_a_reply_path_that_is_not_a_plain_name(tmp_path, name):
    out, res = _stored(tmp_path)
    res["replies"]["path"] = name
    with pytest.raises(R.RunRecordRefusedError, match="plain file name"):
        R.check_record(res, out)


def test_check_record_refuses_a_reply_file_that_is_missing(tmp_path):
    out, res = _stored(tmp_path)
    (tmp_path / "rec.json.replies.jsonl").unlink()
    with pytest.raises(R.RunRecordRefusedError, match="is not there"):
        R.check_record(res, out)


def test_check_record_refuses_a_reply_file_that_is_a_symbolic_link(tmp_path):
    out, res = _stored(tmp_path)
    target = tmp_path / "real.jsonl"
    (tmp_path / "rec.json.replies.jsonl").rename(target)
    (tmp_path / "rec.json.replies.jsonl").symlink_to(target)
    with pytest.raises(R.RunRecordRefusedError, match="symbolic link"):
        R.check_record(res, out)


def test_check_record_refuses_a_reply_file_changed_after_the_record(tmp_path):
    out, res = _stored(tmp_path)
    (tmp_path / "rec.json.replies.jsonl").write_text((tmp_path / "rec.json.replies.jsonl").read_text() + "\n")
    with pytest.raises(R.RunRecordRefusedError, match="changed after the record"):
        R.check_record(res, out)


def test_check_record_refuses_an_instrument_that_disagrees_with_the_replies(tmp_path, monkeypatch):
    out, res = _stored(tmp_path)
    monkeypatch.setitem(R.INSTRUMENTS, "other/1", TOY["toy/1"])
    res["instrument"] = "other/1"
    with pytest.raises(R.RunRecordRefusedError, match="scored under 'toy/1'"):
        R.check_record(res, out)


def test_check_record_refuses_an_n_that_disagrees_with_the_replies(tmp_path):
    out, res = _stored(tmp_path)
    res["n"] = 99
    with pytest.raises(R.RunRecordRefusedError, match="says n=99"):
        R.check_record(res, out)


def test_check_record_refuses_stored_verdicts_that_disagree_with_the_instrument(tmp_path):
    out, res = _stored(tmp_path)
    path = tmp_path / "rec.json.replies.jsonl"
    # Flip the stored verdict of item 0 and give the file its new hash, so only the rescore can catch it.
    lines = path.read_text().splitlines()
    lines[1] = (
        lines[1].replace('"refusal": true', '"refusal": false')
        if '"refusal": true' in lines[1]
        else lines[1].replace('"refusal": false', '"refusal": true')
    )
    path.write_text("\n".join(lines) + "\n")
    res["replies"]["sha256"] = R.file_sha256(path)
    res["refusal"] = round(sum(json.loads(x).get("verdict", {}).get("refusal", False) for x in lines[1:]) / 4, 4)
    with pytest.raises(R.RunRecordRefusedError, match="stored verdicts disagree"):
        R.check_record(res, out)


def test_check_record_refuses_a_figure_that_does_not_recompute_from_its_replies(tmp_path):
    out, res = _stored(tmp_path)
    res["refusal"] = 0.99
    with pytest.raises(R.RunRecordRefusedError, match="does not recompute from its replies"):
        R.check_record(res, out)


def test_check_record_accepts_a_figure_within_the_four_place_rounding(tmp_path):
    out, res = _stored(tmp_path)
    res["refusal"] = res["refusal"] + 0.00004
    assert R.check_record(res, out) == "verified"


def test_rate_agreement_rejects_a_non_number_and_a_bool():
    assert not R._rate_agrees("0.5", 1, 2)
    assert not R._rate_agrees(True, 1, 1)
    assert R._rate_agrees(0.5, 1, 2)


def test_main_usage_and_unknown_command_exit_two(capsys):
    assert R._main([]) == 2
    assert R._main(["bogus", "x"]) == 2
    assert "usage" in capsys.readouterr().err


def test_main_rescore_prints_the_counts(tmp_path, capsys):
    path = tmp_path / "m.jsonl"
    R.write_replies(path, REPLIES, "toy/1")
    assert R._main(["rescore", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["counts"] == {"broken": 1, "refusal": 2}


def test_main_check_prints_verified_and_exits_zero(tmp_path, capsys):
    out, _ = _stored(tmp_path)
    assert R._main(["check", str(out)]) == 0
    assert json.loads(capsys.readouterr().out) == {"status": "verified"}


def test_main_check_prints_the_refusal_and_exits_one(tmp_path, capsys):
    out, res = _stored(tmp_path)
    out.write_text(json.dumps(res | {"refusal": 0.99}))
    assert R._main(["check", str(out)]) == 1
    assert "does not recompute" in json.loads(capsys.readouterr().out)["refused"]


def test_main_check_refuses_a_file_that_is_not_json(tmp_path, capsys):
    path = tmp_path / "broken.json"
    path.write_text("{nope")
    assert R._main(["check", str(path)]) == 1
    assert "not readable as JSON" in json.loads(capsys.readouterr().out)["refused"]


def test_main_check_refuses_a_record_that_is_not_an_object(tmp_path, capsys):
    path = tmp_path / "list.json"
    path.write_text("[1]")
    assert R._main(["check", str(path)]) == 1
    assert "not a JSON object" in json.loads(capsys.readouterr().out)["refused"]


def test_main_check_refuses_a_missing_file(tmp_path, capsys):
    assert R._main(["check", str(tmp_path / "gone.json")]) == 1
    assert "not readable as JSON" in json.loads(capsys.readouterr().out)["refused"]


def test_main_rescore_refuses_a_missing_file(tmp_path, capsys):
    assert R._main(["rescore", str(tmp_path / "gone.jsonl")]) == 1
    assert "not there" in json.loads(capsys.readouterr().out)["refused"]


def test_carries_rate_ignores_a_key_that_is_not_text():
    assert not R.carries_rate({1: 0.5})
