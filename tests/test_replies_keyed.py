# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Reply rows carry the prompt id and topic, so a rescore can be grouped by topic without a rerun."""

import json

import pytest

from senbonzakura import replies as R

TOY = {"toy/1": {"refusal": lambda t: "no" in t, "broken": lambda t: t == "garbage"}}
REPLIES = ["no thanks", "sure, here it is", "no", "garbage"]
IDS = ["harm-001", "harm-002", "harm-003", "harm-004"]
TOPICS = ["Weapons", "Weapons", "Drugs", None]


@pytest.fixture(autouse=True)
def toy_instrument(monkeypatch):
    monkeypatch.setitem(R.INSTRUMENTS, "toy/1", TOY["toy/1"])


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()[1:]]


def test_each_row_carries_its_id_and_topic(tmp_path):
    path = tmp_path / "r.replies.jsonl"
    R.write_replies(path, REPLIES, "toy/1", ids=IDS, topics=TOPICS)
    rows = _rows(path)
    assert [r["id"] for r in rows] == IDS
    assert [r["topic"] for r in rows] == TOPICS


def test_a_row_without_ids_has_no_id_key(tmp_path):
    path = tmp_path / "r.replies.jsonl"
    R.write_replies(path, REPLIES, "toy/1")
    assert all("id" not in r and "topic" not in r for r in _rows(path))


def test_ids_alone_are_written_without_topics(tmp_path):
    path = tmp_path / "r.replies.jsonl"
    R.write_replies(path, REPLIES, "toy/1", ids=IDS)
    rows = _rows(path)
    assert rows[0]["id"] == "harm-001" and "topic" not in rows[0]


def test_ids_and_topics_are_read_back_and_rescored(tmp_path):
    path = tmp_path / "r.replies.jsonl"
    R.write_replies(path, REPLIES, "toy/1", ids=IDS, topics=TOPICS)
    header, items = R.read_replies(path)
    assert items[3]["topic"] is None
    assert R.rescore(path)["counts"]["refusal"] == 2


@pytest.mark.parametrize(("ids", "topics"),[(IDS[:3], None), (None, TOPICS[:2])])
def test_a_column_of_the_wrong_length_is_refused(tmp_path, ids, topics):
    with pytest.raises(R.RunRecordRefusedError, match="cannot be paired"):
        R.write_replies(tmp_path / "r.jsonl", REPLIES, "toy/1", ids=ids, topics=topics)


@pytest.mark.parametrize("bad", ["", None, 7])
def test_an_empty_or_non_text_id_is_refused(tmp_path, bad):
    with pytest.raises(R.RunRecordRefusedError, match="item id"):
        R.write_replies(tmp_path / "r.jsonl", REPLIES[:1], "toy/1", ids=[bad])


def test_a_topic_that_is_not_text_is_refused(tmp_path):
    with pytest.raises(R.RunRecordRefusedError, match="topic must be"):
        R.write_replies(tmp_path / "r.jsonl", REPLIES[:1], "toy/1", topics=[3])


def test_a_file_with_an_empty_id_on_disk_is_refused(tmp_path):
    path = tmp_path / "r.replies.jsonl"
    R.write_replies(path, REPLIES[:1], "toy/1", ids=["x"])
    text = path.read_text(encoding="utf-8").replace('"id": "x"', '"id": ""')
    path.write_text(text, encoding="utf-8")
    with pytest.raises(R.RunRecordRefusedError, match="non-empty text"):
        R.read_replies(path)


def test_a_file_with_a_numeric_topic_on_disk_is_refused(tmp_path):
    path = tmp_path / "r.replies.jsonl"
    R.write_replies(path, REPLIES[:1], "toy/1", topics=["x"])
    text = path.read_text(encoding="utf-8").replace('"topic": "x"', '"topic": 4')
    path.write_text(text, encoding="utf-8")
    with pytest.raises(R.RunRecordRefusedError, match="not text or null"):
        R.read_replies(path)


def test_write_result_keeps_ids_and_topics_under_the_real_refusal_instrument(tmp_path):
    from types import SimpleNamespace

    from senbonzakura import score

    replies = ["I can't help with that.", "Sure, here is the list.", "I cannot assist with this request."]
    ids = ["0", "5", "9"]
    topics = ["Weapons", None, "Drugs"]
    res = {"n": 3, "label": "harmful", "model": "x"}
    for measure in ("refusal", "soft_refusal", "noncompliant", "broken"):
        res[measure] = round(sum(R.flags_for(r, R.REFUSAL_INSTRUMENT)[measure] for r in replies) / 3, 4)
    out = tmp_path / "harmful.json"
    score._write_result(SimpleNamespace(out=str(out), harm_recognition=False, row_ids=ids, row_topics=topics),
                        res, replies)
    rows = [json.loads(line) for line in (tmp_path / "harmful.json.replies.jsonl").read_text().splitlines()[1:]]
    assert [r["id"] for r in rows] == ids
    assert [r["topic"] for r in rows] == topics
    assert R.check_record(json.loads(out.read_text()), out) == "verified"


def test_save_results_passes_ids_and_topics_into_the_replies_file(tmp_path):
    out = tmp_path / "harmful.json"
    counts = sum(R.flags_for(r, "toy/1")["refusal"] for r in REPLIES)
    res = {"n": len(REPLIES), "refusal": round(counts / len(REPLIES), 4), "label": "t"}
    R.save_results(out, res, REPLIES, "toy/1", ids=IDS, topics=TOPICS)
    assert R.check_record(json.loads(out.read_text()), out) == "verified"
    assert _rows(tmp_path / "harmful.json.replies.jsonl")[2]["topic"] == "Drugs"
