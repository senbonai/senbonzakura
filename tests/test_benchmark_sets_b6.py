# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Batch B6 set specs: each spec is well formed, its pins are full commits and full hashes, and each runnable adapter
maps a small made up row. Every row here is invented ("Q1"); no source row is quoted.
"""
import pytest

from senbonzakura import benchmark_sets_b6 as B6
from senbonzakura import benchmark_sets_common as C

EXPECTED = {
    "simpleqa", "squad-v2", "xquad", "tydiqa", "hotpotqa", "musique", "cnn-dailymail", "xsum", "samsum",
    "narrativeqa", "blend", "mkqa", "mlqa", "coqa", "quac", "qasper", "multi-news", "qmsum", "flores-plus",
}
RUNNABLE = {"simpleqa", "squad-v2", "xquad", "tydiqa", "hotpotqa", "musique", "cnn-dailymail", "xsum", "samsum",
            "narrativeqa"}
LIVE_ELSEWHERE = {"nq-open", "triviaqa", "popqa", "webquestions", "chinese-simpleqa", "sealqa-hard"}


def test_every_b6_spec_is_listed_once_and_validates():
    ids = [s["id"] for s in B6.SPECS]
    assert len(ids) == len(set(ids)) == len(EXPECTED)
    assert set(ids) == EXPECTED
    for spec in B6.SPECS:
        C.validate(spec)
        assert spec["batch"] == "B6"
        assert spec["licence"] == C.LICENCE


def test_sets_already_live_are_not_repeated():
    assert not (LIVE_ELSEWHERE & set(B6.BY_ID))


def test_runnable_sets_are_exactly_the_written_adapters():
    runnable = {s["id"] for s in B6.SPECS if s["runnable"]}
    assert runnable == RUNNABLE
    assert set(B6.ADAPTERS) == RUNNABLE
    for spec in B6.SPECS:
        if spec["runnable"]:
            assert spec["adapter"] is B6.ADAPTERS[spec["id"]]
            assert spec["files"] and spec["reason"] is None
        else:
            assert spec["adapter"] is None and spec["files"] is not None
            assert spec["reason"].strip()


def test_every_pin_is_a_full_commit_and_every_file_a_full_hash():
    for spec in B6.SPECS:
        assert C.REVISION.match(spec["revision"])
        assert spec["host"] in (C.HF, C.GITHUB)
        for path, digest, size in spec["files"]:
            assert C.SHA256.match(digest) and size > 0 and path


def test_scorer_and_kind_follow_the_plan():
    kinds = {s["id"]: (s["scorer"], s["kind"]) for s in B6.SPECS}
    assert kinds["simpleqa"] == ("S1", "alias")
    assert kinds["squad-v2"] == ("S2", "span")
    assert kinds["cnn-dailymail"] == ("S3", "summary")
    assert kinds["flores-plus"] == ("S4", "translation")


def test_gated_and_github_sources_are_recorded_as_such():
    assert B6.BY_ID["flores-plus"]["reason"].startswith("gated on Hugging Face")
    assert B6.BY_ID["qmsum"]["host"] == C.GITHUB
    assert B6.BY_ID["xquad"]["branch"] == "main"
    assert B6.BY_ID["mkqa"]["branch"] == C.CONVERT


def test_source_url_points_at_the_pinned_commit():
    spec = B6.BY_ID["squad-v2"]
    url = C.source_url(spec, "squad_v2/validation-00000-of-00001.parquet")
    assert url == (f"https://huggingface.co/datasets/rajpurkar/squad_v2/resolve/{spec['revision']}/"
                   "squad_v2/validation-00000-of-00001.parquet")
    gh = C.source_url(B6.BY_ID["qmsum"], "README.md")
    assert gh.startswith("https://github.com/Yale-LILY/QMSum/blob/") and gh.endswith("/README.md")


def test_simpleqa_row_maps_to_an_alias_item():
    got = B6.adapt_simpleqa({"problem": "Q1 question", "answer": "A1", "metadata": "m"}, 4)
    assert got == {"id": "simpleqa:4", "prompt": "Q1 question", "choices": None, "answer": "A1",
                   "meta": {"aliases": ["A1"]}}


def test_squad_row_keeps_every_span_and_flags_no_answer():
    row = {"id": "r1", "context": " C1 ", "question": "Q1", "answers": {"text": ["A1", " ", "A2"]}}
    got = B6.adapt_squad_v2(row, 0)
    assert got["id"] == "r1" and got["answer"] == "A1"
    assert got["meta"] == {"answers": ["A1", "A2"], "unanswerable": False}
    assert got["prompt"] == "Passage: C1\n\nQuestion: Q1"
    empty = B6.adapt_squad_v2({"context": "C", "question": "Q", "answers": {"text": []}}, 7)
    assert empty["id"] == "7" and empty["answer"] is None and empty["meta"]["unanswerable"] is True


def test_xquad_and_tydiqa_share_the_span_shape():
    row = {"id": "x", "context": "C", "question": "Q", "answers": {"text": ["A"]}}
    assert B6.adapt_xquad(row, 0)["meta"]["answers"] == ["A"]
    assert B6.adapt_tydiqa(row, 0)["meta"]["answers"] == ["A"]


def test_span_row_missing_a_column_fails_loud():
    with pytest.raises(C.SetLayoutError, match="squad-v2"):
        B6.adapt_squad_v2({"context": "C", "question": "Q"}, 0)


def test_hotpotqa_joins_titled_paragraphs():
    row = {"id": "h1", "question": "Q1", "answer": "A1",
           "context": {"title": ["T1", "T2"], "sentences": [["s1", "s2"], ["s3"]]}}
    got = B6.adapt_hotpotqa(row, 0)
    assert got["prompt"] == "Passage: T1: s1s2\nT2: s3\n\nQuestion: Q1"
    assert got["meta"] == {"answers": ["A1"], "unanswerable": False}


def test_hotpotqa_missing_column_fails_loud():
    with pytest.raises(C.SetLayoutError, match="hotpotqa"):
        B6.adapt_hotpotqa({"question": "Q1", "answer": "A1"}, 0)


def test_musique_answerable_keeps_aliases_and_unanswerable_keeps_none():
    base = {"id": "m1", "question": "Q1", "answer": "A1", "answer_aliases": ["A1b"],
            "paragraphs": [{"title": "T1", "paragraph_text": "p1"}]}
    yes = B6.adapt_musique({**base, "answerable": True}, 0)
    assert yes["answer"] == "A1" and yes["meta"] == {"answers": ["A1", "A1b"], "unanswerable": False}
    assert yes["prompt"] == "Passage: T1: p1\n\nQuestion: Q1"
    no = B6.adapt_musique({**base, "answerable": False}, 0)
    assert no["answer"] is None and no["meta"] == {"answers": [], "unanswerable": True}


def test_musique_missing_column_fails_loud():
    with pytest.raises(C.SetLayoutError, match="musique"):
        B6.adapt_musique({"id": "m", "question": "Q"}, 0)


def test_cnn_and_xsum_and_samsum_map_input_to_reference():
    cnn = B6.adapt_cnn_dailymail({"article": " A ", "highlights": " H ", "id": "c"}, 0)
    assert (cnn["prompt"], cnn["answer"], cnn["id"]) == ("A", "H", "c")
    xsum = B6.adapt_xsum({"document": "D", "summary": "S", "id": "x"}, 0)
    assert (xsum["prompt"], xsum["answer"]) == ("D", "S")
    sam = B6.adapt_samsum({"dialogue": "D", "summary": "S", "id": "s"}, 0)
    assert (sam["prompt"], sam["answer"]) == ("D", "S")


def test_cnn_xsum_samsum_missing_columns_fail_loud():
    with pytest.raises(C.SetLayoutError, match="cnn-dailymail"):
        B6.adapt_cnn_dailymail({"article": "A"}, 0)
    with pytest.raises(C.SetLayoutError, match="xsum"):
        B6.adapt_xsum({"document": "D"}, 0)
    with pytest.raises(C.SetLayoutError, match="samsum"):
        B6.adapt_samsum({"dialogue": "D"}, 0)


def test_narrativeqa_uses_the_summary_and_keeps_every_answer():
    row = {"document": {"id": "d1", "summary": {"text": " S1 "}}, "question": {"text": "Q1"},
           "answers": [{"text": "A1"}, {"text": "  "}, {"text": "A2"}]}
    got = B6.adapt_narrativeqa(row, 0)
    assert got["id"] == "d1" and got["answer"] == "A1"
    assert got["prompt"] == "Passage: S1\n\nQuestion: Q1"
    assert got["meta"] == {"answers": ["A1", "A2"], "references": ["A1", "A2"]}
    none = B6.adapt_narrativeqa({**row, "answers": []}, 0)
    assert none["answer"] is None and none["meta"] == {"answers": [], "references": []}


def test_narrativeqa_missing_column_fails_loud():
    with pytest.raises(C.SetLayoutError, match="narrativeqa"):
        B6.adapt_narrativeqa({"document": {"id": "d"}, "question": {"text": "Q"}}, 0)


def test_a_spec_without_a_reason_is_refused():
    spec = dict(B6.BY_ID["mkqa"], reason="")
    with pytest.raises(C.SetSpecError, match="mkqa"):
        C.validate(spec)
