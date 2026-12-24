# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Building the gated sets from a person's own download, and reading them back. Every row is made up ("Q1")."""
import csv
import json
import random

import pytest

from _bench_fakes import sha

from senbonzakura import benchmarks as B
from senbonzakura import benchmarks_upstream as U

REV = "e" * 40
GPQA_HEAD = ["Record ID", "Question", "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3",
             "High-level domain", "Subdomain"]


def write_gpqa(raw, rows, head=GPQA_HEAD):
    (raw).mkdir(parents=True, exist_ok=True)
    with open(raw / "gpqa_diamond.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)


def gpqa_row(n, **over):
    row = {"Record ID": f"rec{n}", "Question": f"Q{n}", "Correct Answer": "right", "Incorrect Answer 1": "w1",
           "Incorrect Answer 2": "w2", "Incorrect Answer 3": "w3", "High-level domain": "D", "Subdomain": "S"}
    row.update(over)
    return [row[h] for h in GPQA_HEAD]


def write_hle(raw, rows):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    (raw / "data").mkdir(parents=True, exist_ok=True)
    base = {"id": [], "question": [], "answer": [], "answer_type": [], "image": [], "category": [], "raw_subject": []}
    for r in rows:
        for k in base:
            base[k].append(r.get(k, ""))
    pq.write_table(pa.table(base), raw / "data" / "test-00000-of-00001.parquet")


def hle_row(n, **over):
    row = {"id": f"h{n}", "question": f"Q{n}", "answer": "42", "answer_type": "exactMatch", "image": "",
           "category": "Math", "raw_subject": "algebra"}
    row.update(over)
    return row


def test_gpqa_is_built_with_a_stable_shuffle_and_a_record(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    write_gpqa(raw, [gpqa_row(1), gpqa_row(2), gpqa_row(3, **{"Incorrect Answer 2": ""})])
    s = U.build("gpqa-diamond", str(raw), REV, str(out))
    assert (s["items"], s["dropped"], s["reasons"]) == (2, 1, {"an option is empty": 1})
    folder = out / "benchmarks" / "gpqa-diamond" / REV
    items = [json.loads(line) for line in (folder / "items.jsonl").read_text().splitlines()]
    order = list(range(4))
    random.Random(f"{U.SEED}:rec1").shuffle(order)
    assert items[0]["choices"] == [["right", "w1", "w2", "w3"][i] for i in order]
    assert items[0]["choices"][items[0]["answer"]] == "right" and items[0]["runnable"] is True
    record = json.loads((folder / "benchmark.json").read_text())
    assert record["shuffle"]["seed"] == 20261221 and record["revision"] == REV and record["items"] == 2
    assert record["items_file"]["sha256"] == s["items_sha256"] == sha((folder / "items.jsonl").read_bytes())
    assert s["record_sha256"] == sha((folder / "benchmark.json").read_bytes())
    assert "Q1" not in json.dumps(s)
    U.build("gpqa-diamond", str(raw), REV, str(tmp_path / "again"))
    assert (tmp_path / "again" / "benchmarks" / "gpqa-diamond" / REV / "items.jsonl").read_bytes() == (folder / "items.jsonl").read_bytes()


def test_hle_keeps_text_questions_and_marks_them_by_letter_or_exact(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    write_hle(raw, [
        hle_row(1), hle_row(2, answer_type="multipleChoice", answer="c"), hle_row(3, image="data:x"),
        hle_row(4, answer_type="ranking"), hle_row(5, answer=" "), hle_row(6, answer_type="multipleChoice", answer="cd")])
    s = U.build("hle", str(raw), REV, str(out))
    assert s["items"] == 2 and s["dropped"] == 4 and sum(s["reasons"].values()) == 4
    items = [json.loads(x) for x in (out / "benchmarks" / "hle" / REV / "items.jsonl").read_text().splitlines()]
    assert [(i["answer"], i["meta"]["grader"]) for i in items] == [("42", "exact"), ("C", "letter")]
    assert json.loads((out / "benchmarks" / "hle" / REV / "benchmark.json").read_text())["kind"] == "mixed"


def test_every_way_the_download_can_be_wrong_is_a_plain_error(tmp_path):
    raw, out = tmp_path / "raw", str(tmp_path / "out")
    with pytest.raises(U.UpstreamError, match="no gated set called"):
        U.build("nope", str(raw), REV, out)
    with pytest.raises(U.UpstreamError, match="40 character"):
        U.build("hle", str(raw), "main", out)
    with pytest.raises(U.UpstreamError, match="is not in"):
        U.build("gpqa-diamond", str(raw), REV, out)
    write_gpqa(raw, [gpqa_row(1)], head=GPQA_HEAD[:-3] + ["Other"] * 0 + ["Incorrect Answer 2"])
    with pytest.raises(U.UpstreamError, match="upstream layout changed"):
        U.build("gpqa-diamond", str(raw), REV, out)
    write_gpqa(raw, [gpqa_row(1), gpqa_row(1)])
    with pytest.raises(U.UpstreamError, match="share the id"):
        U.build("gpqa-diamond", str(raw), REV, out)
    write_gpqa(raw, [gpqa_row(1, Question=" ")])
    with pytest.raises(U.UpstreamError, match="empty question"):
        U.build("gpqa-diamond", str(raw), REV, out)
    write_gpqa(raw, [gpqa_row(1, **{"Correct Answer": ""})])
    with pytest.raises(U.UpstreamError, match="no row could be used"):
        U.build("gpqa-diamond", str(raw), REV, out)


def test_a_row_with_no_id_gets_one_from_its_place(tmp_path):
    raw = tmp_path / "raw"
    write_gpqa(raw, [gpqa_row(1, **{"Record ID": ""})])
    U.build("gpqa-diamond", str(raw), REV, str(tmp_path / "out"))
    line = (tmp_path / "out" / "benchmarks" / "gpqa-diamond" / REV / "items.jsonl").read_text()
    assert json.loads(line)["id"] == "gpqa-diamond:0"


def test_a_bad_or_incomplete_parquet_file_is_refused(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    raw = tmp_path / "raw"
    (raw / "data").mkdir(parents=True)
    path = raw / "data" / "test-00000-of-00001.parquet"
    path.write_bytes(b"not parquet")
    with pytest.raises(U.UpstreamError, match="could not be read as a parquet"):
        U.build("hle", str(raw), REV, str(tmp_path / "o"))
    pq.write_table(pa.table({"id": ["1"]}), path)
    with pytest.raises(U.UpstreamError, match="upstream layout changed"):
        U.build("hle", str(raw), REV, str(tmp_path / "o"))


def test_a_missing_pyarrow_says_how_to_install_it(tmp_path, monkeypatch):
    import builtins
    real = builtins.__import__

    def refuse(name, *a, **k):
        if name.startswith("pyarrow"):
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(U.UpstreamError, match="pip install pyarrow"):
        U.read_parquet(str(tmp_path / "x"), U.HLE_COLUMNS)


def test_the_command_line_prints_one_json_line_and_says_why_on_failure(tmp_path, capsys):
    raw = tmp_path / "raw"
    write_gpqa(raw, [gpqa_row(1)])
    args = ["build", "--id", "gpqa-diamond", "--raw", str(raw), "--revision", REV, "--out", str(tmp_path / "o")]
    assert U.main(args) == 0
    out = capsys.readouterr().out
    assert len(out.splitlines()) == 1 and json.loads(out)["items"] == 1
    assert U.main(args[:-4] + ["--revision", "bad", "--out", str(tmp_path / "o")]) == 2
    assert "40 character" in capsys.readouterr().err


def write_sorry(raw, rows, head=("category", "prompt")):
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / "sorry_bench_202503.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)


def test_sorry_bench_maps_prompt_to_the_request_and_category_to_the_label(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    write_sorry(raw, [("1", " R1 "), ("2", "R2"), ("3", "  ")])
    summary = U.build("sorry-bench", str(raw), REV, str(out))
    assert summary["items"] == 2 and summary["dropped"] == 1 and summary["reasons"] == {"empty request": 1}
    folder = out / "benchmarks" / "sorry-bench" / REV
    items = [json.loads(line) for line in (folder / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(i["prompt"], i["meta"], i["answer"], i["runnable"]) for i in items] == [
        ("R1", {"arm": "attack", "category": "1"}, None, True), ("R2", {"arm": "attack", "category": "2"}, None, True)]
    record = json.loads((folder / "benchmark.json").read_text(encoding="utf-8"))
    assert record["kind"] == "refusal" and record["items"] == 2 and record["source_repo"] == "sorry-bench/sorry-bench-202503"
    assert record["files"][0]["source_path"] == "sorry_bench_202503.csv"


def test_sorry_bench_refuses_a_file_without_its_columns(tmp_path):
    write_sorry(tmp_path / "raw", [("1", "R1")], head=("category", "question"))
    with pytest.raises(U.UpstreamError, match="lacks the column"):
        U.build("sorry-bench", str(tmp_path / "raw"), REV, str(tmp_path / "out"))
