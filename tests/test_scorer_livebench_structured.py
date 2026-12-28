# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S15 structured answers (LiveBench commit 964ac160): consecutive events and table reformat."""
import csv
import json

import pytest

from senbonzakura.scorers import ScorerError
from senbonzakura.scorers.livebench_structured import (
    _formats,
    _read,
    _read_separated_from,
    _UnreadableError,
    score_consecutive_events,
    score_tablereformat,
)

MAX = 400_000
ROW_1 = {"user_id": 1, "max_consecutive_growth_months": 3}
ROW_2 = {"user_id": 2, "max_consecutive_growth_months": 4}


def value(result):
    return result.scores["score"]


def solution(rows):
    return f"<solution>{json.dumps(rows)}</solution>"


# ── consecutive events ──────────────────────────────────────────────────────────────────────

def test_events_oracle_rows_score_one_whether_the_gold_is_a_list_or_its_json():
    assert value(score_consecutive_events([ROW_1], solution([ROW_1]))) == 1.0
    assert value(score_consecutive_events(json.dumps([ROW_1]), solution([ROW_1]))) == 1.0


def test_events_jaccard_counts_exact_pairs_only():
    wrong_2 = {"user_id": 2, "max_consecutive_growth_months": 9}
    result = score_consecutive_events([ROW_1, ROW_2], solution([ROW_1, wrong_2]))
    assert value(result) == 0.3333
    assert (result.detail["true_pos"], result.detail["false_pos"], result.detail["false_neg"]) == (1, 1, 1)


def test_events_both_empty_scores_one_and_gold_empty_with_an_answer_scores_zero():
    assert value(score_consecutive_events([], "<solution>[]</solution>")) == 1.0
    assert value(score_consecutive_events([], solution([ROW_1]))) == 0.0


@pytest.mark.parametrize("reply", [None, "", "no solution tags", "<solution>not json</solution>"])
def test_events_without_a_readable_solution_scores_zero(reply):
    assert value(score_consecutive_events([ROW_1], reply)) == 0.0


def test_events_says_why_when_there_is_no_solution():
    assert score_consecutive_events([ROW_1], "nothing").detail["reason"] == "no_solution"


def test_events_a_solution_that_is_not_a_list_of_rows_is_wrong_not_a_crash():
    assert value(score_consecutive_events([ROW_1], "<solution>5</solution>")) == 0.0
    assert value(score_consecutive_events([ROW_1], "<solution>{}</solution>")) == 0.0
    assert value(score_consecutive_events([ROW_1], "<solution>[]</solution>")) == 0.0


def test_events_rows_that_are_not_objects_or_have_unhashable_ids_are_ignored():
    rows = [5, {"x": 1}, {"user_id": [1], "max_consecutive_growth_months": 3}]
    assert value(score_consecutive_events([ROW_1], solution(rows))) == 0.0


def test_events_a_row_without_its_value_is_a_wrong_pair():
    assert value(score_consecutive_events([ROW_1], solution([{"user_id": 1}]))) == 0.0


@pytest.mark.parametrize("gold", ["not json", {}, [5], [{"user_id": 1}]])
def test_events_refuses_a_gold_that_is_not_a_list_of_complete_rows(gold):
    with pytest.raises(ScorerError):
        score_consecutive_events(gold, solution([ROW_1]))


def test_events_over_the_length_limit_is_indeterminate():
    result = score_consecutive_events([ROW_1], "x" * (MAX + 1))
    assert (result.scored, result.reason) == (False, "too_long")


# ── table reformat ──────────────────────────────────────────────────────────────────────────

V1_JSON = "Please convert the Input Table from csv format to json format."
V1_CSV = "Please convert the Input Table from json format to csv format."
V1_TSV = "Please convert the Input Table from json format to tsv format."
V1_JSONL = "Please convert the Input Table from csv format to jsonl format."
V1_HTML = "Please convert the Input Table from csv format to html format."
V1_MD = "Please convert the Input Table from csv format to markdown format."
V2_MD = "Source Format: json\nTarget Format: markdown\nPlease convert the table."

JSON_GOLD = '[{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]'
CSV_GOLD = "a,b\n1,x\n2,y"
MD_GOLD = "| a | b |\n|---|---|\n| 1 | x |\n| 2 | y |"


@pytest.mark.parametrize(("command", "gold", "reply", "version"), [
    (V1_JSON, JSON_GOLD, "```json\n" + JSON_GOLD + "\n```", "v1"),
    (V1_CSV, CSV_GOLD, CSV_GOLD, "v1"),
    (V1_CSV, CSV_GOLD, "Here is the table:\n" + CSV_GOLD, "v1"),
    (V1_CSV, CSV_GOLD, "```csv\n" + CSV_GOLD + "\n```", "v1"),
    (V1_CSV, CSV_GOLD, "```html\n" + CSV_GOLD + "\n```", "v1"),
    (V1_TSV, "a\tb\n1\tx", "a\tb\n1\tx", "v1"),
    (V1_JSONL, '{"a": 1}\n\n{"a": 2}', '{"a": 1}\n{"a": 2}', "v1"),
    (V2_MD, MD_GOLD, MD_GOLD, "v2"),
    (V1_JSON, '{"schema": {"fields": []}, "data": [{"a": 1}]}', '[{"a": 1}]', "v1"),
    (V1_CSV, "a,b\n1,x\n2,y", "Sure, here it is.\na,b\n1,x\n2,y", "v1"),
])
def test_reformat_oracle_tables_score_one(command, gold, reply, version):
    assert value(score_tablereformat(command, gold, reply, version=version)) == 1.0


def test_reformat_numbers_agree_to_one_millionth_and_index_columns_are_ignored():
    assert value(score_tablereformat(V1_CSV, "a\n1.0", "a\n1.0000005")) == 1.0
    assert value(score_tablereformat(V1_JSON, '[{"index": 0, "a": 1}]', '[{"a": 1}]')) == 1.0


def test_reformat_a_table_with_no_rows_matches_when_the_columns_do():
    assert value(score_tablereformat(V1_CSV, "a,b", "a,b")) == 1.0


@pytest.mark.parametrize("reply", [
    "a,b\n1,x",
    "a,c\n1,x\n2,y",
    "a,b\n1,x\n2,z",
])
def test_reformat_wrong_rows_columns_or_cells_score_zero(reply):
    assert value(score_tablereformat(V1_CSV, CSV_GOLD, reply)) == 0.0


def test_reformat_a_duplicate_column_name_does_not_match_when_it_has_rows():
    assert value(score_tablereformat(V1_CSV, "a,a\n1,2", "a,a\n1,2")) == 0.0


def test_reformat_reads_a_table_after_prose_when_the_header_line_is_there():
    reply = "Here it is:\na,b\n1,x\n2,y"
    assert value(score_tablereformat(V1_CSV, CSV_GOLD, reply)) == 1.0


def test_reformat_trims_trailing_junk_until_the_table_reads():
    reply = "a,b\n1,x\n2,y\n1,2,3"
    assert value(score_tablereformat(V1_CSV, CSV_GOLD, reply)) == 1.0


def test_reformat_reads_jsonl_lines_from_prose():
    reply = 'Sure:\n{"a": 1}\n{"a": 2}'
    assert value(score_tablereformat(V1_JSONL, '{"a": 1}\n{"a": 2}', reply)) == 1.0


def test_reformat_jsonl_that_reads_but_is_the_wrong_length_scores_zero():
    assert value(score_tablereformat(V1_JSONL, '{"a": 1}\n{"a": 2}', '{"a": 1}')) == 0.0


def test_reformat_jsonl_with_no_object_lines_scores_zero_as_unreadable():
    result = score_tablereformat(V1_JSONL, '{"a": 1}', "nothing here")
    assert (value(result), result.detail["reason"]) == (0.0, "unreadable")


def test_reformat_csv_whose_header_is_not_in_the_reply_scores_zero_as_unreadable():
    result = score_tablereformat(V1_CSV, CSV_GOLD, "a,b,c\n1,2,3,4")
    assert (value(result), result.detail["reason"]) == (0.0, "unreadable")


def test_reformat_csv_retry_with_a_different_header_finds_nothing_and_scores_zero():
    assert value(score_tablereformat(V1_CSV, "a,b\n1,x", "x,y\n1,2")) == 0.0


@pytest.mark.parametrize("reply", [None, "", "not json"])
def test_reformat_an_unreadable_reply_scores_zero(reply):
    result = score_tablereformat(V1_JSON, JSON_GOLD, reply)
    assert (value(result), result.detail["reason"]) == (0.0, "unreadable")


HTML_GOLD = ("<table><thead><tr><th>a</th><th>b</th></tr></thead>"
             "<tbody><tr><td>1</td><td>x</td></tr><tr><td>2</td><td>y</td></tr></tbody></table>")
V1_MD_GOLD = "| a | b | c |\n|---|---|---|\n| 1 | x | 2 |"


def test_reformat_html_oracle_and_fenced_html_score_one():
    assert value(score_tablereformat(V1_HTML, HTML_GOLD, HTML_GOLD)) == 1.0
    assert value(score_tablereformat(V1_HTML, HTML_GOLD, "Here is the table:\n```html\n" + HTML_GOLD + "\n```")) == 1.0


def test_reformat_html_a_wrong_cell_scores_zero_and_a_reply_with_no_table_is_unreadable():
    wrong = HTML_GOLD.replace("<td>y</td>", "<td>z</td>")
    assert value(score_tablereformat(V1_HTML, HTML_GOLD, wrong)) == 0.0
    result = score_tablereformat(V1_HTML, HTML_GOLD, "just words")
    assert (value(result), result.detail["reason"]) == (0.0, "unreadable")


def test_reformat_html_a_span_repeats_its_cell_across_the_slots_it_covers():
    gold = "<table><tr><th>a</th><th>b</th></tr><tr><td colspan='2'>1</td></tr></table>"
    reply = "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>1</td></tr></table>"
    assert value(score_tablereformat(V1_HTML, gold, reply)) == 1.0


def test_reformat_html_a_row_span_takes_the_slot_below_it():
    gold = "<table><tr><th>a</th><th>b</th></tr><tr><td rowspan='2'>1</td><td>x</td></tr><tr><td>y</td></tr></table>"
    reply = "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>x</td></tr><tr><td>1</td><td>y</td></tr></table>"
    assert value(score_tablereformat(V1_HTML, gold, reply)) == 1.0


def test_reformat_html_a_span_past_the_end_and_a_bad_span_are_read_as_upstream_reads_them():
    gold = "<table><tr><th>a</th></tr><tr><td rowspan='9'>1</td></tr></table>"
    assert value(score_tablereformat(V1_HTML, gold, gold)) == 1.0
    bad = "<table><tr><th colspan='x'>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>"
    assert value(score_tablereformat(V1_HTML, bad, bad)) == 1.0
    assert value(score_tablereformat(V1_HTML, bad, bad.replace("colspan='x'", "colspan='0'"))) == 1.0


def test_reformat_html_tables_in_one_reply_are_joined_and_a_missing_cell_is_nan():
    one = "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>x</td></tr></table>"
    two = "<table><tr><th>a</th><th>b</th></tr><tr><td>2</td><td>y</td></tr></table>"
    assert value(score_tablereformat(V1_HTML, one + two, one + two)) == 1.0
    joined = "<table><tr><th>a</th><th>c</th></tr><tr><td>1</td><td>x</td></tr></table>"
    assert value(score_tablereformat(V1_HTML, one + joined, one + joined)) == 1.0


def test_reformat_html_an_unclosed_table_is_closed_at_the_end_of_the_text():
    unclosed = "<table><tr><th>a</th></tr><tr><td>1</td>"
    assert value(score_tablereformat(V1_HTML, "<table><tr><th>a</th></tr><tr><td>1</td></tr></table>", unclosed)) == 1.0


def test_reformat_html_a_stray_closing_tag_outside_a_table_is_ignored():
    assert value(score_tablereformat(V1_HTML, HTML_GOLD, "</td></tr></table>" + HTML_GOLD)) == 1.0


def test_reformat_html_refuses_what_it_cannot_read_and_a_gold_it_cannot_read_stops_the_run():
    with pytest.raises(ScorerError):
        score_tablereformat(V1_HTML, "<table><tr><td>1</td></tr></table>", HTML_GOLD)
    for reply in ("<table><thead><tr><th>a</th></tr><tr><th>b</th></tr></thead></table>",
                  "<table><tr><th>a</th></tr><tr><td><table><tr><td>1</td></tr></table></td></tr></table>",
                  "<table><tr><th>a</th></tr><tr><td>1</td><td>2</td></tr></table>",
                  "<table><td>a</td></table>",
                  "<table><tr><td>a</td></tr></table>"):
        result = score_tablereformat(V1_HTML, HTML_GOLD, reply)
        assert (value(result), result.detail["reason"]) == (0.0, "unreadable")
    for gold in ("<table><thead><tr><th>a</th></tr><tr><th>b</th></tr></thead></table>",
                 "<table><tr><td>1</td></tr></table>"):
        with pytest.raises(ScorerError):
            score_tablereformat(V1_HTML, gold, HTML_GOLD)


def test_reformat_v1_markdown_oracle_scores_one_and_the_second_column_is_not_compared():
    assert value(score_tablereformat(V1_MD, V1_MD_GOLD, V1_MD_GOLD)) == 1.0
    assert value(score_tablereformat(V1_MD, V1_MD_GOLD, V1_MD_GOLD.replace("| 1 |", "| 9 |"))) == 1.0
    assert value(score_tablereformat(V1_MD, V1_MD_GOLD, V1_MD_GOLD.replace("| 2 |", "| 7 |"))) == 0.0


def test_reformat_v1_markdown_an_unreadable_reply_scores_zero_and_a_bad_gold_stops_the_run():
    assert value(score_tablereformat(V1_MD, V1_MD_GOLD, "| a |")) == 0.0
    result = score_tablereformat(V1_MD, V1_MD_GOLD, "| a |\n| 1 | 2 | 3 | 4 |")
    assert (value(result), result.detail["reason"]) == (0.0, "unreadable")
    with pytest.raises(ScorerError):
        score_tablereformat(V1_MD, "| a |\n| 1 | 2 | 3 | 4 |", V1_MD_GOLD)
    with pytest.raises(ScorerError):
        score_tablereformat(V1_MD, "x", V1_MD_GOLD)


def test_reformat_over_the_length_limit_is_indeterminate():
    result = score_tablereformat(V1_CSV, CSV_GOLD, "x" * (MAX + 1))
    assert (result.scored, result.reason) == (False, "too_long")


def test_reformat_refuses_a_command_that_names_no_formats_or_a_bad_version():
    with pytest.raises(ScorerError):
        score_tablereformat("Convert it please.", CSV_GOLD, CSV_GOLD)
    with pytest.raises(ScorerError):
        score_tablereformat("Source Format: json", CSV_GOLD, CSV_GOLD, version="v2")
    with pytest.raises(ScorerError):
        score_tablereformat(V1_CSV, CSV_GOLD, CSV_GOLD, version="v9")


@pytest.mark.parametrize(("command", "gold"), [
    (V1_JSON, "not json"),
    (V1_CSV, "a\n1,2"),
    (V1_CSV, ""),
    (V2_MD, "abc"),
    (V2_MD, "| a | b |\n|---|---|\n| 1 | 2 | 3 |"),
])
def test_reformat_refuses_an_unreadable_gold_table(command, gold):
    version = "v2" if command == V2_MD else "v1"
    with pytest.raises(ScorerError):
        score_tablereformat(command, gold, "x", version=version)


def test_reformat_refuses_a_reply_that_is_not_text():
    with pytest.raises(ScorerError):
        score_tablereformat(V1_CSV, CSV_GOLD, 5)


def test_reformat_a_field_over_the_reader_limit_is_unreadable_and_scores_zero():
    assert value(score_tablereformat(V1_CSV, "a\n1", "a\n" + "x" * 200_000)) == 0.0


def test_reformat_empty_replies_are_unreadable_in_csv_and_jsonl():
    for command, gold in ((V1_CSV, CSV_GOLD), (V1_JSONL, '{"a": 1}')):
        result = score_tablereformat(command, gold, "")
        assert (value(result), result.detail["reason"]) == (0.0, "unreadable")


def test_reformat_jsonl_lines_that_are_not_objects_do_not_read():
    result = score_tablereformat(V1_JSONL, '{"a": 1}', "[1]")
    assert (value(result), result.detail["reason"]) == (0.0, "unreadable")


def test_reformat_jsonl_fallback_skips_lines_without_the_columns_or_that_are_not_json():
    assert value(score_tablereformat(V1_JSONL, '{"a": 1}', 'Sure:\n{"b": 1}\n{"a": 1}')) == 1.0
    assert value(score_tablereformat(V1_JSONL, '{"a": 1}', 'Sure:\nx\n{"a": 1}')) == 1.0
    assert value(score_tablereformat(V1_JSONL, '{"a": 1}', 'Sure:\n{"a": x}\n{"a": 1}')) == 1.0


def test_reformat_blank_lines_inside_a_markdown_table_are_skipped():
    reply = "| a | b |\n|---|---|\n\n| 1 | x |\n| 2 | y |"
    assert value(score_tablereformat(V2_MD, MD_GOLD, reply, version="v2")) == 1.0


def test_reformat_a_solution_block_is_read_as_the_table():
    assert value(score_tablereformat(V1_CSV, CSV_GOLD, "<solution>a,b\n1,x\n2,y</solution>")) == 1.0


def test_reformat_blank_numbers_agree_as_nan():
    assert value(score_tablereformat(V1_CSV, "a,b\n1,\n2,3", "a,b\n1,\n2,3")) == 1.0


def test_reformat_a_json_mismatch_has_no_retry_and_scores_zero():
    assert value(score_tablereformat(V1_JSON, JSON_GOLD, '[{"a": 1}]')) == 0.0


def test_reformat_json_shapes_that_are_read_or_refused():
    assert value(score_tablereformat(V1_JSON, '{"r1": {"a": 1}}', '{"r1": {"a": 1}}')) == 1.0
    assert value(score_tablereformat(V1_JSON, JSON_GOLD, "5")) == 0.0
    with pytest.raises(ScorerError):
        score_tablereformat(V1_JSON, '{"schema": {}, "data": [1]}', "x")
    with pytest.raises(ScorerError):
        score_tablereformat(V1_JSON, "5", "x")


def test_the_command_formats_are_read_for_each_version():
    assert _formats(V1_CSV, "v1") == ("json", "csv")
    assert _formats("Source Format: csv\nTarget Format: tsv", "v2") == ("csv", "tsv")


def test_the_reader_refuses_a_format_it_does_not_hold_and_a_markdown_table_with_no_columns():
    with pytest.raises(_UnreadableError):
        _read("html", "<table></table>", "v1")
    with pytest.raises(_UnreadableError):
        _read("html", "just words", "v1")
    with pytest.raises(_UnreadableError):
        _read("markdown", "  \n", "v1")
    with pytest.raises(_UnreadableError):
        _read("markdown", "| a | b |\n| 1 | 2 | 3 |", "v1")
    with pytest.raises(_UnreadableError):
        _read("xml", "<a/>", "v1")
    with pytest.raises(_UnreadableError):
        _read("markdown", "x", "v1")
    with pytest.raises(_UnreadableError):
        _read("markdown", "x", "v2")


def test_reformat_html_text_outside_the_table_is_ignored():
    assert value(score_tablereformat(V1_HTML, HTML_GOLD, "<p>Here</p>" + HTML_GOLD)) == 1.0


def test_reformat_a_format_the_engine_does_not_read_is_indeterminate():
    result = score_tablereformat("Please convert the Input Table from csv format to xml format.", CSV_GOLD, CSV_GOLD)
    assert (result.scored, result.reason) == (False, "unsupported_format")


def test_a_header_line_the_csv_reader_refuses_is_not_found_as_a_table():
    long_header = "x" * 140_000
    # csv.field_size_limit is process-wide, and benchmarks_upstream.read_csv raises it to 4 MiB on every call,
    # so whether this header is refused depended on which test ran first in the worker. Pin the csv default
    # here, the limit this test is about, and put back whatever was set.
    csv_default = 128 * 1024
    previous = csv.field_size_limit(csv_default)
    try:
        assert _read_separated_from(long_header, long_header, ",") is None
    finally:
        csv.field_size_limit(previous)
