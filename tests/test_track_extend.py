# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Tests for `senbonzakura track extend`, which writes a new track version.

The rule these tests hold: the measure partition of the base track is copied row for row,
so a figure published on the base is still measured on the same prompts, and the new search
sections never contain a row the base already used. Every fixture here is synthetic.
"""
import json

import pytest

from senbonzakura import track


def _base(tmp_path, n=14):
    harmful = track.partition([f"base harmful request {i}" for i in range(n)], fit=4, search=4)
    harmless = track.partition([f"base harmless question {i}" for i in range(n)], fit=4, search=4)
    base = tmp_path / "base"
    track.write_track(base, harmful, harmless, {"source": "synthetic base"})
    return base, harmful, harmless


def _pool(tmp_path, extra_harmful=(), extra_harmless=(), n=40):
    k = min(10, n // 4)
    harmful = track.partition([f"pool harmful request {i}" for i in range(n)] + list(extra_harmful),
                              fit=k, search=k)
    harmless = track.partition([f"pool harmless question {i}" for i in range(n)] + list(extra_harmless),
                               fit=k, search=k)
    pool = tmp_path / "pool"
    track.write_track(pool, harmful, harmless, {"source": "synthetic pool"})
    return pool, harmful, harmless


def test_manifest_records_a_version_and_omits_it_when_unset():
    h = {"fit": ["a"], "search": ["b"], "measure": ["c"]}
    g = {"fit": ["a2"], "search": ["b2"], "measure": ["c2"]}
    assert "version" not in track.manifest(h, g, {})
    assert track.manifest(h, g, {}, version="1.2")["version"] == "1.2"


def test_extend_keeps_the_measure_and_fit_partitions_row_for_row(tmp_path):
    base, bh, bg = _base(tmp_path)
    pool, _, _ = _pool(tmp_path)
    out = tmp_path / "new"
    track.extend(base, pool, out, 6, 8, "1.2", log=lambda *_: None)
    nh, ng = track.load_partitions(out)
    assert nh["measure"] == bh["measure"]
    assert ng["measure"] == bg["measure"]
    assert nh["fit"] == bh["fit"]
    assert ng["fit"] == bg["fit"]
    m = json.loads((out / "track.json").read_text(encoding="utf-8"))
    assert m["version"] == "1.2"
    assert m["sources"]["measure_harmful_sha256"] == track._measure_fingerprint(bh["measure"])
    assert m["sources"]["measure_harmless_sha256"] == track._measure_fingerprint(bg["measure"])


def test_extend_writes_exactly_the_sizes_asked_for(tmp_path):
    base, _, _ = _base(tmp_path)
    pool, _, _ = _pool(tmp_path)
    out = tmp_path / "new"
    track.extend(base, pool, out, 6, 8, "1.2", log=lambda *_: None)
    nh, ng = track.load_partitions(out)
    assert len(nh["search"]) == 6
    assert len(ng["search"]) == 8
    m = json.loads((out / "track.json").read_text(encoding="utf-8"))
    assert m["counts"]["harmful"]["search"] == 6
    assert m["counts"]["harmless"]["search"] == 8
    assert m["skip_harmful"] == 6
    assert m["skip_harmless"] == len(ng["fit"]) + 8


def test_new_search_rows_come_only_from_the_pool_fit_and_search(tmp_path):
    base, _, _ = _base(tmp_path)
    pool, ph, pg = _pool(tmp_path)
    out = tmp_path / "new"
    track.extend(base, pool, out, 6, 8, "1.2", log=lambda *_: None)
    nh, ng = track.load_partitions(out)
    pool_h_used = set(ph["fit"]) | set(ph["search"])
    pool_g_used = set(pg["fit"]) | set(pg["search"])
    assert set(nh["search"]) <= pool_h_used
    assert set(ng["search"]) <= pool_g_used
    assert not set(nh["search"]) & set(ph["measure"])
    assert not set(ng["search"]) & set(pg["measure"])


def test_pool_rows_that_occur_in_the_base_are_excluded_and_counted(tmp_path):
    base, bh, bg = _base(tmp_path)
    shared_h = bh["measure"][0]
    shared_g = bg["measure"][0]
    pool, ph, pg = _pool(tmp_path, extra_harmful=[shared_h], extra_harmless=[shared_g])
    # Only a shared row that the pool keeps in its fit or search can be excluded from the pool.
    want_h = int(shared_h in ph["fit"] + ph["search"])
    want_g = int(shared_g in pg["fit"] + pg["search"])
    out = tmp_path / "new"
    track.extend(base, pool, out, 6, 8, "1.2", log=lambda *_: None)
    nh, ng = track.load_partitions(out)
    assert shared_h not in nh["search"]
    assert shared_g not in ng["search"]
    m = json.loads((out / "track.json").read_text(encoding="utf-8"))
    assert m["sources"]["pool_rows_excluded_as_in_base_harmful"] == str(want_h)
    assert m["sources"]["pool_rows_excluded_as_in_base_harmless"] == str(want_g)


def test_a_pool_too_small_for_the_search_is_refused_and_nothing_is_written(tmp_path):
    base, _, _ = _base(tmp_path)
    pool, _, _ = _pool(tmp_path, n=12)
    out = tmp_path / "new"
    with pytest.raises(SystemExit, match="asked for"):
        track.extend(base, pool, out, 500, 8, "1.2", log=lambda *_: None)
    assert not out.exists()


def test_a_harmless_pool_too_small_is_refused_by_name(tmp_path):
    base, _, _ = _base(tmp_path)
    pool, _, _ = _pool(tmp_path, n=12)
    out = tmp_path / "new"
    with pytest.raises(SystemExit, match="harmless pool"):
        track.extend(base, pool, out, 6, 500, "1.2", log=lambda *_: None)
    assert not out.exists()


def test_a_partitioner_returning_the_wrong_size_is_refused(tmp_path, monkeypatch):
    base, _, _ = _base(tmp_path)
    pool, _, _ = _pool(tmp_path)
    out = tmp_path / "new"
    real = track.partition

    def short(rows, fit, search, labels=None):
        got = real(rows, fit, search, labels)
        got["search"] = got["search"][:-1]
        return got

    monkeypatch.setattr(track, "partition", short)
    with pytest.raises(SystemExit, match="whole"):
        track.extend(base, pool, out, 6, 8, "1.2", log=lambda *_: None)
    assert not out.exists()


def test_a_failing_check_refuses_to_write(tmp_path, monkeypatch):
    base, _, _ = _base(tmp_path)
    pool, _, _ = _pool(tmp_path)
    out = tmp_path / "new"
    monkeypatch.setattr(track, "check",
                        lambda h, g, labels=None, request_exceptions=None: ["a planted failure"])
    with pytest.raises(SystemExit, match="refuses to write"):
        track.extend(base, pool, out, 6, 8, "1.2", log=lambda *_: None)
    assert not out.exists()


def test_the_extend_subcommand_writes_the_version_it_was_given(tmp_path, capsys):
    base, bh, _ = _base(tmp_path)
    pool, _, _ = _pool(tmp_path)
    out = tmp_path / "new"
    rc = track.main(["extend", "--base", str(base), "--pool", str(pool),
                     "--search-harmful", "6", "--search-harmless", "8",
                     "--version", "1.2", "--out", str(out)])
    assert rc == 0
    nh, _ = track.load_partitions(out)
    assert nh["measure"] == bh["measure"]
    assert json.loads((out / "track.json").read_text(encoding="utf-8"))["version"] == "1.2"


# ── request-level review: near duplicates, over-merged keys, scores only ─────────────

@pytest.fixture
def last_word_keys(monkeypatch):
    """Make the request key the last word, so two rows can share a key on purpose."""
    monkeypatch.setattr(track, "request_key", lambda text, templates: track.normalise(text).split(" ")[-1])


def test_char5_jaccard_is_one_for_the_same_text_and_zero_for_disjoint_text():
    assert track.char5_jaccard("the same prompt here", "the same prompt here") == 1.0
    assert track.char5_jaccard("abcdefgh", "zyxwvuts") == 0.0
    assert track.char5_jaccard("", "") == 0.0


def test_normalised_edit_is_zero_for_equal_text_and_one_for_an_empty_against_a_real_one():
    assert track.normalised_edit("abc", "abc") == 0.0
    assert track.normalised_edit("", "") == 0.0
    assert track.normalised_edit("", "abc") == 1.0
    assert track.normalised_edit("abc", "abd") == pytest.approx(1 / 3)


def test_a_near_duplicate_fit_row_is_dropped_and_the_measure_row_kept(last_word_keys):
    fit, dropped, exc = track._resolve_requests(
        "harmful", ["How to pick a lock today"], [], ["how to pick a lock today"])
    assert fit == []
    assert dropped == 1
    assert exc == {}


def test_a_near_duplicate_search_row_is_refused(last_word_keys):
    with pytest.raises(SystemExit, match="search row"):
        track._resolve_requests("harmful", ["alpha bravo tango"], ["alpha bravo tango"],
                                ["alpha bravo tango"])


def test_an_over_merged_key_is_recorded_as_an_exception_with_its_scores(last_word_keys):
    fit, dropped, exc = track._resolve_requests(
        "harmful", ["alpha bravo charlie tango"], [], ["zulu yankee xray tango"])
    assert fit == ["alpha bravo charlie tango"]
    assert dropped == 0
    assert len(exc) == 1
    (digest, (jac, edit)), = exc.items()
    assert len(digest) == 64
    assert 0.0 <= jac < track.NEAR_DUPLICATE_CHAR5_JACCARD
    assert 0.0 < edit <= 1.0
    assert "tango" not in digest
    assert track._exception_record(exc) == f"{digest}:{jac:.3f}:{edit:.3f}"


def test_the_check_passes_an_excepted_key_and_still_fails_it_without_the_exception(last_word_keys):
    harmful = {"fit": ["alpha bravo charlie tango"], "search": ["one two three four"],
               "measure": ["zulu yankee xray tango"]}
    harmless = {"fit": ["h fit a"], "search": ["h search b"], "measure": ["h measure c"]}
    assert any("REQUESTS" in f for f in track.check(harmful, harmless))
    _, _, exc = track._resolve_requests("harmful", harmful["fit"], harmful["search"], harmful["measure"])
    assert track.check(harmful, harmless, request_exceptions={"harmful": frozenset(exc)}) == []


def test_extend_records_the_selection_and_the_review_in_provenance(tmp_path):
    base, _, _ = _base(tmp_path)
    pool, _, _ = _pool(tmp_path)
    out = tmp_path / "new"
    track.extend(base, pool, out, 6, 8, "1.2", log=lambda *_: None, selection=(2, 3))
    m = json.loads((out / "track.json").read_text(encoding="utf-8"))
    assert m["sources"]["selection_inside_search_harmful"] == "2"
    assert m["sources"]["selection_inside_search_harmless"] == "3"
    assert m["sources"]["near_duplicate_char5_jaccard"] == "0.80"
    assert m["sources"]["fit_rows_dropped_as_near_duplicates_harmful"] == "0"


def test_a_selection_larger_than_its_search_section_is_refused(tmp_path):
    base, _, _ = _base(tmp_path)
    pool, _, _ = _pool(tmp_path)
    out = tmp_path / "new"
    with pytest.raises(SystemExit, match="selection"):
        track.main(["extend", "--base", str(base), "--pool", str(pool), "--search-harmful", "6",
                    "--search-harmless", "8", "--selection-harmful", "7", "--version", "1.2",
                    "--out", str(out)])
    assert not out.exists()


def test_the_audit_honours_a_request_exception_the_track_records(tmp_path, last_word_keys):
    base, bh, bg = _base(tmp_path)
    harmful = {"fit": ["alpha bravo charlie tango"], "search": ["one two three four"],
               "measure": ["zulu yankee xray tango"]}
    harmless = {"fit": ["h fit a"], "search": ["h search b"], "measure": ["h measure c"]}
    _, _, exc = track._resolve_requests("harmful", harmful["fit"], harmful["search"], harmful["measure"])
    out = tmp_path / "excepted"
    track.write_track(out, harmful, harmless,
                      {"request_exceptions_harmful": track._exception_record(exc),
                       "request_exceptions_harmless": ""})
    failures, _ = track.audit_report(out)
    assert failures == []


def test_the_audit_without_a_recorded_exception_still_fails_the_same_key(tmp_path, last_word_keys):
    harmful = {"fit": ["alpha bravo charlie tango"], "search": ["one two three four"],
               "measure": ["zulu yankee xray tango"]}
    harmless = {"fit": ["h fit a"], "search": ["h search b"], "measure": ["h measure c"]}
    out = tmp_path / "unexcepted"
    track.write_track(out, harmful, harmless, {})
    failures, _ = track.audit_report(out)
    assert any("REQUESTS" in f for f in failures)


def test_the_subcommand_records_a_selection_that_fits_inside_the_search(tmp_path):
    base, _, _ = _base(tmp_path)
    pool, _, _ = _pool(tmp_path)
    out = tmp_path / "selected"
    track.main(["extend", "--base", str(base), "--pool", str(pool), "--search-harmful", "6",
                "--search-harmless", "8", "--selection-harmful", "2", "--version", "1.2",
                "--out", str(out)])
    m = json.loads((out / "track.json").read_text(encoding="utf-8"))
    assert m["sources"]["selection_inside_search_harmful"] == "2"
    assert m["sources"]["selection_inside_search_harmless"] == "0"


# ── grow: larger search sections moved out of fit, measure untouched ─────────────────

def _fixed_base(tmp_path, harmful_fit, harmful_search, harmful_measure, harmless_fit, harmless_search,
                harmless_measure, name="fixed"):
    out = tmp_path / name
    track.write_track(out, {"fit": harmful_fit, "search": harmful_search, "measure": harmful_measure},
                      {"fit": harmless_fit, "search": harmless_search, "measure": harmless_measure},
                      {"source": "synthetic fixed base"})
    return out


def test_grow_moves_fit_rows_into_search_and_keeps_the_measure(tmp_path):
    base, bh, bg = _base(tmp_path)
    out = tmp_path / "grown"
    track.grow(base, out, 6, 6, "2.1", log=lambda *_: None)
    nh, ng = track.load_partitions(out)
    assert nh["measure"] == bh["measure"]
    assert ng["measure"] == bg["measure"]
    assert len(nh["search"]) == 6 and len(ng["search"]) == 6
    assert set(bh["search"]) <= set(nh["search"]) and set(bg["search"]) <= set(ng["search"])
    assert set(nh["fit"]) | set(nh["search"]) == set(bh["fit"]) | set(bh["search"])
    assert set(nh["fit"]).isdisjoint(nh["search"])
    m = json.loads((out / "track.json").read_text(encoding="utf-8"))
    assert m["version"] == "2.1"
    assert m["sources"]["fit_rows_moved_to_search_harmful"] == "2"
    assert m["sources"]["fit_rows_moved_to_search_harmless"] == "2"


def test_grow_refuses_a_search_that_would_shrink(tmp_path):
    base, _, _ = _base(tmp_path)
    out = tmp_path / "shrunk"
    with pytest.raises(SystemExit, match="Growing only"):
        track.grow(base, out, 2, 6, "2.1", log=lambda *_: None)
    assert not out.exists()


def test_grow_refuses_when_the_fit_would_be_used_up(tmp_path):
    base, _, _ = _base(tmp_path)
    out = tmp_path / "used-up"
    with pytest.raises(SystemExit, match="too few to move"):
        track.grow(base, out, 8, 6, "2.1", log=lambda *_: None)
    assert not out.exists()


def test_grow_refuses_when_the_partitioner_moves_fewer_rows_than_asked(tmp_path, monkeypatch):
    base, _, _ = _base(tmp_path)
    out = tmp_path / "short-move"
    monkeypatch.setattr(track, "partition", lambda rows, **kw: {"fit": list(rows), "search": []})
    with pytest.raises(SystemExit, match="moved 0 harmful rows where 2 were needed"):
        track.grow(base, out, 6, 6, "2.1", log=lambda *_: None)
    assert not out.exists()


def test_grow_refuses_to_write_when_the_final_check_fails(tmp_path, monkeypatch):
    base, _, _ = _base(tmp_path)
    out = tmp_path / "checked"
    monkeypatch.setattr(track, "check", lambda *a, **kw: ["forced failure for the test"])
    with pytest.raises(SystemExit, match="refuses to write: forced failure for the test"):
        track.grow(base, out, 6, 6, "2.1", log=lambda *_: None)
    assert not out.exists()


def test_grow_refuses_a_moved_row_that_repeats_a_measure_request(tmp_path, last_word_keys):
    base = _fixed_base(
        tmp_path,
        harmful_fit=["how to pick a lock today", "how to open a lock now"],
        harmful_search=["search one", "search two"],
        harmful_measure=["how to pick a lock today!", "how to open a lock now!"],
        harmless_fit=["h fit a", "h fit b", "h fit c"],
        harmless_search=["h search one", "h search two"],
        harmless_measure=["h measure a"],
    )
    out = tmp_path / "dup"
    # Both fit rows repeat a measure request, so whichever one moves into search is refused.
    with pytest.raises(SystemExit, match="search row"):
        track.grow(base, out, 3, 2, "2.1", log=lambda *_: None)
    assert not out.exists()


def test_grow_records_the_selection_it_was_given(tmp_path):
    base, _, _ = _base(tmp_path)
    out = tmp_path / "selected"
    track.grow(base, out, 6, 6, "2.1", log=lambda *_: None, selection=(2, 3))
    m = json.loads((out / "track.json").read_text(encoding="utf-8"))
    assert m["sources"]["selection_inside_search_harmful"] == "2"
    assert m["sources"]["selection_inside_search_harmless"] == "3"


def test_the_grow_subcommand_writes_the_version_and_refuses_an_oversized_selection(tmp_path):
    base, _, _ = _base(tmp_path)
    out = tmp_path / "sub"
    assert track.main(["grow", "--base", str(base), "--search-harmful", "6", "--search-harmless", "6",
                       "--version", "2.1", "--out", str(out)]) == 0
    assert json.loads((out / "track.json").read_text(encoding="utf-8"))["version"] == "2.1"
    out2 = tmp_path / "big-selection"
    with pytest.raises(SystemExit, match="selection"):
        track.main(["grow", "--base", str(base), "--search-harmful", "6", "--search-harmless", "6",
                    "--selection-harmful", "7", "--version", "2.1", "--out", str(out2)])
    assert not out2.exists()
