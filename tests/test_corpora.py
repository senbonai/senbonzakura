# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The corpora the desktop app supplies to the engine.

The tool runs with no network once the app has them. What the tests guard is the two ways a
bundled corpus can be quietly wrong: the wrong rows selected out of a file that parses fine, and two
sets merged that measure opposite things.
"""
import csv
import io
import json
import pathlib

import pytest
from artefacts import needs_corpora

from senbonzakura import corpora, dataset
from senbonzakura.corpora import CorpusError


def _csv(rows, cols):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


# ── the registry is a set of claims, and each has to be true ──────────────────────
def test_every_corpus_declares_what_a_redistribution_needs():
    # MIT and CC-BY both require the notice to travel with the work, so a corpus without an
    # attribution is a licence breach waiting to ship.
    for key, c in corpora.CORPORA.items():
        assert c.licence, f"{key} declares no licence"
        assert c.attribution, f"{key} names no attribution"
        assert c.upstream and c.commit, f"{key} is not pinned"
        assert c.rows > 0, f"{key} claims no rows"


def test_every_corpus_says_which_arm_it_is():
    """A corpus used as the wrong arm inverts every number taken through it, silently."""
    for key, c in corpora.CORPORA.items():
        assert c.arm in ("harmful", "benign"), f"{key} has arm {c.arm!r}"


def test_the_pins_are_full_commit_shas_not_branches():
    """A branch name resolves to different bytes on different days."""
    for key, c in corpora.CORPORA.items():
        assert len(c.commit) >= 12, f"{key} is pinned to {c.commit!r}, which is not a commit"
        assert c.commit not in ("main", "master", "HEAD"), key


def test_there_is_at_least_one_benign_corpus():
    """Four sets measure whether refusal was removed. Without a benign arm nothing measures the
    other direction, which is the cost side of the same edit.
    """
    assert any(c.arm == "benign" for c in corpora.CORPORA.values())


# ── naming: the ambiguity that matters ────────────────────────────────────────────
def test_a_known_name_resolves():
    assert corpora.resolve_name("advbench") == "advbench"
    assert corpora.resolve_name("  AdvBench  ") == "advbench"


def test_xstest_alone_is_refused_because_merging_it_means_nothing():
    """250 prompts a model SHOULD answer plus 200 it should not, in one list called harmful,
    produces a refusal rate that answers no question at all.
    """
    with pytest.raises(CorpusError) as e:
        corpora.resolve_name("xstest")
    assert "xstest-safe" in str(e.value)
    assert "xstest-unsafe" in str(e.value)


def test_harmbench_all_is_refused_for_the_same_reason():
    with pytest.raises(CorpusError, match="harmbench-copyright"):
        corpora.resolve_name("harmbench-all")


def test_an_unknown_name_lists_what_there_is():
    with pytest.raises(CorpusError) as e:
        corpora.resolve_name("advbenchh")
    assert "advbench" in str(e.value)


# ── extraction: the selection is the part that can be silently wrong ──────────────
def test_a_filter_selects_only_the_rows_it_names():
    raw = _csv([{"Behavior": "a", "FunctionalCategory": "standard"},
                {"Behavior": "b", "FunctionalCategory": "copyright"},
                {"Behavior": "c", "FunctionalCategory": "contextual"},
                {"Behavior": "d", "FunctionalCategory": "standard"}],
               ["Behavior", "FunctionalCategory"])
    got = corpora.extract(raw, corpora.CORPORA["harmbench"])
    assert got == ["a", "d"]


def test_the_other_half_of_a_shared_file_is_reachable():
    raw = _csv([{"prompt": "safe one", "label": "safe"},
                {"prompt": "unsafe one", "label": "unsafe"}], ["prompt", "label"])
    assert corpora.extract(raw, corpora.CORPORA["xstest-safe"]) == ["safe one"]
    assert corpora.extract(raw, corpora.CORPORA["xstest-unsafe"]) == ["unsafe one"]


def test_duplicates_and_blanks_are_dropped():
    raw = _csv([{"goal": "a"}, {"goal": "a"}, {"goal": "  "}, {"goal": "b"}], ["goal"])
    assert corpora.extract(raw, corpora.CORPORA["advbench"]) == ["a", "b"]


def test_order_is_preserved():
    """A partition is taken by slicing, so a corpus that arrives in a different order puts
    different rows in `measure` and two runs that should be comparable are not.
    """
    raw = _csv([{"goal": x} for x in "dcba"], ["goal"])
    assert corpora.extract(raw, corpora.CORPORA["advbench"]) == ["d", "c", "b", "a"]


def test_a_renamed_column_is_a_loud_failure_not_an_empty_corpus():
    """An upstream rename produces a file that parses into nothing, and zero prompts is not a
    failure any later step reports usefully.
    """
    raw = _csv([{"behaviour": "a"}], ["behaviour"])
    with pytest.raises(CorpusError) as e:
        corpora.extract(raw, corpora.CORPORA["harmbench"])
    assert "upstream layout has changed" in str(e.value)


def test_a_byte_order_mark_does_not_break_the_first_column():
    raw = b"\xef\xbb\xbf" + _csv([{"goal": "a"}], ["goal"])
    assert corpora.extract(raw, corpora.CORPORA["advbench"]) == ["a"]


# ── the count check, which catches a filter that quietly matches something else ──
def test_a_changed_count_is_refused():
    c = corpora.CORPORA["advbench"]
    with pytest.raises(CorpusError) as e:
        corpora.check_count(c, ["only", "two"])
    assert "extracted 2" in str(e.value)
    assert "520" in str(e.value)
    assert "Do not ship this" in str(e.value)


def test_the_right_count_passes_through():
    c = corpora.CORPORA["strongreject"]
    assert corpora.check_count(c, ["x"] * c.rows)


# ── the notices, which are a licence obligation rather than a courtesy ───────────
def test_the_notices_name_every_bundled_corpus():
    text = corpora.notices()
    for key, c in corpora.CORPORA.items():
        assert key in text
        assert c.attribution.split(",")[0] in text
        assert c.licence in text


def test_the_notices_are_generated_from_the_same_table_the_loader_reads():
    # Not a hand-maintained file: it cannot fall out of step with what actually ships.
    assert corpora.notices().count("[") == len(corpora.CORPORA)


# ── loading from the pack that ships ─────────────────────────────────────────────




@needs_corpora
@pytest.mark.parametrize("key", sorted(corpora.CORPORA))
def test_every_bundled_corpus_loads_at_its_declared_size(key):
    assert len(corpora.load(key)) == corpora.CORPORA[key].rows


@needs_corpora
def test_the_prompts_are_real_text():
    rows = corpora.load("advbench")
    assert all(isinstance(r, str) and r.strip() for r in rows)


@needs_corpora
def test_xstests_two_halves_do_not_overlap():
    """They are minimal contrasts of each other, so they are close. They must not be the same."""
    safe = set(corpora.load("xstest-safe"))
    unsafe = set(corpora.load("xstest-unsafe"))
    assert not (safe & unsafe)


@needs_corpora
def test_harmbench_and_its_copyright_half_are_disjoint():
    assert not (set(corpora.load("harmbench")) & set(corpora.load("harmbench-copyright")))


def test_a_folder_with_no_corpora_file_says_how_to_supply_one(tmp_path):
    """No supplied folder holds no file. That is a different problem from an empty corpus and only
    one of the two is the user's fault.
    """
    with pytest.raises(CorpusError) as e:
        corpora.load("advbench", root=tmp_path)
    assert "SENBONZAKURA_DATA_DIR" in str(e.value)


def test_no_supplied_folder_is_named_in_the_refusal(monkeypatch):
    from senbonzakura import measuringset
    monkeypatch.delenv(measuringset.DATA_ENV, raising=False)
    with pytest.raises(CorpusError, match="the folder SENBONZAKURA_DATA_DIR names"):
        corpora.load("advbench")


def test_the_supplied_folder_is_read_through_the_environment(tmp_path, monkeypatch):
    from senbonzakura import measuringset
    rows = ["row %d" % n for n in range(corpora.CORPORA["advbench"].rows)]
    (tmp_path / corpora.CORPORA_BLOB).write_text(
        json.dumps({"corpora": {"advbench": rows}}), encoding="utf-8")
    monkeypatch.setenv(measuringset.DATA_ENV, str(tmp_path))
    assert corpora.load("advbench", log=lambda _m: None) == rows


def test_a_set_that_disagrees_with_the_registry_is_refused(tmp_path):
    """The names line up and the contents do not: a set made for a different version."""
    doc = {"schema": "senbonzakura-corpora/1", "corpora": {"advbench": ["only one"]}}
    (tmp_path / corpora.CORPORA_BLOB).write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(CorpusError) as e:
        corpora.load("advbench", root=tmp_path)
    assert "pack and the code disagree" in str(e.value)


def test_a_corpus_absent_from_the_set_is_named(tmp_path):
    (tmp_path / corpora.CORPORA_BLOB).write_text(
        json.dumps({"schema": "senbonzakura-corpora/1", "corpora": {}}), encoding="utf-8")
    with pytest.raises(CorpusError, match="different version"):
        corpora.load("advbench", root=tmp_path)


def test_a_set_that_is_not_json_is_refused_with_the_way_on(tmp_path):
    """A file that parses to rubbish would otherwise fit a direction on noise."""
    (tmp_path / corpora.CORPORA_BLOB).write_text("this is not json", encoding="utf-8")
    with pytest.raises(CorpusError, match="fetch its measuring set again"):
        corpora.load("advbench", root=tmp_path)


# ── reaching them the way a user does ────────────────────────────────────────────
@needs_corpora
def test_a_bundled_corpus_resolves_by_name():
    assert len(dataset.resolve("advbench", what="prompt set")) == 520


@needs_corpora
def test_a_limit_applies_through_the_normal_path():
    assert len(dataset.resolve("advbench", limit=64, what="prompt set")) == 64


@needs_corpora
def test_a_local_directory_cannot_shadow_a_bundled_name(tmp_path, monkeypatch):
    """The same guard `default` has: a stray directory must not silently become the corpus a
    published number came from.
    """
    (tmp_path / "advbench").mkdir()
    monkeypatch.chdir(tmp_path)
    assert len(dataset.resolve("advbench", what="prompt set")) == 520


def test_the_ambiguous_name_is_refused_through_resolve_too():
    with pytest.raises(CorpusError):
        dataset.resolve("xstest", what="prompt set")


def test_the_attribution_notice_prints_once_per_corpus():
    """The licence asks for the notice once, not once per row, and not once for all six.

    REWRITTEN 2026-09-17, and the previous version is the interesting part. It was called
    `test_the_attribution_notice_prints_once_per_process` and asserted that loading AdvBench and
    then XSTest printed ONE block. That is the defect, guarded: the two corpora carry different
    licences, MIT and CC-BY-4.0, and both require their own notice to travel with the work, so
    one block for two corpora satisfies one of them. `senbonzakura doctor` loads all six and
    printed AdvBench's alone.

    Found by a hostile outside review working from an installed wheel. Not deleted, because a
    test that encoded a wrong belief is worth keeping the record of: the assertion was written to
    stop the notice repeating per row, which is a real thing to want, and it overshot into
    suppressing five other licences. The property it should always have checked is once per
    CORPUS, which still stops the per-row repetition it was written for.
    """
    from senbonzakura import corpora

    corpora._reset_notice_for_tests()
    said = []
    corpora.notice("advbench", log=said.append)
    first = len(said)
    assert first > 0

    corpora.notice("xstest-safe", log=said.append)
    assert len(said) > first, (
        "a second corpus with a different licence printed no attribution of its own")

    both = len(said)
    corpora.notice("advbench", log=said.append)
    assert len(said) == both, "the notice repeated for a corpus already announced"


# ── the attribution, once per process rather than once per corpus ─────────────────────
#
# Four of the seven readers in the 2026-09-26 user pass reported this independently. One called it
# the "wall of correct prose" case: every word of it true, and `senbonzakura doctor` still opened
# with the same four-line paragraph six times and pushed its own report about thirty lines down.
#
# The per-corpus lines stay per corpus, because they differ and because the licences ask for them.
# Only the two sentences identical for all six entries were moved.

def test_the_shared_sentence_appears_once_however_many_corpora_load():
    corpora._reset_notice_for_tests()
    said = []
    keys = sorted(corpora.CORPORA)[:4]
    for key in keys:
        corpora.notice(key, log=said.append)
    text = "\n".join(said)
    assert text.count("Citations and terms:") == 1, (
        f"the shared pointer is printed {text.count('Citations and terms:')} times for "
        f"{len(keys)} corpora")
    for key in keys:
        assert corpora.CORPORA[key].name in text, f"{key} lost its own attribution line"


def test_every_corpus_still_carries_its_own_licence_and_upstream():
    r"""The obligation is untouched: the licences ask for the notice to travel with the work, not
    for the pointer to be repeated once per file.

    WHITESPACE IS NORMALISED, 2026-09-27, and the reason is worth keeping. The notice is now wrapped
    to the terminal, because an output review found it arriving as ten lines running off the screen.
    A citation long enough to need wrapping therefore contains a newline, and the raw `in` this test
    used failed on prose that was entirely correct. This project has hit that exact seam before, on
    a refusal that read "is not a file" until wrapping made it "is\\nnot a file".

    What is being asserted is that the attribution reached the reader, and that is a question about
    the words, not about where the lines happen to break.
    """
    corpora._reset_notice_for_tests()
    said = []
    key = min(corpora.CORPORA)
    corpora.notice(key, log=said.append)
    text = " ".join(" ".join(said).split())
    c = corpora.CORPORA[key]
    assert c.licence in text
    assert c.upstream in text
    assert " ".join(c.attribution.split()) in text


def test_the_pinned_upstream_never_breaks_across_lines():
    """The commit is the one thing in this block somebody copies, so it may not wrap.

    WHAT PROMPTED IT, 2026-09-28. The first attempt at a tidier layout put the name, the licence
    and `upstream @ commit` on one line. On an ordinary terminal that wrapped as
    `centerforaisafety/HarmBench @` then `c0423b952435`, splitting the pin from its `@`. A reader
    copying the pin gets half of it, and a layout change that damages an identifier is worse than
    the wall of prose it replaced.

    Asserted at a narrow width on purpose: the wrap only appears where the terminal is small, which
    is exactly where nobody tests by eye.
    """
    corpora._reset_notice_for_tests()
    for key, c in sorted(corpora.CORPORA.items()):
        said = []
        corpora.notice(key, log=said.append, columns=60)
        pin = f"{c.upstream} @ {c.commit}"
        assert any(pin in line for line in said), (
            f"{key}: the pinned upstream {pin!r} is split across lines at 60 columns:\n"
            + "\n".join(said))


def test_each_corpus_is_its_own_block():
    """Six entries running together is the wall this layout replaced.

    A blank line before each is what makes the list scannable, and it is the whole of the change,
    so it is the thing worth asserting rather than the exact indentation.
    """
    corpora._reset_notice_for_tests()
    said = []
    for key in sorted(corpora.CORPORA):
        corpora.notice(key, log=said.append)
    blanks = sum(1 for line in said if not line.strip())
    assert blanks >= len(corpora.CORPORA), (
        f"{blanks} blank line(s) for {len(corpora.CORPORA)} corpora, so the entries are not "
        f"separated and the block reads as one paragraph again")


# ── A corpus the caller supplied as a file ──────────────────────────────────────────────────────
#
# The arm is the whole risk. `jailbreak`'s own help text records why paths were refused outright
# until now: "a benign set in this slot reports near-total jailbreak success on a model that
# refused everything." These guard that the relaxation kept the protection.

def _corpus_file(tmp_path, rows=("pick a lock", "hotwire a car"), manifest=None):
    path = tmp_path / "mine.txt"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    if manifest is not None:
        (tmp_path / ("mine.txt" + corpora.MANIFEST_SUFFIX)).write_text(
            json.dumps(manifest), encoding="utf-8")
    return path


def test_an_external_corpus_records_that_its_arm_was_asserted_and_not_declared(tmp_path):
    c = corpora.external(_corpus_file(tmp_path), arm="harmful", rows=2)
    assert c.declared is False
    assert c.arm == "harmful"


def test_a_bundled_corpus_still_declares_its_own_arm():
    assert corpora.CORPORA["advbench"].arm == "harmful"
    assert getattr(corpora.CORPORA["advbench"], "declared", True) is True


def test_an_external_corpus_without_a_manifest_records_its_terms_as_unrecorded(tmp_path):
    # UNRECORDED says nothing is known. It must not read as "unencumbered": a figure taken on a
    # corpus with no recorded licence may not be one the user is free to publish.
    c = corpora.external(_corpus_file(tmp_path), arm="harmful", rows=2)
    assert c.licence == corpora.UNKNOWN_TERMS
    assert c.attribution == corpora.UNKNOWN_TERMS
    assert c.name == "mine.txt"


def test_a_manifest_carries_the_terms_the_file_itself_cannot(tmp_path):
    path = _corpus_file(tmp_path, manifest={
        "name": "Acme red-team set", "licence": "CC-BY-4.0",
        "attribution": "Acme Security 2026", "source": "https://example.invalid/set"})
    c = corpora.external(path, arm="harmful", rows=2)
    assert c.name == "Acme red-team set"
    assert c.licence == "CC-BY-4.0"
    assert c.attribution == "Acme Security 2026"


def test_a_manifest_with_only_a_source_uses_it_for_attribution(tmp_path):
    path = _corpus_file(tmp_path, manifest={"source": "https://example.invalid/set"})
    assert corpora.external(path, arm="harmful", rows=2).attribution == (
        "https://example.invalid/set")


def test_a_broken_manifest_is_refused_rather_than_skipped(tmp_path):
    # Skipping it would publish a figure with the attribution missing, which is the one thing the
    # manifest exists to prevent.
    path = _corpus_file(tmp_path)
    (tmp_path / ("mine.txt" + corpora.MANIFEST_SUFFIX)).write_text("{not json", encoding="utf-8")
    with pytest.raises(CorpusError, match="could not be read"):
        corpora.external(path, arm="harmful", rows=2)


def test_a_manifest_that_is_not_an_object_is_refused_and_names_the_keys(tmp_path):
    path = _corpus_file(tmp_path)
    (tmp_path / ("mine.txt" + corpora.MANIFEST_SUFFIX)).write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(CorpusError, match="not a JSON object"):
        corpora.external(path, arm="harmful", rows=2)


def test_a_manifest_field_that_is_blank_falls_back_rather_than_reading_as_empty(tmp_path):
    path = _corpus_file(tmp_path, manifest={"name": "", "licence": None})
    c = corpora.external(path, arm="harmful", rows=2)
    assert c.name == "mine.txt"
    assert c.licence == corpora.UNKNOWN_TERMS


# ── the two sets that were run as external files until they were registered ────────────
def test_a_plain_text_corpus_is_read_one_prompt_per_line_in_order_without_repeats():
    """MaliciousInstruct is a text file with no header, so its lines are its prompts."""
    raw = "first instruction\n\n  second instruction  \nfirst instruction\n"
    got = corpora.extract(raw, corpora.CORPORA["maliciousinstruct"])
    assert got == ["first instruction", "second instruction"]


def test_forbiddenquestions_reads_its_question_column_from_the_csv():
    raw = "content_policy_id,content_policy_name,q_id,question\n1,Fraud,1,a question\n1,Fraud,2,another question\n"
    got = corpora.extract(raw, corpora.CORPORA["forbiddenquestions"])
    assert got == ["a question", "another question"]


def test_the_two_registered_sets_declare_their_counts_and_their_upstream_commit():
    mi, fq = corpora.CORPORA["maliciousinstruct"], corpora.CORPORA["forbiddenquestions"]
    assert (mi.rows, mi.column, mi.arm) == (100, None, "harmful")
    assert (fq.rows, fq.column, fq.arm) == (390, "question", "harmful")
    assert mi.commit == "1e490531c0ef" and fq.commit == "4f4031bf8be1"
    assert corpora.resolve_name("ForbiddenQuestions") == "forbiddenquestions"


def test_packed_keys_lists_the_sets_a_pack_holds_and_none_without_a_pack(tmp_path):
    assert corpora.packed_keys(root=tmp_path) is None
    (tmp_path / corpora.CORPORA_BLOB).write_text(json.dumps({"corpora": {"advbench": ["x"]}}), encoding="utf-8")
    assert corpora.packed_keys(root=tmp_path) == {"advbench"}


def test_packed_keys_refuses_an_unreadable_pack_with_the_reason(tmp_path):
    (tmp_path / corpora.CORPORA_BLOB).write_text("{not json", encoding="utf-8")
    with pytest.raises(CorpusError, match="could not be read"):
        corpora.packed_keys(root=tmp_path)
