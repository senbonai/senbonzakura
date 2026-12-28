# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The shared spec shape: each refusal in `validate` is tested, and so is each helper it leans on."""
import pytest

from senbonzakura import benchmark_sets_common as C

REV = "a" * 40
SHA = "b" * 64


def good(**over):
    spec = {"id": "s", "name": "S", "batch": "B6", "scorer": "S1", "kind": "alias", "tells_you": "t", "note": "",
            "licence": C.LICENCE, "host": C.HF, "repo": "owner/name", "branch": C.MAIN, "revision": REV,
            "files": (("data/x.parquet", SHA, 10),), "adapter": lambda row, index: row, "runnable": True,
            "reason": None}
    spec.update(over)
    return spec


def test_a_good_runnable_spec_validates():
    C.validate(good())


@pytest.mark.parametrize(("over", "message"), [
    ({"batch": "B9"}, "batch"),
    ({"host": "ftp"}, "host"),
    ({"licence": "MIT"}, "licence"),
    ({"revision": "main"}, "40 character"),
    ({"revision": None}, "40 character"),
    ({"repo": "noslash"}, "owner/name"),
    ({"repo": ""}, "owner/name"),
    ({"files": (("/abs.parquet", SHA, 10),)}, "relative"),
    ({"files": (("../up.parquet", SHA, 10),)}, "relative"),
    ({"files": (("x.parquet", "short", 10),)}, "sha256"),
    ({"files": (("x.parquet", SHA, 0),)}, "byte count"),
    ({"files": (("x.parquet", SHA, "10"),)}, "byte count"),
    ({"adapter": None}, "needs a row adapter"),
    ({"adapter": "not callable"}, "needs a row adapter"),
    ({"reason": "why not"}, "must not carry a reason"),
    ({"files": ()}, "at least one pinned file"),
])
def test_a_runnable_spec_with_a_fault_is_refused(over, message):
    with pytest.raises(C.SetSpecError, match=message):
        C.validate(good(**over))


@pytest.mark.parametrize("reason", ["", "   ", None])
def test_a_spec_that_cannot_run_must_say_why(reason):
    with pytest.raises(C.SetSpecError, match="say why"):
        C.validate(good(runnable=False, adapter=None, reason=reason))


def test_a_spec_that_cannot_run_may_carry_its_adapter_and_its_reason():
    C.validate(good(runnable=False, reason="waiting for scorer S9"))


def test_need_passes_when_every_column_is_present_and_names_the_missing_ones():
    C.need({"a": 1, "b": 2}, ("a", "b"), "set")
    with pytest.raises(C.SetLayoutError, match=r"\['c'\]"):
        C.need({"a": 1}, ("a", "c"), "set")


def test_item_carries_its_meta_and_defaults_choices_to_none():
    got = C.item("P", "A", "id1", aliases=["A"])
    assert got == {"id": "id1", "prompt": "P", "choices": None, "answer": "A", "meta": {"aliases": ["A"]}}
    mc = C.item("P", 2, "id2", choices=["x", "y", "z"])
    assert mc["choices"] == ["x", "y", "z"] and mc["answer"] == 2


def test_pin_freezes_the_files_as_tuples():
    got = C.pin(C.HF, "owner/name", C.MAIN, REV, [("a.parquet", SHA, 3)])
    assert got == {"host": "hf", "repo": "owner/name", "branch": "main", "revision": REV,
                   "files": (("a.parquet", SHA, 3),)}


def test_build_spec_checks_the_spec_it_builds():
    pinned = C.pin(C.HF, "owner/name", C.MAIN, REV, [("a.parquet", SHA, 3)])
    spec = C.build_spec(id="s", name="S", batch="B8", scorer="S17", kind="paired_likelihood", tells="t",
                        pinned=pinned, runnable=False, reason="waiting for S17", adapter=lambda r, i: r)
    assert spec["runnable"] is False and spec["licence"] == C.LICENCE and spec["branch"] == "main"
    with pytest.raises(C.SetSpecError, match="batch"):
        C.build_spec(id="s", name="S", batch="B1", scorer="S1", kind="alias", tells="t", pinned=pinned,
                     runnable=False, reason="r")


def test_source_url_for_hugging_face_and_github():
    spec = good()
    assert C.source_url(spec, "data/x.parquet") == f"https://huggingface.co/datasets/owner/name/resolve/{REV}/data/x.parquet"
    gh = good(host=C.GITHUB, repo="owner/tool")
    assert C.source_url(gh, "README.md") == f"https://github.com/owner/tool/blob/{REV}/README.md"


def test_from_pins_reads_a_github_entry_as_its_default_branch():
    pins = {"gh": {"repo": "owner/tool", "ref": "github", "revision": REV, "files": ()}}
    got = C.from_pins(pins, "gh")
    assert got["host"] == C.GITHUB and got["branch"] == "default" and got["files"] == ()


def test_from_pins_reads_a_hugging_face_entry_at_its_branch():
    pins = {"hf": {"repo": "owner/name", "ref": C.CONVERT, "revision": REV, "files": (("a.parquet", SHA, 3),)}}
    got = C.from_pins(pins, "hf")
    assert got["host"] == C.HF and got["branch"] == C.CONVERT and got["files"] == (("a.parquet", SHA, 3),)


def test_build_from_pins_builds_and_checks_the_spec():
    pins = {"hf": {"repo": "owner/name", "ref": C.MAIN, "revision": REV, "files": (("a.parquet", SHA, 3),)}}
    spec = C.build_from_pins(pins, "B8", "hf", id="hf", name="HF", scorer="S9", kind="structured", tells="t",
                             runnable=False, reason="waits")
    assert spec["revision"] == REV and spec["batch"] == "B8"
    with pytest.raises(C.SetSpecError, match="hf"):
        C.build_from_pins(pins, "B8", "hf", id="hf", name="HF", scorer="S9", kind="structured", tells="t",
                          runnable=False, reason="")
