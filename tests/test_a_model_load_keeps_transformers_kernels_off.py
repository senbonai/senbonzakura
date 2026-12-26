# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Every model load keeps transformers' kernels off, and says so in its provenance.

WHY THIS EXISTS

transformers 5.25.0 made `kernels` a base dependency and turned them on by default in
`from_pretrained` (`use_kernels=True`). The release notes say that changes the numerical
path, so an unpinned install could move every published measurement without a word in our
code. The load helper therefore passes `use_kernels=False` whenever the installed transformers
has the switch, and the provenance block records the setting next to the version.

These tests mock `from_pretrained`, so no weights are downloaded. They read the keyword the
helper actually passes, which is the part that would silently regress.
"""

from __future__ import annotations

from typing import ClassVar

import pytest

from senbonzakura import crashsafe, safeweights


class _NamesTheSwitch:
    """A stand-in model class whose `from_pretrained` names `use_kernels`, as 5.25 does."""

    calls: ClassVar[list[dict]] = []

    @classmethod
    def from_pretrained(cls, path, *, use_kernels=None, **kwargs):
        cls.calls.append({"path": path, "use_kernels": use_kernels, **kwargs})
        return object()


class _NoSwitch:
    """A stand-in model class whose `from_pretrained` only takes `**kwargs`, as 5.21 does."""

    calls: ClassVar[list[dict]] = []

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        cls.calls.append({"path": path, **kwargs})
        return object()


@pytest.fixture(autouse=True)
def _reset_calls():
    _NamesTheSwitch.calls = []
    _NoSwitch.calls = []


def _at(monkeypatch, version):
    monkeypatch.setattr(safeweights, "installed_transformers_version", lambda: version)


def test_a_load_on_5_25_passes_use_kernels_false(monkeypatch):
    _at(monkeypatch, "5.25.0")
    safeweights.load_pretrained_model(_NamesTheSwitch, "/models/a-folder")
    assert _NamesTheSwitch.calls[0]["use_kernels"] is False


def test_a_load_on_5_21_passes_nothing_because_kernels_are_off_by_default(monkeypatch):
    _at(monkeypatch, "5.21.0")
    safeweights.load_pretrained_model(_NoSwitch, "/models/a-folder")
    assert "use_kernels" not in _NoSwitch.calls[0]


def test_a_load_on_5_25_through_a_class_without_the_switch_is_refused(monkeypatch):
    _at(monkeypatch, "5.25.0")
    with pytest.raises(safeweights.KernelSettingError, match="does not take use_kernels"):
        safeweights.load_pretrained_model(_NoSwitch, "/models/a-folder")
    assert _NoSwitch.calls == []


def test_a_caller_cannot_switch_kernels_on(monkeypatch):
    _at(monkeypatch, "5.25.0")
    with pytest.raises(ValueError, match="cannot be switched on"):
        safeweights.load_pretrained_model(_NamesTheSwitch, "/models/a-folder", use_kernels=True)
    assert _NamesTheSwitch.calls == []


def test_a_caller_may_restate_the_opt_out(monkeypatch):
    _at(monkeypatch, "5.25.0")
    safeweights.load_pretrained_model(_NamesTheSwitch, "/models/a-folder", use_kernels=False)
    assert _NamesTheSwitch.calls[0]["use_kernels"] is False


def test_kernel_opt_out_is_passed_on_5_25_and_later(monkeypatch):
    _at(monkeypatch, "5.25.0.dev0")
    assert safeweights.kernel_opt_out(_NamesTheSwitch) == {"use_kernels": False}


def test_kernel_opt_out_is_empty_before_5_25_for_a_class_without_the_switch(monkeypatch):
    _at(monkeypatch, "5.21.0")
    assert safeweights.kernel_opt_out(_NoSwitch) == {}


def test_a_transformers_loader_that_reads_the_switch_from_kwargs_is_passed_it(monkeypatch):
    """Transformers 5.26 pops `use_kernels` out of `**kwargs` rather than naming it, and is trusted for that."""
    transformers = pytest.importorskip("transformers")
    _at(monkeypatch, "5.26.0")
    assert safeweights.kernel_opt_out(transformers.PreTrainedModel) == {"use_kernels": False}


def test_the_provenance_records_the_version_and_the_setting(monkeypatch):
    _at(monkeypatch, "5.25.0")
    assert safeweights.kernel_setting() == {"transformers": "5.25.0", "use_kernels": False}
    _at(monkeypatch, "5.21.0")
    assert safeweights.kernel_setting() == {
        "transformers": "5.21.0", "use_kernels": "off by default before 5.25",
    }


def test_run_provenance_carries_the_kernel_setting(monkeypatch):
    _at(monkeypatch, "5.25.0")
    block = crashsafe.provenance(device="cpu")
    assert block["transformers_kernels"] == {"transformers": "5.25.0", "use_kernels": False}


@pytest.mark.parametrize(
    ("text", "release"),
    [("5.25.0", (5, 25)), ("5.25", (5, 25)), ("5.2rc1", (5, 2)), ("6.0.0", (6, 0)), ("", ())],
)
def test_release_tuple_reads_the_leading_numbers(text, release):
    assert safeweights._release_tuple(text) == release


@pytest.mark.parametrize(("text", "release"), [("5.rc1", (5,)), ("rc1.5", ())])
def test_release_tuple_stops_at_the_first_piece_that_is_not_a_number(text, release):
    assert safeweights._release_tuple(text) == release


def test_a_version_with_no_numbers_is_before_the_kernel_default(monkeypatch):
    _at(monkeypatch, "dev")
    assert safeweights.kernel_setting() == {"transformers": "dev", "use_kernels": "off by default before 5.25"}


def test_the_installed_transformers_version_is_read_from_package_metadata():
    version = safeweights.installed_transformers_version()
    assert isinstance(version, str)
    assert version[:1].isdigit()


def test_a_named_keyword_is_passed_off_even_before_the_kernel_default(monkeypatch):
    _at(monkeypatch, "5.24.9")
    assert safeweights.kernel_opt_out(_NamesTheSwitch) == {"use_kernels": False}


def test_a_refusal_names_the_loader_it_refused(monkeypatch):
    _at(monkeypatch, "5.25.0")
    with pytest.raises(safeweights.KernelSettingError) as info:
        safeweights.kernel_opt_out(_NoSwitch)
    assert "_NoSwitch.from_pretrained" in str(info.value)
