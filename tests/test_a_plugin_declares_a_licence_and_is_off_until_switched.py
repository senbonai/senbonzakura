# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The plugin licence field, and the switch that keeps installed plugins off.

Two decisions are held here. The licence is OPTIONAL: a plugin that declares one has it checked at the boundary,
and one that declares none is reported as not declared, so the contract version does not move. Discovery of
installed plugins is OFF in this build, so a registered plugin is never imported unless the constant is changed,
and while it is off every listing still names the plugin and says why it is not loaded.
"""
from __future__ import annotations

import pytest

from senbonzakura import pluginhost, plugins


def _manifest(**over):
    base = {"protocol": plugins.PROTOCOL, "name": "thing", "kind": "instrument",
            "title": "a thing", "produces": ["one"]}
    base.update(over)
    return base


# ── the licence field ───────────────────────────────────────────────────────────────────────────


def test_a_manifest_with_no_licence_is_accepted_and_reports_it_as_not_declared():
    m = plugins.validate_manifest(_manifest(), plugin="thing", transport="in-process")
    assert m.licence == ""


def test_a_declared_licence_is_kept_with_its_surrounding_space_removed():
    m = plugins.validate_manifest(_manifest(licence="  AGPL-3.0-or-later  "),
                                  plugin="thing", transport="in-process")
    assert m.licence == "AGPL-3.0-or-later"


def test_a_compound_spdx_expression_with_spaces_and_brackets_is_accepted():
    m = plugins.validate_manifest(_manifest(licence="(MIT OR Apache-2.0) AND BSD+"),
                                  plugin="thing", transport="in-process")
    assert m.licence == "(MIT OR Apache-2.0) AND BSD+"


def test_a_licence_at_exactly_the_length_cap_is_accepted():
    text = "A" * plugins.MAX_LICENCE
    m = plugins.validate_manifest(_manifest(licence=text), plugin="thing", transport="in-process")
    assert m.licence == text


def test_a_licence_one_character_over_the_cap_is_refused_with_both_lengths():
    text = "A" * (plugins.MAX_LICENCE + 1)
    with pytest.raises(plugins.PluginContractError, match=f"{plugins.MAX_LICENCE + 1} characters"):
        plugins.validate_manifest(_manifest(licence=text), plugin="thing", transport="in-process")


@pytest.mark.parametrize("value", [7, ["MIT"], {"id": "MIT"}, None])
def test_a_licence_that_is_not_a_string_is_refused_with_its_type_named(value):
    with pytest.raises(plugins.PluginContractError, match=r"as .* and it must be a string"):
        plugins.validate_manifest(_manifest(licence=value), plugin="thing", transport="in-process")


@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_an_empty_licence_is_refused_because_a_blank_would_print_in_a_report(value):
    with pytest.raises(plugins.PluginContractError, match="empty licence"):
        plugins.validate_manifest(_manifest(licence=value), plugin="thing", transport="in-process")


def test_a_licence_with_characters_outside_an_spdx_expression_is_refused_and_they_are_named():
    with pytest.raises(plugins.PluginContractError, match="characters an SPDX expression does not use") as caught:
        plugins.validate_manifest(_manifest(licence="MIT/none"), plugin="thing", transport="in-process")
    assert "'/'" in str(caught.value)


def test_a_licence_with_a_newline_inside_it_is_refused_rather_than_printed_across_two_lines():
    with pytest.raises(plugins.PluginContractError, match="characters an SPDX expression does not use"):
        plugins.validate_manifest(_manifest(licence="MIT\nGPL"), plugin="thing", transport="in-process")


def test_the_manifest_dataclass_defaults_its_licence_to_not_declared():
    m = plugins.Manifest(name="a", protocol=plugins.PROTOCOL, kind="instrument", title="t")
    assert m.licence == ""


def test_our_own_instruments_declare_the_package_licence_through_the_in_process_host():
    manifest = pluginhost.in_process("gate").describe()
    assert manifest.licence == "PolyForm-Noncommercial-1.0.0"


def test_the_protocol_document_names_the_optional_licence_and_its_cap():
    doc = plugins.protocol_document()
    assert "licence" in doc["manifest"]
    assert "optional" in doc["manifest"]["licence"]
    assert doc["limits"]["max_licence_characters"] == plugins.MAX_LICENCE


def test_the_protocol_version_does_not_move_for_an_optional_field():
    """The public page says a new optional field leaves the version alone. This pins that promise to the constant."""
    assert plugins.PROTOCOL == "senbonzakura-plugin/1"


# ── discovery is off in this build ──────────────────────────────────────────────────────────────


class _Recording:
    """A plugin loader that records whether anybody called it. A switched-off build must never call it."""

    def __init__(self, name):
        self.name = name
        self.called = False

    def __call__(self):
        self.called = True
        return _Provider()


class _Provider:
    def run(self, inputs):
        return {"ok": True}


class _FakeEntryPoint:
    def __init__(self, name, value, loader):
        self.name, self.value, self._loader = name, value, loader

    def load(self):
        return self._loader()


def test_discovery_is_off_by_default_and_is_a_constant_rather_than_an_environment_setting():
    assert plugins.DISCOVERY_ENABLED is False


def test_installed_returns_nothing_and_imports_nothing_while_discovery_is_off(monkeypatch):
    loader = _Recording("good")
    monkeypatch.setattr(plugins, "_entry_points", lambda: [_FakeEntryPoint("good", "pkg:thing", loader)])
    assert plugins.installed() == {}
    assert loader.called is False


def test_resolve_names_a_switched_off_plugin_instead_of_calling_it_missing(monkeypatch):
    loader = _Recording("good")
    monkeypatch.setattr(plugins, "_entry_points", lambda: [_FakeEntryPoint("good", "pkg:thing", loader)])
    with pytest.raises(plugins.PluginUnavailableError, match="switched off in this"):
        plugins.resolve("good")
    assert loader.called is False


def test_resolve_for_a_name_nobody_registered_still_says_none_is_installed(monkeypatch):
    monkeypatch.setattr(plugins, "_entry_points", list)
    with pytest.raises(plugins.PluginUnavailableError, match="none is installed"):
        plugins.resolve("absent")


def test_describe_all_lists_a_switched_off_plugin_with_its_reason_and_imports_nothing(monkeypatch):
    loader = _Recording("good")
    monkeypatch.setattr(plugins, "_entry_points", lambda: [_FakeEntryPoint("good", "pkg:thing", loader)])
    listed = plugins.describe_all()
    assert isinstance(listed["good"], plugins.PluginUnavailableError)
    assert "switched off" in str(listed["good"])
    assert loader.called is False


class _Described(_Provider):
    def describe(self):
        return {"protocol": plugins.PROTOCOL, "name": "good", "kind": "instrument", "title": "a thing"}


def test_describe_all_keeps_an_explicitly_named_transport_over_a_switched_off_one_of_the_same_name(monkeypatch):
    loader = _Recording("good")
    monkeypatch.setattr(plugins, "_entry_points", lambda: [_FakeEntryPoint("good", "pkg:thing", loader)])
    listed = plugins.describe_all(extra={"good": plugins.InProcess("good", _Described())})
    assert isinstance(listed["good"], plugins.Manifest)
    assert listed["good"].transport == "in-process"
    assert loader.called is False


def test_describe_all_sorts_its_listing_whether_or_not_discovery_is_on(monkeypatch):
    monkeypatch.setattr(plugins, "_entry_points", lambda: [
        _FakeEntryPoint("zeta", "pkg:thing", _Recording("zeta")),
        _FakeEntryPoint("alpha", "pkg:thing", _Recording("alpha"))])
    assert list(plugins.describe_all()) == ["alpha", "zeta"]


def test_switching_discovery_on_loads_the_plugin_and_reports_its_licence(monkeypatch):
    class _Licensed(_Provider):
        def describe(self):
            return {"protocol": plugins.PROTOCOL, "name": "good", "kind": "instrument",
                    "title": "a thing", "licence": "MIT"}

    monkeypatch.setattr(plugins, "DISCOVERY_ENABLED", True)
    monkeypatch.setattr(plugins, "_entry_points",
                        lambda: [_FakeEntryPoint("good", "pkg:thing", _Licensed)])
    listed = plugins.describe_all()
    assert listed["good"].licence == "MIT"
    assert listed["good"].transport == "in-process"
