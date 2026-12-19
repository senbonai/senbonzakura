# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The wording of the open package's messages a person reads.

Each reworded site keeps every fact the old message carried and carries no word from the mechanism list. The
scanner in `tools/xtask` checks the source; these tests check the text the functions produce.
"""
import re

import pytest

from senbonzakura import bundled, gguf_io, modelload, resources
from senbonzakura import parser as open_parser

MECHANISM = re.compile(r"(?i)sandbox|\bcage|\bjail|isolat|bubblewrap|\bbwrap|seccomp|namespace|appcontainer"
                       r"|seatbelt|landlock|job object|chroot|gvisor|container")


def test_a_bundled_track_too_short_to_read_says_it_is_a_bundled_track():
    with pytest.raises(ValueError) as caught:
        bundled.unpack(b"SBZ1")
    text = str(caught.value)
    assert text.startswith("the bundled track is too short to be a valid bundled track;"), text
    assert "the package install is incomplete or truncated." in text, text
    assert not MECHANISM.search(text), text


def test_a_bundled_track_with_the_wrong_start_is_named_as_not_ours_and_says_reinstall():
    blob = bytearray(bundled.pack(b"payload" * 40))
    blob[0:4] = b"XXXX"
    with pytest.raises(ValueError) as caught:
        bundled.unpack(bytes(blob))
    text = str(caught.value)
    assert "so it is not a senbonzakura bundled track. Reinstall the package." in text, text
    assert not MECHANISM.search(text), text


def test_a_gguf_file_with_no_weights_is_described_as_a_gguf_file(monkeypatch):
    monkeypatch.setattr(gguf_io, "read_header", lambda path: {"tensor_count": 0, "architecture": "llama"})
    with pytest.raises(gguf_io.GGUFError) as caught:
        gguf_io.verify("model.gguf", min_tensors=1)
    text = str(caught.value)
    assert "A GGUF file with a valid header and no weights in it loads and answers nonsense." in text, text
    assert not MECHANISM.search(text), text


def test_the_memory_note_for_a_capped_machine_says_what_the_figure_means(monkeypatch):
    monkeypatch.setattr(resources, "host_memory_budget", lambda **k: (7 * 10**9, "cgroup"))
    monkeypatch.setattr(resources, "cgroup_memory_limit", lambda: 8 * 10**9)
    monkeypatch.setattr(resources, "cgroup_memory_current", lambda: 10**9)
    import accelerate.utils
    monkeypatch.setattr(accelerate.utils, "get_max_memory",
                        lambda *a, **k: {0: 48 * 10**9, "cpu": 540 * 10**9})
    said = []
    modelload._corrected_max_memory(said.append)
    notes = [line for line in said if "meminfo reports" in line]
    assert len(notes) == 1, said
    note = notes[0]
    assert "On a hosted or shared machine that file describes the whole host, not this app's share." in note, note
    assert not MECHANISM.search(note), note


def test_the_ablation_method_help_keeps_the_one_direction_fact_in_plain_words():
    ap = open_parser.build_parser(full=True)
    action = next(a for a in ap._actions if "--method" in a.option_strings)
    assert "which keeps the search apart from the direction count." in action.help, action.help
    assert not MECHANISM.search(action.help), action.help
