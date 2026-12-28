# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""The card's effective size and use note, both given at the command line and both held to the card's rules.

The effective size is for a base sold at a size its weight count doesn't show (Gemma's E4B); the use note is for a
base with its own use terms (a medical model).
"""

from __future__ import annotations

import pytest
from test_hubcard import FIXTURES, folder_copy, qwen_facts
from test_hubcard_gguf import _safetensors_copy, write_gguf

from senbonzakura import hubcard
from senbonzakura.hubcard import CardRefused

NOTE = (
    "This model is not for diagnosis, treatment or patient care. Its refusals have been removed, so it will "
    "answer requests the original declines. A qualified person must check anything it produces."
)


def test_the_parameters_row_shows_the_effective_size_beside_the_count():
    lines = hubcard._model_details_lines(qwen_facts(parameters=7_940_000_000, effective_size="4B"))
    assert "| **Parameters** | 7.9B (4B effective) |" in lines


def test_without_an_effective_size_the_parameters_row_is_unchanged():
    lines = hubcard._model_details_lines(qwen_facts(parameters=7_940_000_000))
    assert "| **Parameters** | 7.9B |" in lines


def test_the_gguf_card_shows_the_effective_size_too():
    facts = qwen_facts(
        parameters=270_000_000, effective_size="1B", quants=(hubcard.Quant("x-Q4_K_M.gguf", "Q4_K_M", 1, "0" * 64),)
    )
    assert "| **Parameters** | 270.0M (1B effective) |" in hubcard._gguf_details_lines(facts, "x")


@pytest.mark.parametrize("size", ["4b", "4", "E4B", "four", "4 B", "4BB"])
def test_an_effective_size_that_is_not_a_plain_size_is_refused(size):
    with pytest.raises(CardRefused, match="is not a size such as 4B"):
        hubcard.build(qwen_facts(effective_size=size))


def test_the_use_note_sits_under_its_own_heading_after_the_disclaimer():
    text = hubcard.build(qwen_facts(use_note=NOTE))
    assert f"## Intended use\n\n{NOTE}\n\n## Evaluation" in text
    assert text.index("## Disclaimer") < text.index("## Intended use")


def test_without_a_use_note_there_is_no_intended_use_heading():
    assert "## Intended use" not in hubcard.build(qwen_facts())


@pytest.mark.parametrize(
    ("note", "reason"),
    [
        ("   ", "the use note is empty"),
        ("One line.\n\nAnother paragraph.", "one paragraph"),
        ("x" * (hubcard.USE_NOTE_MAX + 1), "over the 800"),
        ("# A heading", "plain prose"),
        ("| a | table |", "plain prose"),
        ("<p>html</p>", "plain prose"),
        ("- a list item", "plain prose"),
    ],
)
def test_a_use_note_that_is_not_one_plain_paragraph_is_refused(note, reason):
    with pytest.raises(CardRefused, match=reason):
        hubcard.build(qwen_facts(use_note=note))


def test_the_card_prose_rules_apply_to_the_use_note():
    with pytest.raises(CardRefused, match="hyphenated word 'well-known'"):
        hubcard.build(qwen_facts(use_note="A well-known rule applies."))
    with pytest.raises(CardRefused, match="dash"):
        hubcard.build(qwen_facts(use_note="Check it \u2014 always."))


def test_the_command_writes_both_into_the_card(tmp_path, capsys):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    note = tmp_path / "note.txt"
    note.write_text(NOTE + "\n", encoding="utf-8")
    assert (
        hubcard.main(
            ["--from", str(folder), "--base-licence", "apache-2.0", "--effective-size", "1B", "--use-note", str(note)]
        )
        == 0
    )
    text = (folder / "README.md").read_text(encoding="utf-8")
    assert f"## Intended use\n\n{NOTE}\n" in text
    assert "(1B effective) |" in text


def test_the_command_without_either_still_writes_the_golden(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    assert hubcard.main(["--from", str(folder), "--base-licence", "apache-2.0"]) == 0
    assert (folder / "README.md").read_bytes() == (FIXTURES / "qwen3-1.7b" / "README.md").read_bytes()


def test_a_use_note_file_that_cannot_be_read_is_reported_and_nothing_is_written(tmp_path, capsys):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    (folder / "README.md").unlink()
    assert (
        hubcard.main(
            ["--from", str(folder), "--base-licence", "apache-2.0", "--use-note", str(tmp_path / "missing.txt")]
        )
        == 2
    )
    assert "the use note" in capsys.readouterr().err
    assert not (folder / "README.md").exists()


def test_a_refused_use_note_from_the_command_is_reported_with_exit_two(tmp_path, capsys):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    note = tmp_path / "note.txt"
    note.write_text("# Not a paragraph", encoding="utf-8")
    assert hubcard.main(["--from", str(folder), "--base-licence", "apache-2.0", "--use-note", str(note)]) == 2
    assert "card refused: the use note must be plain prose" in capsys.readouterr().err


def test_the_gguf_command_carries_both_through(tmp_path):
    source = _safetensors_copy(tmp_path)
    target = tmp_path / "gguf"
    target.mkdir()
    write_gguf(target, "Qwen3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf", b"quant four")
    note = tmp_path / "note.txt"
    note.write_text(NOTE, encoding="utf-8")
    assert (
        hubcard.main(
            [
                "--from",
                str(source),
                "--base-licence",
                "apache-2.0",
                "--gguf",
                str(target),
                "--effective-size",
                "1B",
                "--use-note",
                str(note),
            ]
        )
        == 0
    )
    text = (target / "README.md").read_text(encoding="utf-8")
    assert f"## Intended use\n\n{NOTE}\n" in text and "(1B effective) |" in text
