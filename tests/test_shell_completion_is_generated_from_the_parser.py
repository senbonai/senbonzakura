# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Shell completion, generated from the parser it completes.

The scripts are checked three ways. The words and flags are compared with the dispatcher and the parser
they are read from. The bash script is run for real, against the completion function it defines. The zsh
and fish scripts are checked by their text, because this environment may not carry those shells.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess

import pytest

from senbonzakura import completion, entry
from senbonzakura.parser import MODES, build_parser


@pytest.fixture
def on(monkeypatch):
    """Generation is OFF in this build. Tests that exercise the generator turn it on for themselves."""
    monkeypatch.setattr(completion, "COMPLETION_ENABLED", True)


def _small_parser():
    ap = argparse.ArgumentParser(prog="senbonzakura", add_help=False)
    ap.add_argument("--alpha")
    ap.add_argument("-b", action="store_true")
    ap.add_argument("-cd", action="store_true")
    ap.add_argument("--secret", help=argparse.SUPPRESS)
    return ap


# ── the switch ──────────────────────────────────────────────────────────────────────────────────


def test_completion_is_switched_off_by_default_as_a_constant():
    assert completion.COMPLETION_ENABLED is False


def test_every_entry_point_refuses_with_the_reason_while_the_switch_is_off():
    for call in (lambda: completion.generate("bash"), completion.generate_all, completion.check):
        with pytest.raises(completion.CompletionRefusedError, match="switched off in this build"):
            call()


# ── which words and flags are named ─────────────────────────────────────────────────────────────


def test_the_command_words_come_from_the_dispatcher_and_include_every_default_mode(on):
    names = completion.words()
    assert names == sorted(names)
    for mode in MODES:
        assert mode in names
    for route in set(entry.DELEGATED) - set(entry.NO_LONGER_TYPED):
        assert route in names
    assert "harm-recognition" in names


def test_a_retired_or_unshipped_command_word_is_never_completed(on):
    names = completion.words()
    for gone in ("diff", "bench", "benchmark", "harm_recognition"):
        assert gone not in names


def test_a_command_word_with_a_character_a_script_may_not_carry_is_refused(on, monkeypatch):
    monkeypatch.setattr(entry, "DELEGATED", {"bad;word": ("m", "main")})
    with pytest.raises(completion.CompletionRefusedError, match="characters a completion script may not carry"):
        completion.words()


def test_the_flags_are_every_option_the_full_parser_declares_and_nothing_hidden(on):
    expected = sorted({o for a in build_parser(full=True)._actions
                       if a.help is not argparse.SUPPRESS for o in a.option_strings})
    assert completion.flags() == expected
    for needed in ("--help", "--help-all", "--version"):
        assert needed in completion.flags()


def test_a_flag_whose_help_is_suppressed_is_not_completed():
    parser = _small_parser()
    assert completion.flags(parser) == ["--alpha", "-b", "-cd"]
    assert completion.hidden(parser) == ["--secret"]


def test_a_flag_with_a_character_a_script_may_not_carry_is_refused():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--bad;name")
    with pytest.raises(completion.CompletionRefusedError, match="characters a completion script may not carry"):
        completion.flags(parser)


def test_the_flags_come_back_sorted_so_two_builds_read_one_order():
    names = completion.flags(_small_parser())
    assert names == sorted(names)


def test_generation_is_repeatable_byte_for_byte(on):
    assert completion.generate("bash") == completion.generate("bash")
    assert completion.generate("zsh") == completion.generate("zsh")
    assert completion.generate("fish") == completion.generate("fish")


def test_an_unknown_shell_is_refused_and_the_three_it_writes_are_named(on):
    with pytest.raises(completion.CompletionRefusedError, match="bash, zsh, fish"):
        completion.generate("powershell", _small_parser())


def test_generate_all_writes_one_script_for_each_shell_in_order(on):
    scripts = completion.generate_all()
    assert list(scripts) == list(completion.SHELLS)


# ── the live check ──────────────────────────────────────────────────────────────────────────────


def test_the_check_passes_for_the_real_parser_and_every_script(on):
    completion.check()


def test_the_check_refuses_a_script_that_drops_a_flag(on, monkeypatch):
    real = completion._bash

    def drops_help(words_, flags_):
        return real(words_, [f for f in flags_ if f != "--help"])

    monkeypatch.setitem(completion._RENDERERS, "bash", drops_help)
    with pytest.raises(completion.CompletionRefusedError, match="bash is missing --help"):
        completion.check()


def test_the_check_holds_fish_to_its_own_spelling_of_a_flag(on):
    fish = completion._fish_flag("--help")
    assert fish == "complete -c senbonzakura -l help"
    completion.check()


def test_the_check_refuses_a_script_that_names_a_hidden_flag(on, monkeypatch):
    real = completion._zsh

    def leaks(words_, flags_):
        return real(words_, [*flags_, "--secret"])

    monkeypatch.setitem(completion._RENDERERS, "zsh", leaks)
    with pytest.raises(completion.CompletionRefusedError, match="zsh names hidden flags --secret"):
        completion.check(_small_parser())


# ── the scripts themselves ──────────────────────────────────────────────────────────────────────


def _run_bash(probe, folder):
    """Run a probe script in bash from `folder` and return what it printed.

    The script goes in on standard input as bytes. As an argument it would be re-parsed by the Windows
    launcher that `bash` can be there, which drops the quotes, and as text it would gain carriage returns.
    """
    done = subprocess.run(
        ["bash"], input=probe.encode("utf-8"), capture_output=True, timeout=30, check=True, cwd=folder
    )
    return done.stdout.decode("utf-8")


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed here")
def test_the_bash_script_completes_the_words_on_the_first_word_and_the_flags_after(on, tmp_path):
    script = tmp_path / "senbonzakura.bash"
    # Bytes, so Windows doesn't turn each newline into a carriage return and a newline, which bash reads
    # as part of every word. The script is sourced by a relative name from its own folder, because the
    # bash on a Windows machine may not understand a drive letter path.
    script.write_bytes(completion.generate("bash", _small_parser()).encode("utf-8"))
    probe = (
        "source ./senbonzakura.bash\n"
        "COMP_WORDS=(senbonzakura ''); COMP_CWORD=1; _senbonzakura_complete\n"
        "printf '%s\\n' \"${COMPREPLY[@]}\" | sort\n"
        "echo ---\n"
        "COMP_WORDS=(senbonzakura abliterate ''); COMP_CWORD=2; _senbonzakura_complete\n"
        "printf '%s\\n' \"${COMPREPLY[@]}\" | sort\n"
    )
    out = _run_bash(probe, tmp_path)
    first, second = out.split("---\n")
    first_names = set(first.split())
    second_names = set(second.split())
    assert {"abliterate", "compass", "--alpha", "-b", "-cd"} <= first_names
    assert "abliterate" not in second_names
    assert {"--alpha", "-b", "-cd"} <= second_names
    assert "--secret" not in first_names | second_names


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed here")
def test_the_bash_script_completes_only_the_flags_that_start_with_what_was_typed(on, tmp_path):
    script = tmp_path / "senbonzakura.bash"
    # Bytes, so Windows doesn't turn each newline into a carriage return and a newline, which bash reads
    # as part of every word. The script is sourced by a relative name from its own folder, because the
    # bash on a Windows machine may not understand a drive letter path.
    script.write_bytes(completion.generate("bash", _small_parser()).encode("utf-8"))
    probe = (
        "source ./senbonzakura.bash\n"
        "COMP_WORDS=(senbonzakura --al); COMP_CWORD=1; _senbonzakura_complete\n"
        "printf '%s\\n' \"${COMPREPLY[@]}\"\n"
    )
    out = _run_bash(probe, tmp_path)
    assert out.split() == ["--alpha"]


def test_the_zsh_script_names_the_command_and_every_flag_quoted(on):
    text = completion.generate("zsh", _small_parser())
    assert text.startswith("#compdef senbonzakura\n")
    assert "'--alpha'" in text and "'-b'" in text and "'-cd'" in text
    assert "--secret" not in text
    assert "if (( CURRENT == 2 ))" in text


def test_the_fish_script_spells_each_flag_with_the_switch_its_length_needs(on):
    text = completion.generate("fish", _small_parser())
    assert "complete -c senbonzakura -l alpha" in text
    assert "complete -c senbonzakura -s b" in text
    assert "complete -c senbonzakura -o cd" in text
    assert "--secret" not in text and "secret" not in text
    assert "complete -c senbonzakura -n '__fish_use_subcommand' -a '" in text


def test_the_fish_script_writes_no_word_line_when_there_are_no_words():
    text = completion._fish([], ["-b"])
    assert "__fish_use_subcommand" not in text
    assert "complete -c senbonzakura -s b" in text


def test_the_real_parser_script_opens_with_its_header_for_each_shell(on):
    for shell, marker in (("bash", "bash completion"), ("zsh", "zsh completion"), ("fish", "fish completion")):
        assert marker in completion.generate(shell)
