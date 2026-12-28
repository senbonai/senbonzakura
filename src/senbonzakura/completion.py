# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Shell completion for the command line, generated from the parser it completes.

WHAT IT WRITES

One completion script each for bash, zsh and fish. Each script names the command words (the
commands the dispatcher routes, the aliases, and the default modes) and the flags the full parser
declares. Nothing is typed twice: the words come from the dispatcher's own tables and the flags
come from `parser.build_parser(full=True)`, so a flag added to the parser is completed without
anybody editing this file, and a flag removed from the parser stops being completed the same day.

WHAT IT LEAVES OUT, AND WHY

A flag whose help is `argparse.SUPPRESS` is hidden on purpose, and it is not completed. The
default parser hides most of its flags this way, and the completion follows the same rule rather
than offering what the help refuses to show. The flags of the subcommands (`measure`, `score` and
the rest) live in their own modules and are not imported here, because importing them pulls in the
deep-learning stack; completing them is a later step. A retired command word is never completed.

WHY IT SHIPS SWITCHED OFF

`COMPLETION_ENABLED` is a constant set to `False`. The command line is not a public surface in this
build, so a script that names every flag is not something to hand out by accident. While the
switch is off, `generate` refuses with a plain reason rather than returning a script. The constant is
deliberately not read from the environment, for the same reason `plugins.DISCOVERY_ENABLED` is not.

WHY THE NAMES ARE CHECKED

The scripts are text that a shell runs when it completes a word, so a flag or word that carries a
quote, a semicolon or a space would be shell code. Every name is checked against a narrow pattern
before it is written, and a name outside it is refused rather than escaped.
"""
from __future__ import annotations

import argparse
import re

from . import entry
from ._lazyre import LazyPattern
from ._prog import PROG
from .parser import MODES, build_parser

#: The shells a script is written for. A closed set: asking for another name is refused.
SHELLS = ("bash", "zsh", "fish")

#: Whether completion scripts are generated at all. OFF in this build, and a constant rather than a
#: setting, for the reason given in the module docstring.
COMPLETION_ENABLED = False

#: The name the scripts complete. The console script's name, which is also the name a person types.
COMMAND = "senbonzakura"

#: A command word: lower-case letters, digits and hyphens, starting with a letter or digit.
_WORD = LazyPattern(r"^[a-z0-9][a-z0-9-]{0,63}$")

#: A flag: one or two dashes, then letters, digits and hyphens.
_FLAG = LazyPattern(r"^--?[A-Za-z0-9][A-Za-z0-9-]{0,63}$")


class CompletionRefusedError(Exception):
    """Completion was asked for in a way this build does not do, with the reason in the message."""


# The bare name predates the Error suffix; kept so existing imports keep working.
CompletionRefused = CompletionRefusedError


def _require_on():
    if not COMPLETION_ENABLED:
        raise CompletionRefusedError(
            "shell completion is switched off in this build, so no script is written. Nothing "
            "was generated.")


def words():
    """The command words, sorted: the dispatcher's own routes, its aliases and its default modes.

    Read from the same tables the dispatcher reads, minus the words it has retired, so the list
    cannot say a command runs when the dispatcher would refuse it.
    """
    found = sorted({*entry.DELEGATED, *entry.ALIASES, *MODES} - set(entry.NO_LONGER_TYPED))
    for word in found:
        if not _WORD.match(word):
            raise CompletionRefusedError(
                f"the command word {word!r} has characters a completion script may not carry, so "
                f"no script is written. Letters, digits and hyphens only.")
    return found


def flags(parser=None):
    """The flags a completion names: every option the parser declares, except the hidden ones.

    `parser` defaults to the full parser, so every flag the tool accepts is completed. A flag whose
    help is `SUPPRESS` is skipped, and that is the one rule a test holds this function to.
    """
    parser = parser if parser is not None else build_parser(full=True)
    out = set()
    for action in parser._actions:  # noqa: SLF001 - argparse exposes no public accessor
        if not action.option_strings or action.help is argparse.SUPPRESS:
            continue
        for option in action.option_strings:
            if not _FLAG.match(option):
                raise CompletionRefusedError(
                    f"the flag {option!r} has characters a completion script may not carry, so no "
                    f"script is written. Letters, digits and hyphens after the dashes only.")
            out.add(option)
    return sorted(out)


def hidden(parser=None):
    """The flags the parser declares but a completion must not name. Used by `check`."""
    parser = parser if parser is not None else build_parser(full=True)
    out = set()
    for action in parser._actions:  # noqa: SLF001 - as above
        if action.option_strings and action.help is argparse.SUPPRESS:
            out.update(action.option_strings)
    return sorted(out)


def _bash(command_words: list[str], command_flags: list[str]) -> str:
    everything = " ".join(command_words + command_flags)
    only_flags = " ".join(command_flags)
    return (
        f"# {PROG}: bash completion, generated from the command's parser. Do not edit by hand.\n"
        "_senbonzakura_complete() {\n"
        '    local cur="${COMP_WORDS[COMP_CWORD]}"\n'
        '    if [ "$COMP_CWORD" -eq 1 ]; then\n'
        f"        COMPREPLY=( $(compgen -W '{everything}' -- \"$cur\") )\n"
        "    else\n"
        f"        COMPREPLY=( $(compgen -W '{only_flags}' -- \"$cur\") )\n"
        "    fi\n"
        "}\n"
        f"complete -F _senbonzakura_complete {COMMAND}\n"
    )


def _zsh(command_words: list[str], command_flags: list[str]) -> str:
    word_list = " ".join(f"'{w}'" for w in command_words)
    flag_list = " ".join(f"'{f}'" for f in command_flags)
    return (
        "#compdef senbonzakura\n"
        f"# {PROG}: zsh completion, generated from the command's parser. Do not edit by hand.\n"
        "_senbonzakura() {\n"
        "    local -a words_list flags_list\n"
        f"    words_list=( {word_list} )\n"
        f"    flags_list=( {flag_list} )\n"
        "    if (( CURRENT == 2 )); then\n"
        "        compadd -- $words_list $flags_list\n"
        "    else\n"
        "        compadd -- $flags_list\n"
        "    fi\n"
        "}\n"
        '_senbonzakura "$@"\n'
    )


def _fish_flag(option: str) -> str:
    # Fish spells a long flag with `-l`, a single letter with `-s`, and any other single-dash name
    # with `-o`. Each is the spelling the flag already has, so nothing is renamed on the way out.
    if option.startswith("--"):
        return f"complete -c {COMMAND} -l {option[2:]}"
    if len(option) == 2:
        return f"complete -c {COMMAND} -s {option[1:]}"
    return f"complete -c {COMMAND} -o {option[1:]}"


def _fish(command_words: list[str], command_flags: list[str]) -> str:
    lines = [f"# {PROG}: fish completion, generated from the command's parser. Do not edit by hand."]
    if command_words:
        lines.append(f"complete -c {COMMAND} -n '__fish_use_subcommand' -a '{' '.join(command_words)}'")
    lines.extend(_fish_flag(option) for option in command_flags)
    return "\n".join(lines) + "\n"


_RENDERERS = {"bash": _bash, "zsh": _zsh, "fish": _fish}


def generate(shell: str, parser=None) -> str:
    """The completion script for one shell, built from the parser, or a refusal naming the reason."""
    _require_on()
    if shell not in _RENDERERS:
        raise CompletionRefusedError(
            f"no completion is written for {shell!r}. The shells this writes are "
            f"{', '.join(SHELLS)}.")
    return _RENDERERS[shell](words(), flags(parser))


def generate_all(parser=None) -> dict[str, str]:
    """All three scripts, keyed by shell, in the order `SHELLS` gives."""
    return {shell: generate(shell, parser) for shell in SHELLS}


def _appears(token: str, text: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(token)}(?![\w-])", text) is not None


def check(parser=None) -> None:
    """Confirm every script names every completed flag and word, and no hidden flag.

    The live check the scripts are held against: it regenerates each one from the parser as it is
    now, and refuses with the list of what is missing or leaked. A script that drifted from the
    parser would otherwise complete a flag the tool no longer takes, or hide one it does.
    """
    _require_on()
    chosen = flags(parser)
    hidden_flags = hidden(parser)
    word_list = words()
    problems = []
    for shell, text in generate_all(parser).items():
        # Fish spells a flag as a `complete` line, not as the flag itself, so each shell is checked
        # for the spelling it writes. The names are the same; only the carrier differs.
        spell = _fish_flag if shell == "fish" else (lambda option: option)
        missing = sorted(o for o in chosen if not _appears(spell(o), text))
        missing += sorted(w for w in word_list if not _appears(w, text))
        leaked = sorted(o for o in hidden_flags if _appears(spell(o), text))
        if missing:
            problems.append(f"{shell} is missing {', '.join(missing)}")
        if leaked:
            problems.append(f"{shell} names hidden flags {', '.join(leaked)}")
    if problems:
        raise CompletionRefusedError("the completions do not match the parser: " + "; ".join(problems))
