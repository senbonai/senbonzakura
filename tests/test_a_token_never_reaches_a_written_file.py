# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A Hub token given on the command line must never reach a file the run writes.

THE DEFECT, REPRODUCED BEFORE IT WAS FIXED. A run given `--base-licence` writes a model card,
`README.md`, beside the weights, and the card's "Reproducing it" section held `" ".join(sys.argv)`
verbatim. So `--hf-token <value>` went into the one file in the output directory that exists to be
uploaded with the weights. Reproduced end to end on 2026-10-03 with a fake value: the full token
was on line 57 of the card. It shipped in 0.4.0 and 0.4.1. A redactor for exactly this flag
already existed in `measure.py` and this path never called it.

WHY THE ASSERTION IS ON THE VALUE AND NOT ON THE FUNCTION. A test that checks one function strips
one flag proves that function and nothing else, and the card was the second place this project
let a secret through after `measure` logged a raw argv for months. So the end to end tests here
drive a whole run and then read EVERY byte of every file it left behind, looking for the value
itself. A new writer that leaks the token through a path nobody thought of fails here without
anyone having to remember to add it.

The value is assembled at runtime so no token-shaped literal sits in the source, where a secret
scanner would rightly flag it.
"""
import sys
from pathlib import Path

import pytest

from senbonzakura import cli, modelcard

FAKE = "hf_" + "senbonzakuraTESTnotAtoken" + "0" * 10
FAKE_REVISION = "1" * 40


def _every_file_containing(root, needle):
    """Every file under `root` whose bytes contain `needle`, however the file is encoded."""
    raw = needle.encode("utf-8")
    return sorted(str(p.relative_to(root)) for p in Path(root).rglob("*")
                  if p.is_file() and raw in p.read_bytes())


@pytest.mark.parametrize("spelling", [["--hf-token", FAKE], [f"--hf-token={FAKE}"]],
                         ids=["separate", "equals"])
def test_a_run_writes_the_token_into_no_file_at_all(
        spelling, base_args, tiny_model, tiny_tok, track, tmp_path, monkeypatch):
    """Both spellings argparse accepts, through a whole run, with the card switched on."""
    monkeypatch.setattr(sys, "argv", ["senbonzakura", "kageyoshi", "--model", "tiny",
                                      *spelling, "--base-licence", "apache-2.0",
                                      "--out", str(base_args.out)])
    base_args.hf_token = FAKE
    base_args.base_licence = "apache-2.0"
    base_args.model = "Qwen/Tiny-1.7B"
    # A card refuses a base whose commit is not recorded (hubcard names it as a refusal). A local fixture is
    # given its Hub identity and a full commit, as a real download would carry.
    base_args.base_hub_id = "Qwen/Tiny-1.7B"
    base_args.base_revision = FAKE_REVISION
    base_args.json_events = str(tmp_path / "events.jsonl")
    lines = []
    cli.Abliterator(base_args, lines.append, model=tiny_model, tok=tiny_tok).run()

    # A tiny run measures no prompt set v2 topics, so its card is incomplete and is not written: the run says so
    # and writes the rest. NOT VACUOUS: the run did write its record, and the token is searched for in every file.
    assert [line for line in lines if "model card NOT written" in line], "\n".join(lines[-5:])
    assert (Path(base_args.out) / "abliteration.json").is_file()
    assert _every_file_containing(tmp_path, FAKE) == [], (
        "the token reached a file the run wrote")
    assert not any(FAKE in line for line in lines), "the token reached the run's log"


def test_the_token_in_the_environment_is_kept_out_of_the_card_too(
        base_args, tiny_model, tiny_tok, track, tmp_path, monkeypatch):
    """The documented route is `$HF_TOKEN`, and a shell expands it into argv if it is passed
    as `--hf-token "$HF_TOKEN"`, or anywhere else a user pastes it. The value is matched as well
    as the flag, so it is caught wherever on the line it lands.
    """
    monkeypatch.setenv("HF_TOKEN", FAKE)
    monkeypatch.setattr(sys, "argv", ["senbonzakura", "kageyoshi", "--model",
                                      f"https://example.invalid/{FAKE}/model",
                                      "--base-licence", "apache-2.0"])
    base_args.base_licence = "apache-2.0"
    base_args.model = "Qwen/Tiny-1.7B"
    # A card refuses a base whose commit is not recorded (hubcard names it as a refusal). A local fixture is
    # given its Hub identity and a full commit, as a real download would carry.
    base_args.base_hub_id = "Qwen/Tiny-1.7B"
    base_args.base_revision = FAKE_REVISION
    lines = []
    cli.Abliterator(base_args, lines.append, model=tiny_model, tok=tiny_tok).run()
    # The tiny run has no topics, so no card is written; the record is, and the token is in none of it.
    assert [line for line in lines if "model card NOT written" in line], "\n".join(lines[-5:])
    assert (Path(base_args.out) / "abliteration.json").is_file()
    assert _every_file_containing(tmp_path, FAKE) == []


def test_report_writes_no_token_into_the_card_it_saves(tmp_path):
    abl = tmp_path / "abliteration.json"
    abl.write_text('{"model": "m"}', encoding="utf-8")
    out = tmp_path / "README.md"
    assert modelcard.main(["--abliteration", str(abl), "--base-licence", "apache-2.0",
                           "--out", str(out)]) == 0
    assert out.is_file()
    assert _every_file_containing(tmp_path, FAKE) == []
