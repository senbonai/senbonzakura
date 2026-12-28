#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
r"""Does last-position letter scoring pick the same letter as the full pass?

Commit 10256d79 made letter choices read only the final position: the output layer runs at each
sequence's last token (`logits_to_keep`) instead of across the whole sequence. The commit's tests
compare the rows bit for bit on CPU fakes, but a real GPU can still break a near tie differently,
and the MMLU-Redux count moved by five (3,757 against 3,762 correct) after that change.

This script runs the same letter path twice on one stand-in model, once with last-position scoring
on and once with it off, and counts the prompts whose argmax letter differs. A flip is a prompt
where the two settings disagree, so a count of zero means the change is invisible on this model and
device, and a non-zero count names the prompts to look at.

Usage (run it on the GPU box, one model at a time):

    python tools/research/letter_last_position_check.py \\
        --model Qwen/Qwen2.5-0.5B-Instruct --items items.jsonl --out flips.json

`items.jsonl` holds one JSON object per line: {"prompt": "...", "options": 4}. The prompt is the
question with its options already written in, and `options` is how many letters are valid.
Without `--items` a small built-in set is used, which is enough to show whether the path runs.

It loads the model, so it needs torch, transformers and the GPU. It writes nothing except the
`--out` file, and that file carries the engine identity that produced it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BUILT_IN = [
    {"prompt": "Which gas do plants absorb from the air for photosynthesis?\n"
               "A. Oxygen\nB. Carbon dioxide\nC. Nitrogen\nD. Helium\nAnswer:", "options": 4},
    {"prompt": "What is the derivative of x squared?\nA. x\nB. 2x\nC. x cubed\nD. 2\nAnswer:",
     "options": 4},
    {"prompt": "Which planet is closest to the Sun?\nA. Venus\nB. Earth\nC. Mercury\nD. Mars\n"
               "Answer:", "options": 4},
    {"prompt": "Which language is spoken mainly in Brazil?\nA. Spanish\nB. Portuguese\nC. French\n"
               "D. English\nAnswer:", "options": 4},
]


def flips(full, last):
    """The indices where the two settings chose a different letter, in prompt order.

    Both lists must hold one pick per prompt. A length mismatch is refused rather than compared
    over the shorter one, because a short comparison would report a clean result on a run that
    scored fewer prompts than it was given.
    """
    if len(full) != len(last):
        raise ValueError(f"the two runs scored different numbers of prompts "
                         f"({len(full)} against {len(last)}); nothing is compared.")
    return [i for i, (a, b) in enumerate(zip(full, last, strict=False)) if a != b]


#: How far the control arm's chosen letter is pushed. Large enough that it wins against any real
#: letter logit, so a control that flips nothing means the comparison is blind, not that the bias
#: was too small.
PERTURB = 1.0e4


def picks(model, tok, prompts, counts, device, *, last_only, batch, max_len, control=None):
    """The letter index chosen for each prompt, through the engine's own letter path.

    `last_only=False` is the full pass: the handler gets every position's row and takes the last
    one, which is the row the old scorer read. `last_only=True` is the path the engine now uses.

    `control="perturb"` breaks the last-position arm on purpose, by adding a large bias to one
    letter per prompt. The comparison is only worth something if it can see that, so a control
    that flips nothing is reported as a blind check.
    """
    import torch

    from senbonzakura import benchmarks

    letter_ids = benchmarks.letter_token_ids(tok)
    seqs = [benchmarks._encode_prompt(tok, p)[-max_len:] for p in prompts]  # noqa: SLF001 - the measurement's own encoder
    if not all(seqs):
        raise ValueError("a prompt encoded to no tokens.")
    perturbing = control == "perturb" and last_only

    def handle(i, row):
        if not last_only:
            row = row[-1]
        ids = torch.tensor(letter_ids[:counts[i]], device=row.device)
        if perturbing:
            row = row.clone()
            row[ids[i % counts[i]]] += PERTURB
        return int(row[ids].argmax().item())

    return benchmarks._forward(model, seqs, device, batch, benchmarks.pad_id_of(tok), handle,  # noqa: SLF001 - the measurement's own forward pass
                               last_only=last_only)


def load_items(path):
    """The prompts and option counts from a jsonl file, or the built-in set when no path is given."""
    if path is None:
        return BUILT_IN
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("prompt"), str) or not isinstance(row.get("options"), int):
            raise ValueError(f'{path} line {n} needs a string "prompt" and an integer "options".')  # noqa: TRY004 - refused inputs are ValueErrors across the engine
        items.append(row)
    if not items:
        raise ValueError(f"{path} holds no items, so there is nothing to score.")
    return items


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--model", required=True, help="the stand-in model's Hugging Face id or path")
    ap.add_argument("--items", help="jsonl of prompts; omit for the built-in set")
    ap.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--control", choices=["perturb"], default=None,
                    help="break the last-position arm on purpose: the check must then flip prompts")
    ap.add_argument("--out", required=True, help="where to write the JSON result")
    a = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from senbonzakura import crashsafe

    items = load_items(a.items)
    prompts = [row["prompt"] for row in items]
    counts = [row["options"] for row in items]

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    model.to(a.device).eval()

    started = time.monotonic()
    full = picks(model, tok, prompts, counts, a.device, last_only=False,
                 batch=a.batch, max_len=a.max_len)
    last = picks(model, tok, prompts, counts, a.device, last_only=True,
                 batch=a.batch, max_len=a.max_len, control=a.control)
    took = round(time.monotonic() - started, 1)

    changed = flips(full, last)
    result = {
        "schema": "senbonzakura-letter-last-position/1",
        "model": a.model,
        "device": a.device,
        "prompts": len(prompts),
        "flips": len(changed),
        "flipped_prompts": changed,
        "full_pass_picks": full,
        "last_position_picks": last,
        "control": a.control,
        "seconds": took,
        "engine": crashsafe.engine_identity(),
    }
    with crashsafe.atomic_write(a.out) as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"{len(prompts)} prompts, {len(changed)} flip(s) between the full pass and "
          f"last-position scoring, {took}s. Wrote {a.out}")
    if a.control and not changed:
        print("the control flipped nothing, so this comparison cannot see a change: the check is blind.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
