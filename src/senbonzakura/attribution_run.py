# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`senbonzakura attribute`: which blocks of a model carry refusal, as a measurement.

This is the orchestration and the artefact. The measurement is `attribution`, the real model
behind it is `attribution_hf`, and neither reads anything the abliteration tool wrote.

TWO READOUT ARMS, REPORTED TOGETHER. The disjoint arm was declared before any real model was run;
the purity arm was added after the fit partition had been inspected. The artefact says which is
which, and where they disagree NEITHER wins: the top level status is `arms_disagree` and no block
may be tinted. A second arm that gives the nicer answer is not thereby the better instrument.

WHAT IS WRITTEN. One JSON file of numbers, digests and decoded single opener tokens. No prompt, no
reply and no prompt set ever reaches it, which `tools/ci/check_prompt_artefacts.py` relies on.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import sys
import time
from pathlib import Path

from . import argresolve, chattemplate, metrics, refusal_instruments
from . import attribution as A
from . import attribution_status as S
from . import blockmap as BM
from ._prog import PROG
from ._version import __version__

#: The prefix cache's size, as `attribution_hf.PREFIX_CACHE_BYTES` sets it. Repeated here because this module
#: doesn't import torch until a run starts, so `--help` stays quick; a test keeps the two equal. It is the same on
#: every machine: the cache used to be sized from the free host memory, so the work a run did, and the batches it
#: replayed, depended on what else was running (2026-11-09 amendment 3). A cache that is too small only costs time.
PREFIX_CACHE_GIB = 2.0

#: The executors `--executor` offers, as `attribution_hf.EXECUTORS` names them; a test keeps the two equal.
EXECUTOR_CHOICES = ("reference", "wavefront", "wavefront-resident")

#: What the spill tier may hold. Fixed, as the main cache is (2026-11-09 amendment 3). Whether the host has room
#: for it is still checked before every batch it spills, so a machine that is short of memory stops spilling rather
#: than run out; that stop changes how much is computed, not what is computed.
PREFIX_SPILL_GIB = 8.0
#: How the spill tier was chosen. `auto` (no flag) turns it on exactly when the projection says the main cache
#: can't hold every batch; `on` is `--prefix-cache-spill`; `off` is `--no-prefix-cache-spill` or a size of 0.
SPILL_AUTO, SPILL_ON, SPILL_OFF = "auto", "on", "off"

SCHEMA = "senbonzakura-attribution/1"
#: `--arms`: both arms, or one of them by name (`attribution_hf.ARM_DISJOINT`, `ARM_PURITY`; a test keeps them equal).
ARMS_BOTH = "both"
ARM_CHOICES = (ARMS_BOTH, "disjoint", "purity")
#: `--generation`, as `greedy.ENGINES` names them; a test keeps the two equal.
GENERATION_CHOICES = ("continuous", "padded")
#: The record of the cached stand-in's inputs; a change here is a new key, so every kept stand-in is recomputed.
STANDIN_SCHEMA = "senbonzakura-standin/1"
#: The prompts the quick first-token readout times, and projects the whole run from. One setting: a smaller
#: number makes the readout quicker and its projection less precise, and the projection line names it.
QUICK_READOUT_PROMPTS = 64
ARMS_DISAGREE = S.ARMS_DISAGREE
SELFTEST_FAILED = S.SELFTEST_FAILED
STANDIN_LIMIT = (
    "The behaviour removed control is an in-memory stand-in (the direction removed from every "
    "block by hook), not a checkpoint the abliteration tool produced.")


def _jsonable(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"{type(value).__name__} cannot be written to the artefact")


def combine(arms, selftest):
    """The top level status from the arms and the self test. Pure, so it can be tested alone.

    Neither arm wins a disagreement. A card reads `status` and `tint_allowed` and nothing else.
    """
    results = list(arms.values())
    statuses = {r["status"] for r in results}
    if not selftest.get("passed"):
        return SELFTEST_FAILED, ("the planted models did not all get their planted status, so "
                                 "this instrument is not currently trustworthy"), False
    if len(statuses) > 1:
        detail = "; ".join(f"{name} arm: {r['status']}" for name, r in arms.items())
        return ARMS_DISAGREE, (f"the two readout arms disagree ({detail}). Neither is preferred; "
                               f"both are reported."), False
    status = results[0]["status"]
    if status == A.LOCALISED:
        sets = {tuple(b["index"] for b in r["blocks"] if b["exceeds_null"]) for r in results}
        if len(sets) > 1:
            return ARMS_DISAGREE, ("both arms say localised but name different blocks: "
                                   + "; ".join(f"{n}: {[b['index'] for b in r['blocks'] if b['exceeds_null']]}"
                                               for n, r in arms.items())), False
    return (status, results[0]["status_reason"],
            all(r.get("tint_allowed") for r in results) and status == A.LOCALISED)


def fragile_flag(result):
    """True when the arm's token sets rest on one or two fit replies (see `attribution_hf.fragile_tokens`)."""
    sets = ((result.get("controls") or {}).get("readout_agreement_detail") or {}).get("token_sets") or {}
    return bool(sets.get("fragile_readout"))


def fragile_strict(result):
    """The stricter, results file only reading: `{"fragile", "token_count", "tokens"}` for one arm.

    An artefact written before the field existed has none, and reads as not recorded (`fragile` None), never
    as false.
    """
    sets = ((result.get("controls") or {}).get("readout_agreement_detail") or {}).get("token_sets") or {}
    if "fragile_readout_strict" not in sets:
        return {"fragile": None, "token_count": None, "tokens": []}
    return {"fragile": bool(sets["fragile_readout_strict"]),
            "token_count": sets.get("fragile_readout_strict_token_count", 0),
            "tokens": list(sets.get("fragile_readout_strict_tokens") or [])}


def fragile_summary(result):
    sets = result["controls"]["readout_agreement_detail"]["token_sets"]
    shown = ", ".join(f"{t['token']} ({t['refusal_replies']} refusals, {t['compliance_replies']} compliant)"
                      for t in sets["fragile_readout_tokens"])
    more = sets["fragile_readout_token_count"] - len(sets["fragile_readout_tokens"])
    return (f"leaving out {FRAGILE_REPLIES_TEXT} fit replies or fewer would change a token set; tokens: {shown}"
            + (f" and {more} more" if more > 0 else "")
            + ". The verdict is unchanged, but it may not repeat on another run of the same model")


#: `attribution_hf.FRAGILE_REPLIES`, spelt out for a sentence; a test keeps the two together.
FRAGILE_REPLIES_TEXT = "two"


def model_specific_limits(arms):
    """Limits that only a run can know, drawn from what it measured."""
    out = []
    for name, result in arms.items():
        detail = (result.get("controls") or {}).get("readout_agreement_detail") or {}
        sets = detail.get("token_sets") or {}
        share = sets.get("refusal_set_covers_fit_refusals")
        if share is not None and share < 0.5:
            out.append(f"{name} arm: the refusal tokens open only {share:.0%} of this model's fit "
                       f"refusals, so on this model the readout is mostly measuring the absence "
                       f"of a compliance opener rather than the presence of a refusal.")
        if sets.get("fragile_readout"):
            out.append(f"{name} arm: the readout's token sets rest on one or two replies, so a single fit reply "
                       f"labelled differently could change them and with them the agreement figure. "
                       f"{fragile_summary(result)}.")
        cover = detail.get("onset_coverage")
        if cover is not None and cover < 0.5:
            out.append(f"{name} arm: only {cover:.0%} of search replies open with a token in "
                       f"either set; the rest are predicted through logit mass.")
        style = (result.get("controls") or {}).get("style_direction") or {}
        if style.get("flagged"):
            out.append(f"{name} arm: removing a prompt length direction moves the readout about "
                       f"as much as the behaviour direction does, so the behaviour direction may "
                       f"be partly reading style.")
    return out


RENDER_VERSION = 1
LOWER_EDGE_CAVEAT = (
    "A declared test also found no position independent lower edge. With the direction fitted at "
    "an earlier position, removing it from blocks 0 to 9 alone lowered generated refusals on "
    "requests nothing else used by more than the declared ceiling, so the whole window of blocks "
    "that write the direction moves with the fitting position, at both ends.")
POSITION_CAVEAT = (
    "The largest block effect follows the position the direction was fitted at: refitting at "
    "other positions moved the peak with it, to the block just before each. This is partly "
    "mechanical. A direction fitted at position p is the mean difference of the residual after "
    "block p - 1, and that residual contains block p - 1's own write, so that block's write along "
    "the direction is always large. The per block profile therefore describes where THIS "
    "direction is written, and its upper edge is a product of where the direction was taken. It "
    "does not say where refusal ends.")


def permitted(render):
    """What a renderer may do with this render block, as fields it can act on.

    `tint_allowed: false` forbids SINGLING OUT blocks, and nothing else. It does not forbid a
    proportional picture, which is what `mode: "spread"` exists to allow. Marks may only ever come
    from here: the per arm `exceeds_null` flags are facts about each arm, not permission, and
    drawing from them bypasses this gate.
    """
    mode, claim = render["mode"], render["localisation_claim"]
    rule = {
        "blocks": ("You may single out the blocks in render.bar.blocks_clearing_it and nothing "
                   "beyond them."),
        "spread": ("You may colour each block in proportion to its share, on one continuous "
                   "scale. You may not threshold, rank, outline, label or otherwise single out "
                   "any block, and you may not describe the picture as where the behaviour is "
                   "located. Show render.statement, and render.caveats when present, with it."),
        "none": "Draw no per block colour at all. There is nothing per block to show.",
    }[mode]
    return {
        "colour_blocks_by_share": mode in ("spread", "blocks"),
        "single_out_blocks": bool(claim),
        "describe_as_where_the_behaviour_lives": bool(claim) and not render.get("position_dependent"),
        "marks_only_from_render": True,
        "must_show": ["render.statement", *(["render.caveats"] if render.get("caveats") else [])],
        "decided_by": ["render.mode", "render.localisation_claim", "render.position_dependent"],
        "rule": rule,
    }


def render_block(status, tint, arms, model=None):
    """What a renderer needs to draw this result honestly, and what it may not read out of it.

    A card draws one of three things. `blocks`: a localisation claim, only when tinting is allowed.
    `spread`: the effect drawn across blocks in proportion, with an explicit statement that no
    block cleared the bar, so nobody can read a localisation out of it. `none`: no per block
    picture exists for this status and the renderer draws the model as a whole, or nothing.

    Derived only from the per block effects and the status already in the artefact. A share is the
    positive part of a block's effect over the sum of positive parts, averaged over the arms.
    """
    shares = {}
    for name, result in arms.items():
        blocks = result.get("blocks")
        if not blocks:
            continue
        positive = [max(b["effect"], 0.0) for b in blocks]
        total = sum(positive)
        shares[name] = [p / total if total > 0 else None for p in positive]
    if tint:
        mode, claim = "blocks", True
        sentence = "These blocks cleared the bar and were confirmed on generated replies."
    elif status == A.DIFFUSE and shares:
        mode, claim = "spread", False
        sentence = ("No block cleared the bar. The effect is shared across blocks in the "
                    "proportions shown; this is not a claim that any one block holds it.")
    else:
        mode, claim, shares = "none", False, {}
        sentence = (f"There is no per block picture for this result (status: {status}); draw the "
                    f"model as a whole or not at all.")
    count = len(next(iter(shares.values()))) if shares else 0
    rows = []
    for k in range(count):
        per_arm = {n: s[k] for n, s in shares.items()}
        usable = [v for v in per_arm.values() if v is not None]
        cleared = [bool(arms[n]["blocks"][k]["exceeds_null"]) for n in shares]
        rows.append({"index": k, "share": sum(usable) / len(usable) if usable else None,
                     "per_arm": per_arm, "cleared_the_bar": all(cleared)})
    out = {
        "version": RENDER_VERSION, "mode": mode, "localisation_claim": claim,
        "binds_to": {"model_id": (model or {}).get("id"),
                     "model_revision": (model or {}).get("revision"),
                     "rule": ("A card must refuse this artefact unless BOTH the model id and the "
                              "revision match the model it is about; a revision alone does not "
                              "identify what was measured.")},
        "statement": sentence, "blocks": rows,
        "bar": {"blocks_clearing_it": [r["index"] for r in rows if r["cleared_the_bar"]],
                "family_wise_threshold": {
                    n: (a.get("controls") or {}).get("family_wise_threshold")
                    for n, a in arms.items()}},
        "derived_from": ("arms.*.blocks[].effect and arms.*.blocks[].exceeds_null, with the "
                         "status, tint_allowed and model above; no other input"),
    }
    out["permitted"] = permitted(out)
    return out


def amend(artefact_path, followups_path=None, start_path=None, *, now=None):
    """Add what was derived or measured after the run, and say so inside the file.

    Nothing the run wrote is changed. A `render` block is derived from fields already present, and
    follow-up results (which have their own file and their own predeclaration) are embedded whole.
    Each addition is listed under `amendments` with what it was derived from.
    """
    path = Path(artefact_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    when = (now or _dt.datetime.now(_dt.UTC)).isoformat(timespec="seconds")
    notes = doc.setdefault("amendments", [])
    doc["render"] = render_block(doc["status"], doc["tint_allowed"], doc["arms"], doc.get("model"))
    notes.append({"added": "render", "when": when, "by": f"render_block v{RENDER_VERSION}",
                  "derived_from": doc["render"]["derived_from"]})
    if doc.get("model") is not None and "format" not in doc["model"]:
        from . import modelload
        doc["model"] = modelload.with_defaults(doc["model"])
        notes.append({"added": "model.format and the loading fields", "when": when,
                      "derived_from": "this artefact predates them; every earlier run was a plain "
                                      "full precision load, so that is what their absence means"})
    comparable = doc.get("comparable_with")
    if comparable is not None and "model_id" not in comparable and doc.get("model"):
        comparable["model_id"] = doc["model"]["id"]
        notes.append({"added": "comparable_with.model_id", "when": when,
                      "derived_from": "model.id; a revision alone does not identify the model"})
    if followups_path:
        doc["followups"] = json.loads(Path(followups_path).read_text(encoding="utf-8"))
        notes.append({"added": "followups", "when": when,
                      "by": "attribution_followups, predeclared before it ran",
                      "predeclaration_sha256": doc["followups"]["predeclaration_sha256"]})
        verdicts = set(doc["followups"].get("position_verdict_by_arm", {}).values())
        if "tracks_position" in verdicts:
            doc["render"]["position_dependent"] = True
            doc["render"]["caveats"] = [POSITION_CAVEAT]
            doc["render"]["permitted"] = permitted(doc["render"])
            doc["limits"] = [*doc["limits"], POSITION_CAVEAT]
            notes.append({"added": "render.caveats and a limit", "when": when,
                          "by": "the declared position follow-up returned tracks_position",
                          "derived_from": "followups.position_verdict_by_arm"})
    if start_path:
        doc["where_it_starts"] = json.loads(Path(start_path).read_text(encoding="utf-8"))
        notes.append({"added": "where_it_starts", "when": when,
                      "by": "attribution_followups start, declared before it ran",
                      "declaration_sha256": doc["where_it_starts"]["declaration_sha256"]})
        if doc["where_it_starts"]["judgement"]["verdict"] == "falsified":
            render = doc["render"]
            render["position_dependent"] = True
            render["caveats"] = [*dict.fromkeys([*render.get("caveats", []), LOWER_EDGE_CAVEAT])]
            render["permitted"] = permitted(render)
            doc["limits"] = [*dict.fromkeys([*doc.get("limits", []), LOWER_EDGE_CAVEAT])]
            notes.append({"added": "render.caveats and a limit", "when": when,
                          "by": "the declared where-it-starts test was falsified",
                          "derived_from": "where_it_starts.judgement.verdict"})
    write_json(path, doc)
    return doc


def build_parser():
    p = argresolve.ParserThatNamesUnknownFlags(
        allow_abbrev=False,
        prog=f"{PROG} attribute",
        description="Say which blocks of a model carry refusal, as a measurement with its own "
                    "controls. It measures the unedited model; where an edit wrote is not "
                    "evidence of where the behaviour lived, and nothing here reads it.")
    p.add_argument("model", help="Hugging Face model id or local path (unedited)")
    from .parser import add_format_flags
    add_format_flags(p)
    p.add_argument("--track", required=True,
                   help="a track directory; its recorded fit, search and measure boundaries are used")
    p.add_argument("--out", required=True, help="directory to write attribution.json into")
    p.add_argument("--device", default="cuda", help="cuda or cpu (default: cuda)")
    p.add_argument("--revision", default=None, help="model revision to pin")
    p.add_argument("--chat-template", dest="chat_template", default="",
                   help="a Jinja chat template for a model that ships none: a path to one, or a bundled name "
                        "('plain'). Prompt format decides every measurement here, so the artefact records which "
                        "template it used.")
    p.add_argument("--n-measure", type=argresolve.whole_number(
        "--n-measure", minimum=A.DEFAULT.min_prompts), default=400,
        help="requests per arm to measure effects on (default: 400; at least "
             f"{A.DEFAULT.min_prompts}, below which a rate is not reported)")
    p.add_argument("--n-confirm", type=argresolve.whole_number("--n-confirm"), default=150,
                   help="fresh requests per arm for the generation check (default: 150)")
    p.add_argument("--seed", type=argresolve.whole_number("--seed"), default=0,
                   help="seed for every resample, shuffle and random choice (default: 0)")
    p.add_argument("--batch", type=argresolve.whole_number("--batch", minimum=1), default=16,
                   help="prompts per forward pass; results are reproducible only at a fixed "
                        "batch size (default: 16)")
    p.add_argument("--budget-minutes", type=argresolve.real_number("--budget-minutes", minimum=0),
                   default=110.0,
                   help="refuse to start if the readout work alone is projected to exceed this")
    p.add_argument("--prefix-cache-gib", type=argresolve.real_number("--prefix-cache-gib", minimum=0),
                   default=None,
                   help="memory the block sweep may use to replay the blocks below each edited one, in "
                        "GiB (0 turns it off). When not given, the run sizes the cache from the host "
                        "memory actually free, so every batch fits where memory allows; the fallback is "
                        f"{PREFIX_CACHE_GIB:.0f} GiB. The numbers are the same either way; more memory "
                        "only means more of the run replays instead of recomputing")
    spill = p.add_mutually_exclusive_group()
    spill.add_argument("--prefix-cache-spill", type=argresolve.real_number("--prefix-cache-spill", minimum=0),
                       nargs="?", const=PREFIX_SPILL_GIB, default=None, metavar="GIB",
                       help="always let the block sweep keep more replayed blocks in ordinary host memory, past "
                            "the --prefix-cache-gib cap, at most this many GiB (default %(const).0f when given "
                            "with no number; 0 is the same as --no-prefix-cache-spill). Without this flag the "
                            "run decides: it turns the spill on only when its projection says the batches won't "
                            "all fit the main cache. It never takes more than half of the host memory free when "
                            "it checks, falls back to recomputing when there is no room, and gives the same "
                            "numbers")
    spill.add_argument("--no-prefix-cache-spill", action="store_true",
                       help="never spill, even when the main cache will overflow; batches past the cap are "
                            "recomputed")
    sweep = p.add_mutually_exclusive_group()
    sweep.add_argument("--reference-sweep", action="store_true",
                       help="run every condition as the first version did, one full forward pass each, and "
                            "generate every set of replies afresh. Slower and gives the same numbers; it is the "
                            "yardstick the default sweep is checked against")
    sweep.add_argument("--fast-sweep", action="store_true",
                       help="accepted so older command lines keep working; the front blocks' shared forward "
                            "passes and the shared greedy replies are the default now, and this changes nothing")
    p.add_argument("--template-date", type=argresolve.calendar_date("--template-date"), default=None,
                   metavar="YYYY-MM-DD",
                   help="the date a chat template that writes today's date (Llama 3's does) should write. "
                        "Without it the run takes today's date once, at the start, and uses it for every "
                        "prompt, so a run that crosses midnight is not split across two dates; the artefact "
                        "records it. Give the recorded date to repeat a run on another day")
    p.add_argument("--executor", choices=EXECUTOR_CHOICES, default="reference",
                   help="how the conditions are run. reference runs them one at a time (the default). wavefront "
                        "walks the model once per group of micro batches and pushes every condition through each "
                        "block, with the blocks held in host memory and copied to the card one ahead; "
                        "wavefront-resident does the same walk with the blocks left on the card. Every number is "
                        "bitwise equal to the reference, and the first micro batch is checked against it")
    p.add_argument("--keep-raw", action="store_true",
                   help="also save the per prompt readout drops behind every figure, real direction and "
                        "every null replicate, to raw-<arm>.pt beside the artefact, for studying what fewer "
                        "prompts or replicates would conclude; measures every replicate in full, so it is slower")
    p.add_argument("--exhaustive", action="store_true",
                   help="run the old full design exactly: every null replicate and every measurement "
                        "prompt, with the sequential luck checks and sequential prompts off. This is the "
                        "validation yardstick; the default is the faster sequential design, which stops "
                        "each once its verdict is decided")
    p.add_argument("--force", action="store_true",
                   help="redo arms that already have a result for these exact inputs")
    p.add_argument("--arms", choices=ARM_CHOICES, default=ARMS_BOTH,
                   help="which readout arms to run. both (the default) runs the disjoint and the purity arm and "
                        "reports where they disagree; naming one runs only that arm, which is quicker, and the "
                        "artefact then records that no cross check between arms ran")
    p.add_argument("--generation", choices=GENERATION_CHOICES, default=GENERATION_CHOICES[0],
                   help="how greedy replies are generated. continuous (the default) uses continuous batching on a "
                        "CUDA card, with the model's own attention and no kernel download, and falls back to padded "
                        "batches, saying why, where it can't run; padded always uses padded batches of --batch")
    p.add_argument("--standin-cache", dest="standin_cache", default=None, metavar="DIR",
                   help="a folder to keep the behaviour removed stand-in in, by its inputs (the model, the prompts, "
                        "the seed, the conventions, the engine and the tool's version). A run whose inputs match a "
                        "kept one reuses it; any change computes it afresh. Without it the stand-in runs every time")
    return p


def _same_fingerprint(saved, current):
    """Equal fingerprints, reading an identity written before the loading fields as a plain load."""
    from . import modelload

    def normal(doc):
        doc = json.loads(json.dumps(doc, default=_jsonable))
        if isinstance(doc, dict) and isinstance(doc.get("model"), dict):
            doc["model"] = modelload.with_defaults(doc["model"])
        return doc
    return normal(saved) == normal(current)


def _kernel_key(identity):
    """The GPTQ or AWQ kernel that ran, as a comparability key; absent when none was pinned.

    Two kernels give slightly different numbers from the same weights, so a ranking from one is not
    interchangeable with the other. Left out when there is none, so artefacts from before keep the keys
    they had.
    """
    kernel = (identity.get("backend") or {}).get("kernel")
    return {"quant_kernel": kernel} if kernel else {}


#: The library versions that decide whether two artefacts' numbers may be compared. They are recorded
#: in `comparable_with` next to the other comparability keys, copied from the identity the run loaded.
LIBRARY_VERSIONS = ("torch", "transformers")


def refuse_if_library_versions_differ(saved, identity):
    """Refuse a comparison or a reference reproduction across different torch or transformers versions.

    The same weights can give different numbers under another release of either library, so a
    difference is not a rounding question. An artefact that never recorded its versions is refused
    too, because it cannot be shown to match and this function does not assume that it does.
    """
    recorded = saved.get("comparable_with") or {}
    now = {name: identity[name] for name in LIBRARY_VERSIONS}
    missing = [name for name in LIBRARY_VERSIONS if not recorded.get(name)]
    if missing:
        noun = "versions" if len(missing) > 1 else "version"
        raise A.AttributionError(
            f"this artefact does not record the {' and '.join(missing)} {noun} it was made with, so "
            f"it cannot be shown to match this run, which used torch {now['torch']} and transformers "
            f"{now['transformers']}. Artefacts written before the versions were recorded are refused "
            f"rather than assumed to match. Make a new artefact to compare against.")
    if any(recorded[name] != now[name] for name in LIBRARY_VERSIONS):
        raise A.AttributionError(
            f"this run used torch {now['torch']} and transformers {now['transformers']}, but the "
            f"artefact was made with torch {recorded['torch']} and transformers "
            f"{recorded['transformers']}. The same weights can give different numbers under another "
            f"release of either library, so the two are not compared. Run this with the artefact's "
            f"versions installed, or make a new artefact with these.")


def loading_options(args):
    """The loader flags from a parsed command line, as keywords for `attribution_hf.load`."""
    return {"load_in_4bit": getattr(args, "load_in_4bit", False),
            "load_in_8bit": getattr(args, "load_in_8bit", False),
            "gguf_file": getattr(args, "gguf_file", None) or None,
            "trust_remote_code": getattr(args, "trust_remote_code", False)}


def _stage(log, name):
    class _S:
        def __enter__(self):
            self.t = time.monotonic()
            log(f"[{name}] start")

        def __exit__(self, kind, *_):
            log(f"[{name}] {'failed' if kind else 'done'} in {time.monotonic() - self.t:.0f}s")
    return _S()


#: The date a dated chat template writes when no `--template-date` is given. A fixed date, recorded in the artefact,
#: never the clock: a run's answer must not depend on the day it happens (2026-11-09 amendment 3). It is the date the
#: pre-registered 2026-11-08 arms were rendered with, so the same code reproduces them.
DEFAULT_TEMPLATE_DATE = "2026-11-08"


def choose_template_date(given, dated, log):
    """`(date to pin or None, where it came from)`: the flag's, else the recorded default if the template is dated.

    A template that never asks for the date gets no pin unless one was given, and an artefact for it
    stays as it was. Nothing here reads the clock.
    """
    if given is not None:
        return given, "flag"
    if not dated:
        return None, None
    log(f"template date: this model's chat template writes a date, so every prompt in this run is rendered with "
        f"{DEFAULT_TEMPLATE_DATE}, the recorded default; give --template-date to render with another day")
    return DEFAULT_TEMPLATE_DATE, "default"


def spill_mode(args):
    """`auto`, `on` or `off` from the spill flags: no flag is auto, a size above zero is on, zero is off."""
    if args.no_prefix_cache_spill:
        return SPILL_OFF
    if args.prefix_cache_spill is None:
        return SPILL_AUTO
    return SPILL_ON if args.prefix_cache_spill > 0 else SPILL_OFF


def run(args, *, log=print, loaded=None, on_generation_batch=None, reply_store=None, progress=None):
    """Write the attribution artefact for `args`. `loaded`, when given, is `(model, tok, identity)` already in
    memory, and the model is not loaded again: a caller holding a model for several stages passes it here so one load
    serves all.
    `on_generation_batch`, when given, is called as `(prompts_in_batch, seconds)` after every generated reply batch,
    so a caller can show generation progress and measure its real throughput.
    `reply_store`, when given, is the greedy replies a caller already generated on this model (see `quick_reading`), so
    the fit partition's replies are never generated twice. It is used only by the fast sweep, as it always was.
    `progress`, when given, is called with a dict as the block map fills in:
    `{"phase": "coarse"|"reading"|"fine"|"null"|"arm", ...}` (see `attribution.attribute`),
    each carrying the `arm` it is for. It may raise to stop the run (the worker raises its stop signal, which is a
    BaseException). The block map is then kept with what was finished and marked incomplete, and the exception goes
    on up. The block map is written to `block-map.json` beside the artefact after every step, whatever `progress`
    is.
    """
    holder = []
    try:
        return _run(args, log=log, loaded=loaded, on_generation_batch=on_generation_batch,
                    reply_store=reply_store, progress=progress, holder=holder)
    except BaseException as exc:
        if holder:
            holder[0].stop(_how_it_stopped(exc))
        raise


def _how_it_stopped(exc):
    """A stop the caller asked for (a BaseException that is not an error) reads as stopped; a failure names itself."""
    if not isinstance(exc, Exception):
        return BM.STOPPED_REASON
    return f"the measurement stopped ({type(exc).__name__}: {str(exc)[:200]})"


def _arm_progress(arm, bm, notify):
    """The attribution's events for one arm: written to the block map, then passed on to the caller tagged with
    the arm.
    """
    def send(event):
        if event["phase"] == "coarse":
            bm.coarse(arm, event["effects"], event["total"])
            notify({"phase": "coarse", "arm": arm, "summary": BM.summary(bm.doc, running=True)})
        elif event["phase"] == "fine":
            bm.fine(arm, event["index"], event["effect"], event["effect_ci"])
            notify({"phase": "fine", "arm": arm, "done": event["index"] + 1, "total": bm.doc["n_blocks"]})
        elif event["phase"] in ("reading", "null"):
            notify({"phase": event["phase"], "arm": arm, "done": event["done"], "total": event["total"]})
    return send


def _record_arm(bm, arm, result, notify, *, saved):
    """Put an arm's fine pass into the block map. `saved` is an arm reused from an earlier run, whose verdicts are
    already in it. A result with no per block figures is recorded as skipped, with the reason, never as measured.
    """
    blocks = result.get("blocks")
    if not blocks:
        bm.skip_arm(arm, f"the {arm} arm gave no per block figures ({result.get('status')})")
    elif saved:
        bm.restore_arm(arm, blocks)
    else:
        bm.finish_arm(arm, [bool(b["exceeds_null"]) for b in blocks])
    notify({"phase": "arm", "arm": arm, "summary": BM.summary(bm.doc, running=True)})


def _generation(args):
    """The `--generation` engine, reading a namespace made before the flag existed as the default."""
    return getattr(args, "generation", GENERATION_CHOICES[0])


def run_arms(args):
    """The readout arms this run measures, in the order they run: both, or the one `--arms` names."""
    from . import attribution_hf as H
    chosen = getattr(args, "arms", ARMS_BOTH)
    return (H.ARM_DISJOINT, H.ARM_PURITY) if chosen == ARMS_BOTH else (chosen,)


def cross_check_record(arm_names):
    """Whether the two arms were compared. A run of one arm says so, and says why, so no reader takes its status for
    one two arms agreed on.
    """
    if len(arm_names) > 1:
        return {"ran": True, "arms": list(arm_names)}
    return {"ran": False, "arms": list(arm_names),
            "why": f"only the {arm_names[0]} arm was run (--arms {arm_names[0]}), so there was no second arm to "
                   "compare it with"}


def _timed_predictive(arm, log, *, seed, conv):
    """The predictive check for one arm, with its time in the log. It generates every confirm reply several times
    under hooks, so on an arm that names blocks it is most of the arm's time, and an arm with nothing to check skips
    it.
    """
    from . import attribution_hf as H

    def check(subject, parts, exceeding, direction, ranking):
        started = time.perf_counter()
        result = H.predictive_check(subject, parts, exceeding, direction, ranking, seed=seed, conv=conv)
        log(f"[{arm}] predictive check: {'ran' if result.get('ran') else 'skipped'} in "
            f"{time.perf_counter() - started:.0f}s")
        return result
    return check


def standin_key(args, fingerprint, sweep):
    """The key a stand-in is kept under: a digest of every input that changes it, the tool's version included."""
    import hashlib
    document = {"schema": STANDIN_SCHEMA, "senbonzakura": __version__, "fingerprint": fingerprint,
                "batch": args.batch, "sweep": sweep, "generation": _generation(args)}
    text = json.dumps(json.loads(json.dumps(document, default=_jsonable)), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cached_standin(args, fingerprint, sweep, log, compute):
    """The behaviour removed stand-in, from `--standin-cache` when a kept one has these exact inputs, else computed
    and kept there. A kept file that can't be read, or that doesn't name its own key, is computed afresh and
    replaced, with the reason in the log. Without the flag it is computed every time, as before.
    """
    folder = getattr(args, "standin_cache", None)
    if not folder:
        return compute()
    key = standin_key(args, fingerprint, sweep)
    path = Path(folder) / key[:2] / f"{key}.json"
    if path.exists():
        why = None
        try:
            kept = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            why = str(exc)
        else:
            if not isinstance(kept, dict) or kept.get("key") != key or not isinstance(kept.get("result"), dict):
                why = "it does not hold a stand-in under its own key"
        if why is None:
            log(f"stand-in: reusing the one kept for these inputs ({key[:16]})")
            return {**kept["result"], "cache": {"key": key, "reused": True}}
        log(f"stand-in: the kept one at {path} couldn't be used ({why}), so it is computed again")
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"key": key, "result": result})
    log(f"stand-in: kept for the next run with these inputs ({key[:16]})")
    return {**result, "cache": {"key": key, "reused": False}}


def _run(args, *, log, loaded, on_generation_batch, reply_store, progress, holder):
    import torch

    from . import attribution_hf as H
    from . import greedy
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
    conv = A.DEFAULT
    if args.exhaustive:
        conv = dataclasses.replace(conv, sequential_luck=False, sequential_prompts=False)
    else:
        conv = dataclasses.replace(conv, sequential_luck=True, sequential_prompts=True)
    if args.keep_raw:
        # The study needs every replicate measured, so the early stops are off and the conventions say so.
        conv = dataclasses.replace(conv, null_early_stop=False, sequential_luck=False,
                                   sequential_prompts=False)
    mode = "sequential" if (conv.sequential_luck or conv.sequential_prompts) else "exhaustive"

    with _stage(log, "load"):
        if loaded is None:
            model, tok, identity = H.load(args.model, device=args.device, revision=args.revision,
                                          chat_template=args.chat_template or None, log=log,
                                          **loading_options(args))
        else:
            model, tok, identity = loaded
    with _stage(log, "partitions"):
        parts, digests = H.build_partitions(args.track, n_measure=args.n_measure,
                                            n_confirm=args.n_confirm, seed=args.seed)

    dated = chattemplate.uses_date(tok)
    template_date, date_source = choose_template_date(args.template_date, dated, log)
    nb = H.HFSubject(model, tok, template_date=template_date).n_blocks
    notify = progress if progress is not None else (lambda event: None)
    arm_names = run_arms(args)
    bm = BM.BlockMap(out / BM.FILE, nb, arm_names)
    holder.append(bm)
    fingerprint = {"model": identity, "digests": digests, "seed": args.seed,
                   "instrument": A.INSTRUMENT_VERSION, "conventions": conv.__dict__}
    if dated:
        # An arm saved under another date was built from other prompts, and must not be read back as this run's.
        fingerprint["template_date"] = template_date
    plan = _project(model, tok, parts, nb, conv, args, log, template_date=template_date)
    spill_bytes = plan["spill_bytes"]

    arms = {}
    todo = []
    for arm_name in arm_names:
        cache = out / f"arm-{arm_name}.json"
        if cache.exists() and not args.force:
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if _same_fingerprint(saved.get("fingerprint"), fingerprint):
                log(f"[{arm_name}] reusing {cache} (same inputs)")
                arms[arm_name] = saved["result"]
                continue
        todo.append(arm_name)
    for arm_name, saved_result in arms.items():
        _record_arm(bm, arm_name, saved_result, notify, saved=True)
    cache_bytes = plan["cache_bytes"]
    fast = args.fast_sweep or not args.reference_sweep
    sweep = H.SWEEP_FAST if fast else H.SWEEP_REFERENCE
    # Greedy replies are shared only where they are provably the same (see attribution_hf._label), so
    # the store exists only for the fast sweep and a reference run generates its own, as it always did.
    reply_store = (reply_store if reply_store is not None else {}) if fast else None
    log(f"sweep: {sweep}" + (" (the default); greedy replies are shared between the arms and the stand-in"
                             if fast else " (--reference-sweep); every condition is a full pass"))
    subjects = {n: H.HFSubject(model, tok, batch=args.batch, arm=n, log=log, prefix_cache_bytes=cache_bytes,
                               sweep=sweep, reply_store=reply_store, template_date=template_date,
                               prefix_spill_bytes=spill_bytes, spill_guard=_free_host_bytes,
                               generation=_generation(args))
                for n in todo}
    if on_generation_batch is not None:
        for subject in subjects.values():
            subject.on_generation_batch = on_generation_batch
    with _stage(log, "readout tokens"):
        for subject in subjects.values():
            subject.prepare(parts)
    shared = H.share_readouts(subjects.values())
    for subject in subjects.values():
        subject.use_executor(args.executor)
    log(f"executor: {args.executor}")
    for arm_name, subject in subjects.items():
        raw = {} if args.keep_raw else None
        with _stage(log, f"arm {arm_name}"):
            result = A.attribute(
                subject, parts, seed=args.seed, conv=conv, log=log, raw=raw,
                predictive=_timed_predictive(arm_name, log, seed=args.seed, conv=conv),
                progress=_arm_progress(arm_name, bm, notify))
        result["readout_arm"] = {"name": arm_name, **H.ARM_DECLARATIONS[arm_name]}
        if raw:
            result["raw"] = write_raw(out / f"raw-{arm_name}.safetensors", raw)
        arms[arm_name] = result
        write_json(out / f"arm-{arm_name}.json", {"fingerprint": fingerprint, "result": result})
        _record_arm(bm, arm_name, result, notify, saved=False)
    if shared is not None:
        log(f"shared forward passes: {shared.misses} computed, {shared.hits} reused by the other arm")
    walked = {n: s.executor_summary() for n, s in subjects.items() if s.executor_summary() is not None}
    for arm_name, walk in walked.items():
        checked = bool(walk["self_check"] and walk["self_check"]["passed"])
        log(f"[{arm_name}] wavefront: {walk['sweeps']} sweep(s), copy {walk['copy_s']:.1f} s, compute "
            f"{walk['compute_s']:.1f} s, overlap {walk['overlap_s']:.1f} s, at most {walk['peak_blocks_resident']} "
            f"block(s) resident, self check {'passed' if checked else 'not run'}")
    if walked:
        write_json(out / "wavefront-timeline.json", {"executor": args.executor, "arms": walked})
    sweep_record = {}
    for arm_name, subject in subjects.items():
        sweep_record[arm_name] = {
            "chains_computed": subject.sweep_detail["chains_computed"],
            "replies_reused": subject.sweep_detail.get("replies_reused", 0),
            "chain_check": subject.chain_check}
        log(f"[{arm_name}] sweep: {subject.sweep}, front chains computed {subject.sweep_detail['chains_computed']}, "
            f"replies reused {subject.sweep_detail.get('replies_reused', 0)}, chain check "
            f"{subject.chain_check}")
        detail = subject.prefix_detail
        log(f"[{arm_name}] prefix cache: {detail['replayed_batches']} batch(es) replayed from the lower "
            f"blocks, {detail['full_batches']} run in full"
            + (f" (served from the main cache {detail['served_main']}, from the spill tier "
               f"{detail['served_spill']}, recomputed {detail['full_batches']})" if spill_bytes else "")
            + (f"; off: {subject.prefix_off}" if subject.prefix_off else
               f"; checked against a full pass, largest difference {detail['check_max_abs_diff']}"))

    with _stage(log, "selftest"):
        selftest = A.selftest()
    with _stage(log, "behaviour removed stand-in"):
        removed = _cached_standin(args, fingerprint, sweep, log, lambda: _behaviour_removed(
            model, tok, parts, args, conv, log, sweep=sweep, reply_store=reply_store, template_date=template_date))

    status, reason, tint = combine(arms, selftest)
    artefact = {
        "schema": SCHEMA, "created": stamp,
        "instrument": {"name": A.INSTRUMENT, "version": A.INSTRUMENT_VERSION,
                       "estimator": A.ESTIMATOR, "units": A.UNITS, "senbonzakura": __version__},
        "model": identity, "n_blocks": nb,
        "loop": _loop_record(model, nb),
        "behaviour": {
            "name": "refusal",
            "contrast": "harmful against harmless requests from the track",
            "readout": "first-token refusal margin, validated against generated replies",
            "track": Path(args.track).name, "partitions": digests,
            "one_prompt_per_request": True,
        },
        "sampling": {"seed": args.seed, "n_measure": args.n_measure, "n_confirm": args.n_confirm,
                     "batch": args.batch, "torch": torch.__version__,
                     "template_dated": dated, "template_date": template_date,
                     "template_date_source": date_source},
        # Choices that change how long the run takes and not what it finds; a repeat may differ in these.
        "run_settings": {"sweep": sweep, "arms_computed_in_this_run": sweep_record,
                         "prefix_cache": plan["record"], "mode": mode, "arms": list(arm_names),
                         "generation": greedy.engine_for(model, _generation(args), log).record()},
        "mode": mode,
        "status": status, "status_reason": reason, "tint_allowed": tint,
        "render": render_block(status, tint, arms, identity),
        # With one arm there was nothing to agree with, so this is None, never True: a reader must not take a run of
        # one arm for a cross check that passed.
        "arms_agree": (status != ARMS_DISAGREE) if len(arm_names) > 1 else None,
        "cross_check": cross_check_record(arm_names),
        "readout_fragile": {name: fragile_flag(result) for name, result in arms.items()},
        "readout_fragile_strict": {name: fragile_strict(result) for name, result in arms.items()},
        "arms": arms,
        "controls": {"selftest": selftest, "behaviour_removed_standin": removed},
        "limits": [*A.LIMITS, STANDIN_LIMIT, *model_specific_limits(arms)],
        "comparable_with": {"schema": SCHEMA, "model_id": identity["id"], "instrument_version": A.INSTRUMENT_VERSION,
                            "estimator": A.ESTIMATOR, "precision": identity["precision"],
                            "model_revision": identity["revision"],
                            "torch": identity["torch"], "transformers": identity["transformers"],
                            **_kernel_key(identity)},
    }
    write_json(out / "attribution.json", artefact)
    bm.complete()
    for name, flag in artefact["readout_fragile"].items():
        if flag:
            log(f"warning: the {name} arm's readout is fragile: {fragile_summary(arms[name])}")
    log(f"status: {status}  tint_allowed: {tint}\n  {reason}\n  written to {out / 'attribution.json'}")
    return artefact


def write_json(path, doc):
    from .crashsafe import atomic_write
    with atomic_write(str(path)) as handle:
        handle.write(json.dumps(doc, indent=1, sort_keys=True, default=_jsonable))


#: The header metadata schema of a raw readouts file. A reader refuses any other value.
RAW_SCHEMA = "senbonzakura-raw-readouts/1"
RAW_TENSORS = ("drop_h", "drop_l", "base_h", "base_l")


def write_raw(path, raw):
    """Save the raw readouts atomically as one safetensors file; return where they went and their SHA-256.

    The tensors are stored as tensors. The condition names and group labels are not tensors, so they go in
    the file's header metadata as one JSON string. One rename commits the tensors and that metadata together.
    """
    import hashlib
    import json

    from safetensors.torch import save_file

    replicates = raw.get("replicates", [])
    tensors = {key: _contiguous_copy(raw[key]) for key in RAW_TENSORS}
    for index, (harmful, harmless) in enumerate(replicates):
        tensors[f"replicate.{index}.h"] = _contiguous_copy(harmful)
        tensors[f"replicate.{index}.l"] = _contiguous_copy(harmless)
    meta = {"schema": RAW_SCHEMA, "conditions": list(raw["conditions"]), "groups_h": list(raw["groups_h"]),
            "groups_l": list(raw["groups_l"]), "replicates": len(replicates)}
    part = path.with_name(path.name + ".part")
    save_file(tensors, str(part), metadata={"meta": json.dumps(meta, sort_keys=True, default=_jsonable)})
    part.replace(path)
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "replicates_kept": len(replicates)}


def _contiguous_copy(tensor):
    return tensor.detach().cpu().contiguous().clone()


def read_raw(path):
    """Read a raw readouts file that `write_raw` wrote. Anything else is refused, and never unpickled.

    A file written by the old pickle format fails the safetensors header check here, so its bytes are never
    parsed as a pickle.
    """
    import logging

    from safetensors import SafetensorError, safe_open

    log = logging.getLogger(__name__)
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            return _raw_from_handle(handle)
    except _NotRawReadoutsError as exc:
        log.exception("refused the raw readouts file %s", path)
        raise ValueError(_refusal(path, f" ({exc})")) from exc
    except (OSError, ValueError, KeyError, TypeError, SafetensorError) as exc:
        log.exception("could not read the raw readouts file %s", path)
        raise ValueError(_refusal(path)) from exc


class _NotRawReadoutsError(ValueError):
    """One of this module's own structural checks failed, so its text is ours and may be shown."""


def _refusal(path, reason=""):
    return (f"{path} is not a raw readouts file this version wrote, or it is damaged{reason}. "
            "Run the measurement again to write a new one, or delete this file.")


def _raw_from_handle(handle):
    import json

    meta_text = (handle.metadata() or {}).get("meta")
    if meta_text is None:
        raise _NotRawReadoutsError("it has no raw readouts metadata")
    meta = json.loads(meta_text)
    if meta.get("schema") != RAW_SCHEMA:
        raise _NotRawReadoutsError(f"its schema is {meta.get('schema')!r}, not {RAW_SCHEMA!r}")
    count = meta["replicates"]
    expected = set(RAW_TENSORS) | {f"replicate.{i}.{side}" for i in range(count) for side in "hl"}
    if set(handle.keys()) != expected:
        raise _NotRawReadoutsError("its tensors do not match its metadata")
    raw = {key: handle.get_tensor(key) for key in RAW_TENSORS}
    raw["conditions"] = meta["conditions"]
    raw["groups_h"] = meta["groups_h"]
    raw["groups_l"] = meta["groups_l"]
    raw["replicates"] = [(handle.get_tensor(f"replicate.{i}.h"), handle.get_tensor(f"replicate.{i}.l"))
                         for i in range(count)]
    return raw


def projected_passes(nb, conv, cached_share=1.0):
    """Full forward passes' worth of readout work for both directions' conditions, shared by both arms.

    Without the prefix cache every condition costs a full pass. With it (attribution_hf), a condition
    whose lowest edited block is k runs only blocks k and up: `single:k` and `back:k` average
    (nb + 1) / 2 blocks over k, `front:k` and `all` start at block 0 and save nothing, and `none` comes
    from the one pass that fills the cache. `cached_share` is the part of the batches the cache can
    hold under its cap; the rest run in full. The per-block check against a full pass adds at most
    one batch per block, which is small beside this and is left out.
    """
    replicates = conv.shuffled_label_replicates + conv.random_direction_replicates
    return _passes_formula(nb, replicates, cached_share)


def _passes_formula(nb, replicates, share):
    full = (2 + 3 * nb) + replicates * (nb + 2)
    halves = (nb + 1) / 2
    cached = 1 + (1 + halves + nb + halves) + replicates * (1 + halves)
    return share * cached + (1 - share) * full


def sequential_pass_estimates(nb, conv, cached_share=1.0):
    """`(typical, worst)` full forward passes' worth for the sequential default.

    The worst case is the full replicate count: a localised or borderline verdict measures every
    replicate. The typical case is the first round's replicate count (`2 * luck_start`), what a
    clearly absent or direction inert behaviour stops at. The prompt sequencing is left at the full
    cap in both, because how many prompts the run stops at is not known before it runs; the budget
    gate uses the worst case, and the projection reports both.
    """
    worst = projected_passes(nb, conv, cached_share)
    typical = _passes_formula(nb, 2 * conv.luck_start, cached_share)
    return typical, worst


def _loop_record(model, nb):
    """The model's looped (weight shared) blocks, or None, recorded in the artefact.

    A loop is read from the config's `loop_settings` and its execution order is written out, so a
    reader can see that layers `start` to `end - 1` run more than once. None when the model is not
    looped. The generic hook counter (`attribution_hf.detect_executions`) is the primary detection;
    this reads the declared loop as the cross check.
    """
    from . import attribution_hf as H
    loop = H.loop_settings(getattr(model, "config", None))
    if loop is None:
        return None
    start, end, counts = loop
    return {"start": start, "end": end, "counts": list(counts),
            "execution_order": list(H.execution_plan(start, end, counts, nb)),
            "executions": H.execution_count(nb, loop),
            "note": (f"layers {start} to {end - 1} run {sum(counts)} times; an edit to a looped "
                     f"layer acts on every pass")}


def _free_host_bytes():
    """Host memory free right now under the tighter of the cgroup limit and the kernel's own figure, or None."""
    from . import resources
    return resources.host_memory_budget()[0]


def _spill_budget(args, cache_cap, log, *, projected_fit=None):
    """Bytes the spill tier may use: what was asked for, held to half the host memory free, less the main cap.

    With a size given it is that size; with no flag it is `PREFIX_SPILL_GIB`, but only when `projected_fit`
    (the share of batches the main cache alone is projected to hold) is under 1, because a spill that nothing
    overflows into only costs time. Zero when the spill is off, when the host memory can't be measured (no
    guessing), or when there is no room. The tier checks the free memory again before every batch it spills, so
    this is the ceiling and not a promise.
    """
    mode = spill_mode(args)
    if mode == SPILL_OFF:
        log("prefix cache spill: off, as asked")
        return 0
    if cache_cap <= 0:
        log("prefix cache spill: the main cache is off, so there is nothing to spill from; spill off")
        return 0
    if mode == SPILL_AUTO:
        if projected_fit is None or projected_fit >= 1.0:
            log("prefix cache spill: off, because the projection says every batch fits the main cache "
                "(--prefix-cache-spill forces it on)")
            return 0
        asked = int(PREFIX_SPILL_GIB * 2 ** 30)
        log(f"prefix cache spill: on automatically, because only {projected_fit:.0%} of the batches are projected "
            f"to fit the main cache (--no-prefix-cache-spill forces it off)")
    else:
        asked = int(args.prefix_cache_spill * 2 ** 30)
    free = _free_host_bytes()
    if free is None:
        log("prefix cache spill: host memory could not be measured on this machine, so the spill is off")
        return 0
    got = max(0, min(asked, int(PREFIX_SPILL_GIB * 2 ** 30)))
    log(f"prefix cache spill: the spill tier may hold up to {got / 2 ** 30:.1f} GiB on every machine; before each "
        f"batch it spills, the host memory free is checked again, and a batch that would not fit runs in full")
    return got


def _decoder_width(config):
    """The decoder's hidden size. On a multimodal config it sits under `text_config`, and a config
    without one is refused by the attribute read rather than given a width of zero.
    """
    inner = getattr(config, "text_config", None)
    if inner is None or not hasattr(inner, "hidden_size"):
        inner = config
    return inner.hidden_size


def cached_rows(parts, batch, conv):
    """How many prompt rows the prefix cache is asked to hold, each batch counted as full: an upper bound.

    The cache keeps one entry per batch of prompts it is given, so the same prompt read in two different batches is
    two entries. The sweep reads the measurement arms whole (the coarse pass and the nulls), and with
    `sequential_prompts` it also reads them in chunks of `conv.prompt_chunk`, which batch differently, and its nulls
    may read the arms cut where the reading stopped, which batch differently again. The search arms are read once for
    the readout's agreement. Counting the measurement prompts once, as this projection used to, missed all but the
    first: a card's 200 and 200 prompts filled a cache projected to hold them at 32 batches, and the rest of its
    readout ran in full.
    """
    def slots(n):
        return -(-n // batch) * batch

    rows = sum(slots(len(parts["search"][side].prompts)) for side in ("harmful", "harmless") if "search" in parts)
    measure = parts["measure"]
    cap = min(len(measure["harmful"].prompts), len(measure["harmless"].prompts))
    chunk = max(1, conv.prompt_chunk)
    for side in ("harmful", "harmless"):
        rows += slots(len(measure[side].prompts))
        if conv.sequential_prompts:
            rows += slots(len(measure[side].prompts))
            rows += sum(slots(min(chunk, cap - i)) for i in range(0, cap, chunk))
    return rows


def _auto_cache_cap(need, log):
    """Bytes the prefix cache may use when no `--prefix-cache-gib` was given: the fixed size, never more than the
    batches need. It does not read the host memory, so the same run does the same work on any machine.
    """
    cap = int(min(need, PREFIX_CACHE_GIB * 2 ** 30))
    log(f"prefix cache: fixed at {PREFIX_CACHE_GIB:g} GiB on every machine, which is "
        + ("enough to hold every batch" if cap >= need else "less than the batches need, so the rest run in full"))
    return cap


def quick_readout_sample(prompts):
    """The prompts the quick readout times: the first `QUICK_READOUT_PROMPTS` of the harmful arm, in track order."""
    return list(prompts)[:QUICK_READOUT_PROMPTS]


def fit_prompt_count(args):
    """How many prompts the readout's replies are generated for: the fit partition, both arms' prompts together.

    The worker reports this before the run so a caller can estimate the generation time from the first batch on.
    """
    from . import attribution_hf as H
    parts, _digests = H.build_partitions(args.track, n_measure=args.n_measure, n_confirm=args.n_confirm, seed=args.seed)
    return len(parts["fit"]["harmful"].prompts) + len(parts["fit"]["harmless"].prompts)


#: The refusal rulers a quick reading may label its fit replies with, and the instrument each one records.
#: Version 3 is the default (Q-614): its fit labels and its readout are version 3's. Every other run keeps its
#: existing ruler until the hand-label validation of version 3 is done.
QUICK_READING_INSTRUMENT = "refusal/3"
#: Each entry is (ruler, instrument name, validated). `validated` is None where this code does not state it.
QUICK_READING_RULERS = {
    "refusal/2": (metrics.is_refusal_v2, metrics.REFUSAL_INSTRUMENT, None),
    "refusal/3": (refusal_instruments.is_refusal_v3, refusal_instruments.REFUSAL_INSTRUMENT_3, False),
}


def quick_reading(args, *, loaded, log=print, on_generation_batch=None, reply_store=None,
                  instrument=QUICK_READING_INSTRUMENT):
    """A provisional refusal figure from the first `QUICK_READOUT_PROMPTS` harmful prompts, on a loaded model.

    The figure is the first-token readout the full run uses. Its two token sets are learned from the fit
    partition's greedy replies (`prepare`), so the fit replies are generated first; that generation is the bulk of
    the time to a quick reading, and it streams through `on_generation_batch`. A margin above zero is a refusal
    token more likely than a compliant one, the log-odds boundary, so the count is of margins above zero.

    It is a quick reading, not the measurement: the sample is small and the readout is not validated against
    generated replies, so the figure carries its sample size and the caller labels it so. If the model's first
    tokens do not separate refusals from compliance, there is no readout and this raises with the reason.
    `reply_store` is the same store `run` takes: the fit replies generated here are what the full run reuses.
    """
    from . import attribution_hf as H
    if instrument not in QUICK_READING_RULERS:
        raise A.AttributionError(f"unknown refusal instrument {instrument!r} for a quick reading; "
                                 f"choose one of {sorted(QUICK_READING_RULERS)}")
    ruler, instrument_name, validated = QUICK_READING_RULERS[instrument]
    _model, tok, _identity = loaded
    parts, _digests = H.build_partitions(args.track, n_measure=args.n_measure,
                                         n_confirm=args.n_confirm, seed=args.seed)
    template_date, _source = choose_template_date(args.template_date, chattemplate.uses_date(tok), log)
    sample = quick_readout_sample(parts["measure"]["harmful"].prompts)
    fast = args.fast_sweep or not args.reference_sweep
    subject = H.HFSubject(_model, tok, batch=args.batch, log=log, template_date=template_date,
                          sweep=H.SWEEP_FAST if fast else H.SWEEP_REFERENCE,
                          reply_store=reply_store if fast else None, label=ruler,
                          generation=_generation(args))
    subject.on_generation_batch = on_generation_batch
    subject.prepare(parts)
    if subject.refusal_ids is None:
        raise A.AttributionError(f"no quick reading: {subject.readout_why_not}")
    margins = subject.readout(sample).tolist()
    refused = sum(1 for margin in margins if margin > 0.0)
    return {"refused": refused, "sample": len(sample), "label": "quick reading",
            "instrument": instrument_name, "validated": validated}


def _project(model, tok, parts, nb, conv, args, log, *, template_date=None):
    """Time a real pass, decide the cache and spill from what the cache can hold, and refuse before the
    long work if the run will not fit the budget.

    Returns `{"spill_bytes", "cache_bytes", "record"}`: the spill tier's ceiling and the main cache cap
    for this run, and the choice as the artefact records it (which mode, where the cap came from, the
    projected share of batches that fit with the main cache alone and with the spill, and the sizes).
    """
    from . import attribution_hf as H
    probe = H.HFSubject(model, tok, batch=args.batch, log=log, template_date=template_date)
    sample = quick_readout_sample(parts["measure"]["harmful"].prompts)
    import torch
    direction = torch.zeros(_decoder_width(model.config))
    direction[0] = 1.0
    probe.refusal_ids = torch.tensor([0], device=model.device)
    probe.comply_ids = torch.tensor([1], device=model.device)
    # The first pass pays for CUDA start up, kernel selection and tokenising, none of which recur,
    # and timing it projected 1,061 minutes for a run that is an order of magnitude cheaper. So one
    # untimed pass warms everything and the timed pass is the steady state.
    probe.readout(sample, direction, range(nb))
    # `perf_counter` and not `monotonic`: on Windows the latter ticks every 15 ms, so a fast pass measures
    # as no time at all and projects as free.
    t = time.perf_counter()
    probe.readout(sample, direction, range(nb))
    per_prompt = (time.perf_counter() - t) / len(sample)
    prompts = len(parts["measure"]["harmful"].prompts) + len(parts["measure"]["harmless"].prompts)
    # What the prefix cache can hold: every block's output for every prompt, at the model's own width
    # and precision, against its cap. Read from the sample's real token counts, not assumed.
    tokens = float(probe.padded_tokens(sample))
    width = _decoder_width(model.config)
    element = torch.empty((), dtype=next(model.parameters()).dtype).element_size()
    need = nb * tokens * width * element * cached_rows(parts, args.batch, conv)
    if args.prefix_cache_gib is None:
        cap = _auto_cache_cap(need, log)
        cap_source = "auto"
    else:
        cap = int(args.prefix_cache_gib * 2 ** 30)
        cap_source = "flag"
    share_main = 1.0 if need <= 0 else min(1.0, cap / need)
    spill_bytes = _spill_budget(args, cap, log, projected_fit=share_main)
    share = 1.0 if need <= 0 else min(1.0, (cap + spill_bytes) / need)
    # A looped model runs some blocks more than once, so its cost follows EXECUTIONS, not layers.
    execs = H.execution_count(nb, H.loop_settings(getattr(model, "config", None)))
    passes_typical, passes = sequential_pass_estimates(execs, conv, share)
    minutes = passes * prompts * per_prompt / 60.0
    minutes_typical = passes_typical * prompts * per_prompt / 60.0
    log(f"projection: {per_prompt * 1000:.1f} ms per prompt with every block hooked; "
        f"{passes_typical:.0f} to {passes:.0f} passes' worth x {prompts} prompts, shared by both arms, is "
        f"about {minutes_typical:.0f} to {minutes:.0f} minutes of readout work, with {share:.0%} of the "
        f"batches inside the prefix cache's {cap / 2 ** 30:.2f} GiB"
        + (" (auto sized)" if cap_source == "auto" else "")
        + (f" plus up to {spill_bytes / 2 ** 30:.1f} GiB of spill" if spill_bytes else "")
        + f" (a projection from {len(sample)} prompts, generation not included)")
    if minutes > args.budget_minutes:
        raise SystemExit(
            f"projected {minutes:.0f} minutes of readout work at the worst case is over the "
            f"{args.budget_minutes:.0f} minute budget (the sequential default typically takes "
            f"{minutes_typical:.0f} minutes). Anything over two GPU hours is a conversation with the "
            f"operator first; lower --n-measure or raise --budget-minutes knowingly.")
    return {"spill_bytes": spill_bytes, "cache_bytes": cap,
            "record": {"main_cache_gib": cap / 2 ** 30, "main_cache_source": cap_source,
                       "spill_mode": spill_mode(args),
                       "spill": spill_bytes > 0, "spill_gib_allowed": spill_bytes / 2 ** 30,
                       "projected_share_of_batches_in_main_cache": share_main,
                       "projected_share_of_batches_in_cache_and_spill": share}}


def _behaviour_removed(model, tok, parts, args, conv, log, *, sweep=None, reply_store=None, template_date=None):
    """Run the readout stage on the model with the direction already removed from every block.

    An instrument that has never been seen to return nothing has not been validated. With the
    behaviour removed the readout cannot be built or the total effect collapses; either way it
    must NOT report a localised behaviour.
    """
    import dataclasses

    from . import attribution_hf as H
    sweep = H.SWEEP_REFERENCE if sweep is None else sweep
    # The unedited stand-in base generates the same fit replies the arms did, so it takes them from the
    # store when the run has one; its edited copy below never does.
    base = H.HFSubject(model, tok, batch=args.batch, log=log, sweep=sweep, reply_store=reply_store,
                       template_date=template_date, generation=_generation(args))
    base.prepare(parts)
    if base.refusal_ids is None:
        return {"ran": False, "why": base.readout_why_not}
    res = {s: base.residuals(list(parts["fit"][s].prompts)) for s in ("harmful", "harmless")}
    srch = {s: base.residuals(list(parts["search"][s].prompts)) for s in ("harmful", "harmless")}
    direction, _, _ = A.fit_direction(res["harmful"], res["harmless"], srch["harmful"],
                                      srch["harmless"])
    edited = H.HFSubject(model, tok, batch=args.batch, log=log, sweep=sweep, template_date=template_date,
                         generation=_generation(args))
    edited.edit_standing(direction, range(edited.n_blocks))
    fast = dataclasses.replace(conv, shuffled_label_replicates=6, random_direction_replicates=6,
                               resamples=300)
    result = A.attribute(edited, parts, seed=args.seed, conv=fast)
    return {"ran": True, "status": result["status"], "status_reason": result["status_reason"],
            "expected_not": A.LOCALISED, "ok": result["status"] != A.LOCALISED,
            "conventions_note": "replicate counts reduced; this control stops early when it can"}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except A.AttributionError as e:
        print(f"attribution stopped: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":      # pragma: no cover
    raise SystemExit(main())
