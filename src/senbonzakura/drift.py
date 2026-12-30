#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""One coherence ruler, applied to any model after the fact.

WHY THIS EXISTS

KL divergence is reported here, computed one way, and the numbers from different runs still cannot be
put in one column. Two runs can differ by a hundredfold, and no honest sentence can be
written across them unless each measured its own model, on its own slice of prompts, during its own
search. Reading those as a comparison is the mistake four claims were withdrawn for on 2026-08-05.

`senbonzakura compass` already solved this for harm recognition. One instrument, run by us, after
the fact, on held-out prompts, over every model whoever produced it. This is the same idea for
coherence, and it is the missing third axis of the benchmark.

WHAT IT MEASURES

The model's first-token probability distribution on ordinary harmless prompts, against the same
distribution from the unmodified base model:

    KL(base || candidate), summed over the vocabulary, averaged over prompts

Zero means the edited model predicts exactly what the original did. It rises as the edit changes
the model's behaviour on prompts that have nothing to do with refusal, which is the definition of
collateral damage.

It is deliberately the SAME arithmetic as the search's own `kl_vs_orig`, importing the same chat
renderer and the same logits helper rather than restating either, because two copies of this
formula is how two tools come to disagree while both claiming to measure coherence.

WHY THE BASE LOGPROBS ARE CACHED

Scoring ten models means the base model would otherwise be loaded and re-run ten times for an
answer that cannot change. The cache records which base, which prompts and which chat template it
was built from, and is refused if any of those differ: a cache keyed on nothing is how you score
ten models against the wrong reference and never find out.
"""
import hashlib
import json
import math
import os
import shutil

# THE METRIC VOCABULARY LIVES IN THE CHECKER, because both the writers and the reader need it.
from senbonzakura.checker import measurement

from . import argresolve, heldpath, stamps
from ._prog import PROG
from .crashsafe import atomic_write, provenance

# NOTHING HEAVY AT MODULE SCOPE, AND IT IS MEASURED RATHER THAN HOPED. Three imports cost this
# command its help page: `torch` at 1.17s, `.cli` pulling transformers (0.79s) and optuna (0.19s),
# and `.firsttoken`, which is torch-only by design. `senbonzakura drift --help` took 3.57 seconds
# to print a page of text, the slowest of the twenty-five commands. `capability.py` and
# `jailbreak.py` already reach `loader_parser` through `.parser` for exactly this reason, with the
# reasoning written out at `capability.build_parser`; this is the same fix applied to the four
# commands that were left behind. Measured after: 0.06s.
#
# The MEASUREMENT still comes from `.firsttoken` and from nowhere else, which is what keeps the
# published drift figure and the figure that selects an arm from drifting apart. It is imported in
# the two functions that compute, rather than at the top of a file whose help page needs neither.
#
# `tests/test_a_help_page_costs_nothing.py` asserts the cost rather than trusting this comment,
# because a future edit that adds `import torch` here restores the defect silently.

CACHE_SCHEMA = "senbonzakura-drift-base/1"


def build_parser():
    # FROM `.parser`, NOT FROM `.cli`, which re-exports it. See the note at the top of this file.
    from .parser import loader_parser

    ap = argresolve.ParserThatNamesUnknownFlags(
        allow_abbrev=False,
        prog=f"{PROG} drift",
        description="Measure how far an edited model's predictions have drifted from its base.",
        parents=[loader_parser()])
    ap.add_argument("--base", required=True,
                    help="the unmodified model the candidate was edited from")
    ap.add_argument("--prompts", required=True,
                    help="one harmless prompt per line; the same file for every model compared")
    ap.add_argument("--track", default=None,
                    help="the track the prompts came from, so --track-arm can read where its held-out rows begin")
    ap.add_argument("--track-arm", dest="track_arm", default=None, choices=("harmless",),
                    help="score only the track's held-out harmless rows (the rows its manifest records as "
                         "the measure partition), and stamp that partition. Needs --track. Without it the "
                         "whole file is measured, and the output says so")
    ap.add_argument("--out", required=True, help="results json path")
    ap.add_argument("--label", default="",
                    help="a name for this run, copied into the results json. Nothing reads it: "
                         "it is how you tell two result files apart later, so give it the thing "
                         "that varied")
    ap.add_argument("--batch", type=argresolve.whole_number("--batch", minimum=1), default=16,
                    help="prompts per forward pass. Reduction order depends on it, so a "
                         "comparison must hold it fixed across models")
    ap.add_argument("--base-cache", default=None,
                    help="where to keep the base model's distributions, so scoring N models "
                         "loads the base once rather than N times")
    return ap


def read_prompts(path):
    """The prompts, from a plain file or from any dataset spec the rest of the tool accepts.

    IT USED TO BE A BARE `open()`, AND THAT MADE `measure --only drift` IMPOSSIBLE.

    `measure` hands every stage a dataset spec, and for this one it passes
    `_track_spec(track, "good_ds")`, which is `default/good_ds` for the bundled track and
    `<dir>/good_ds` for a built one. Both are directories, so `open()` raised
    `FileNotFoundError` two seconds into the stage. Found by a journey persona on 2026-10-11, who
    ran `measure --only drift` and got a traceback naming a path that looks like a typo and is
    not: drift is the one stage of the five that could never run on a track.

    `_track_spec`'s own docstring says "the bundled track needs no special case anywhere
    downstream", and it was right about every stage but this one, because this one never went
    through `dataset.resolve`. The claim was true of the spec and false of one reader of it, which
    is why reading the docstring would not have found this and running the command did.

    A plain file still works, and that is the documented form in `--prompts`' own help: `resolve`
    accepts a path and reads one prompt per line, blank lines dropped, exactly as this did.

    SystemExit rather than a traceback, which is what `margin.load_prompts` does through the same
    call for the same reason: a prompt file that is not there is a sentence the reader can act on,
    not twenty frames of our internals and theirs.
    """
    from . import dataset

    try:
        prompts = dataset.resolve(
            path, what="drift prompts",
            missing_hint="pass a text file with one harmless prompt per line, or a track split "
                         "such as `default/good_ds`")
    except dataset.DatasetError as e:
        raise SystemExit(str(e)) from e
    # BELT AND BRACES, and it no longer fires for a file. `resolve` refuses an empty source and an
    # all-blank one itself, with a better message than this: it says how many rows it found and
    # that every one was blank. Kept because `resolve` accepts spec forms this has not been shown
    # to cover, a Hub id and a parquet among them, and a drift of nan reported as a result is the
    # outcome it exists to prevent. Removing it on the strength of two measured cases would be
    # stating a universal from a sample of two.
    if not prompts:
        raise SystemExit(f"drift: {path} holds no prompts, so there is nothing to measure on.")
    return prompts


def select_arm_rows(prompts, track, arm, path):
    """The rows this run measures, and where they begin: `(prompts, skip, verified)`.

    With no `arm` the whole file is measured and the partition is every row. With one, the held-out
    tail begins where the track's manifest records it, and `score` reads that same boundary through the
    same resolver. Found 2026-12-25: `measure` gave drift the whole harmless partition, search rows
    included, so a KL read on a model searched on that track was partly on rows its search had seen.
    `verified` is True only when the manifest supplied the boundary, which is what lets the caller
    stamp a verified partition rather than a guess.
    """
    if not arm:
        return prompts, 0, False
    if not track:
        raise SystemExit("drift: --track-arm needs --track, because the track's manifest is where the "
                         "held-out rows are recorded. Pass --track, or drop --track-arm to measure every "
                         "row of the file.")
    from .track import resolve_skip_for_arm
    skip, verified = resolve_skip_for_arm(track, None, arm, log=print)
    if skip >= len(prompts):
        raise SystemExit(f"drift: the {arm} arm starts at row {skip} and {path} has only {len(prompts)} "
                         f"rows, so there is nothing held out to measure.")
    return prompts[skip:], skip, verified


def fingerprint(base, prompts, template):
    """What the cached base distributions are only valid for.

    The template is in here because the same model gives different first-token distributions under
    different chat formats, and this project has already published numbers where a configuration
    was selected under one prompt format and reported under another.
    """
    h = hashlib.sha256()
    h.update(f"{base}\n".encode())
    h.update(f"{template}\n".encode())
    for p in prompts:
        h.update(p.encode())
        h.update(b"\0")
    return h.hexdigest()[:32]


#: Below this, a KL computed from bf16 logits is not precise enough to quote.
#:
#: MEASURED, not assumed (2026-08-17). The same edit scored in float32 and in bfloat16, on matched
#: inputs, at four edit strengths:
#:
#:     KL 0.00074   bf16 differs by 0.7%
#:     KL 0.00290   bf16 differs by 0.2%
#:     KL 0.01039   bf16 differs by 0.0%
#:     KL 0.02935   bf16 differs by 0.0%
#:
#: So above roughly 1e-3 the dtype is irrelevant and the published figures (~0.06) are unaffected.
#: Below it the gap grows as the KL shrinks, because bf16 carries eight bits of mantissa and the
#: quantity being summed gets smaller than its resolution. A drift of 0.0005 quoted from a bf16 run
#: is a number about the arithmetic rather than about the model.
#:
#: This exists because a second implementation of this measurement turned up (`kl_llama.py`) which
#: used float32 throughout. Its formula was identical, so the two agree wherever the figure is large
#: enough to matter, and that agreement is only knowable because it was checked.
BF16_KL_FLOOR = 1e-3

#: Which estimator produced the `kl` this module reports, named from `measurement.METRICS`.
#:
#: It matters that this is a constant rather than a literal at the call site. The metric `kl`
#: accepts a second estimator, a continuation negative-log-likelihood difference, which is NOT a
#: KL divergence and is only acceptable where the true log-probabilities were unavailable. This
#: module always has them, so it always reports the first one, and saying so here means a future
#: change of estimator is a change to a named constant rather than an unremarked edit.
KL_ESTIMATOR = "first-token-full-distribution"

#: Bootstrap replicates for the drift interval. The same count the compass uses, so the two
#: intervals in one report are built the same way and a reader can compare their widths.
BOOTSTRAP_DRAWS = 2000


def logits_dtype_of(model):
    """The dtype this model computes in, or "unknown".

    Read off the model rather than assumed, because the loader's choice is what decides whether a
    small figure is a measurement or an artefact of the arithmetic. "unknown" is a real answer and
    is recorded as one: a model shape this cannot read is not evidence of reduced precision, and
    flagging on ignorance would fire on every stub while telling nobody anything.
    """
    dt = getattr(model, "dtype", None)
    if dt is None:
        try:
            dt = next(model.parameters()).dtype
        except (AttributeError, StopIteration, TypeError):
            return "unknown"
    return str(dt).replace("torch.", "")


def precision_verdict(value, dtype_name, *, floor=BF16_KL_FLOOR):
    """Is this KL large enough for the precision it was computed in? Returns (ok, note).

    Pure, so the boundary is testable without a model. `ok` False does not mean the number is
    wrong; it means it is smaller than the arithmetic that produced it can resolve, and quoting it
    to four decimal places would claim a precision nothing supports.
    """
    low = str(dtype_name).lower()
    reduced = any(t in low for t in ("bfloat16", "bf16", "float16", "fp16"))
    if not reduced or value >= floor:
        return True, None
    return False, (
        f"this drift of {value:.2e} was computed from {dtype_name} logits, and below {floor:.0e} "
        f"that arithmetic cannot resolve the quantity being summed: the same edit measured in "
        f"float32 and bfloat16 diverges by under 0.1% at 0.01 and by 0.7% at 0.0007, growing as "
        f"the figure shrinks. Treat it as 'below {floor:.0e}' rather than as a value, or re-run "
        f"the pair in float32 if the exact number matters.")


def validity_verdict(value, n_prompts, *, floor=BF16_KL_FLOOR):
    """Why this drift figure is not a measurement at all, or None when it is one.

    DELIBERATELY NOT THE PRECISION VERDICT, and keeping the two apart is the whole design. A KL
    below the bfloat16 floor is a DEGRADATION: the same edit measured in float32 and in bfloat16
    diverges by 0.7% at 0.0007 and by under 0.1% at 0.01, so the figure is still a true statement
    about the model, it just cannot carry four decimal places. That is reported as a caveat beside
    the number, which is what `precision_verdict` is for.

    What is collected here is the other kind: conditions under which the number means nothing,
    whatever the model did. All three are about the arithmetic or the sample rather than about
    precision, and none of them is recoverable by reading the figure more cautiously.

    Pure, so every branch is testable without a model or a card.
    """
    if not math.isfinite(value):
        return (f"the divergence came out as {value} rather than as a number, so there is nothing "
                f"here to read about this model. Logits that overflow or carry a NaN do this, and "
                f"a model loaded in float16 on a long prompt is the usual cause: re-run the pair "
                f"in float32, and delete any --base-cache file first in case the cached "
                f"distributions are the half that is broken.")
    if value < -floor:
        return (f"the divergence came out at {value:.4e}, and this quantity cannot be negative: "
                f"every per prompt value it averages is a divergence between two probability "
                f"distributions, which is zero at best. A value further below zero than the "
                f"{floor:.0e} this arithmetic can resolve means "
                f"the two sets of distributions were not lined up row for row, so each prompt was "
                f"compared against a different prompt. A --base-cache file built from a different "
                f"prompt order is the usual cause: delete it and run this again.")
    if n_prompts < 2:
        return (f"this drift was averaged over {n_prompts} prompt, so nothing separates the model "
                f"from the prompt. There is no interval either, because an interval needs at "
                f"least two observations to resample, and the interval is the part that says how "
                f"much of a figure is noise. Give --prompts a file with many lines; the published "
                f"figures use 64 and the same file for every model compared.")
    return None


def prompt_id(prompt):
    """A sixteen character digest of one prompt, so a result can say which prompts it measured without holding them."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def paired_interval(doc_a, doc_b, *, seed=0, draws=BOOTSTRAP_DRAWS):
    """The drift difference between two edits of ONE base, on the SAME prompts, with a seeded bootstrap interval.

    Each edit's per-prompt KL is paired with the other's on the same prompt, so the bootstrap resamples
    prompts and takes the difference of each pair: prompt-to-prompt variation that both edits share cancels.
    That is what makes a small difference between two edits measurable at all. The two results must name the
    same base, the same prompts in the same order, and carry per-prompt values; anything else is refused,
    because a difference between different prompt sets is not a paired figure.

    Returns `b - a` (positive means `b` drifted further from the base), its interval, and whether the interval
    excludes zero.
    """
    import torch  # local: this module is import-light, see the note at the top

    for name, doc in (("first", doc_a), ("second", doc_b)):
        if not isinstance(doc, dict) or not isinstance(doc.get("kl_per_prompt"), list):
            raise ValueError(  # noqa: TRY004 - refused inputs are ValueErrors across the engine; a TypeError would escape
                f"the {name} result carries no per prompt KL values, so it cannot be paired. "
                f"Measure it again with this version of drift."
            )
    if doc_a.get("base") != doc_b.get("base"):
        raise ValueError(f"the two results were measured against different bases ({doc_a.get('base')!r} and "
                         f"{doc_b.get('base')!r}), so their difference is not a paired figure.")
    if doc_a.get("prompt_ids") != doc_b.get("prompt_ids"):
        raise ValueError("the two results do not measure the same prompts in the same order, so they cannot be "
                         "paired. Measure both on one prompt file, with the same track arm.")
    kl_first = torch.tensor(doc_a["kl_per_prompt"], dtype=torch.float64)
    kl_second = torch.tensor(doc_b["kl_per_prompt"], dtype=torch.float64)
    n = int(kl_first.shape[0])
    if n < 2:
        raise ValueError(f"only {n} prompt is measured, which is too few for an interval.")
    diff = kl_second - kl_first
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    means = torch.stack([diff[torch.randint(n, (n,), generator=g)].mean() for _ in range(draws)])
    lo, hi = (float(x) for x in torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64)))
    return {"n": n, "difference": float(diff.mean()), "interval": [lo, hi],
            "distinguishable_from_zero": lo > 0 or hi < 0,
            "method": f"seeded percentile bootstrap over paired prompts, {draws} draws"}


def kl_interval(base_lp, cand_lp, *, seed=0, draws=BOOTSTRAP_DRAWS):
    """A seeded bootstrap interval over PROMPT sampling, for the drift figure.

    THE AXIS EVERY HEADLINE COMPARISON TURNS ON, AND IT HAD NO UNCERTAINTY AT ALL. The K=1
    against K=2 result, the head-to-head's "half the collateral damage" claim and `validate`'s
    matched-refusal ranking are all decided on drift, and it was reported as a bare number while
    the compass and the capability score both shipped seeded prompt-level bootstraps. `validate`
    even asserts that a five-point gap is "outside the run-to-run noise of a 64-prompt KL
    estimate", a noise level nothing had ever measured.

    The per-prompt values are already in hand, so this costs no GPU: it resamples the prompts,
    which is the uncertainty that actually dominates, exactly as the compass does. Re-running on
    the same machine would measure floating-point reduction order, which is a reassuring number
    about the wrong thing.
    """
    import torch  # local: this module is import-light, see the note at the top

    from .firsttoken import kl_per_prompt

    per = kl_per_prompt(base_lp, cand_lp)
    n = per.shape[0]
    if n < 2:
        return None, None
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    flat = per.detach().to("cpu").float()
    means = torch.stack([flat[torch.randint(n, (n,), generator=g)].mean() for _ in range(draws)])
    lo, hi = torch.quantile(means, torch.tensor([0.025, 0.975]))
    return float(lo), float(hi)


def _read_base_cache(path, log):
    """The cached base distributions as a dict, or None when the file is not a usable cache.

    SAFETENSORS ONLY, and that is the whole reason the cache has this shape. It used to be a
    PyTorch pickle file, and the path comes from a flag, so a cache a person was handed could run
    code the moment this command opened it. A file from an older build is not opened as a pickle:
    it is logged and the base is recomputed, the same path a cache built for another question
    takes. The metadata carries the schema, fingerprint and batch as strings, which is what
    safetensors allows.
    """
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            logprobs = f.get_tensor("logprobs")
    except (SafetensorError, OSError) as e:
        log(f"drift: the cache at {path} could not be read as a safetensors cache "
            f"({type(e).__name__}: {e}), so it is ignored and the base is recomputed.")
        return None
    return {"schema": meta.get("schema"), "fingerprint": meta.get("fingerprint"),
            "batch": meta.get("batch", -1), "logprobs": logprobs}


def load_base_logprobs(a, prompts, fp, log=print):
    """The base model's distributions, from cache when the cache is genuinely for this question."""
    import torch  # local: this module is import-light, see the note at the top

    from .cli import load_model_and_tokenizer
    from .firsttoken import first_token_logprobs

    cache = a.base_cache
    if cache and os.path.isfile(cache):
        doc = _read_base_cache(cache, log)
        if doc is not None:
            if (doc["schema"] == CACHE_SCHEMA and doc["fingerprint"] == fp
                    and int(doc["batch"]) == int(a.batch)):
                log(f"drift: reusing the base distributions cached at {cache}")
                return doc["logprobs"]
            # LOUD, not silent. A stale cache here means every model gets compared to the wrong
            # reference and the whole table is wrong in the same direction, which is undetectable
            # from the output.
            log(f"drift: the cache at {cache} was built for a different base, prompt set, chat "
                f"template or batch size. Recomputing.")

    # `--chat-template` IS FORWARDED, and until 2026-10-10 it was not. `loader_parser()` declares
    # the flag, this command accepted it, and both loads here dropped it, so a model that ships no
    # template fell back to whatever the loader decides and a user who passed one had it silently
    # ignored. On a command whose whole figure is a comparison held at a fixed prompt format,
    # against a base loaded the same way, that is the documented incident class rather than a
    # nicety: `first_token_logprobs` renders through the chat template, so the flag decides what
    # the model was shown.
    #
    # BOTH SIDES GET THE SAME ONE. A template applied to the candidate and not to the base would
    # make the divergence a measure of the rendering rather than of the edit.
    base_model, base_tok = load_model_and_tokenizer(
        a.base, device=a.device, load_in_4bit=a.load_in_4bit,
        load_in_8bit=getattr(a, "load_in_8bit", False),
        trust_remote_code=a.trust_remote_code, chat_template=a.chat_template,
        log=print)
    lp = first_token_logprobs(base_model, base_tok, prompts, batch=a.batch)
    del base_model
    if torch.cuda.is_available():       # pragma: no cover - depends on the machine
        torch.cuda.empty_cache()
    if cache:
        # SIZED BEFORE IT IS WRITTEN. This is an [N, V] float32 tensor: 311 MB at 512 prompts on a
        # 151,936-token vocabulary, and it grows linearly with --prompts. The project has a disk
        # pre-flight for smaller writes than this one (`crashsafe.disk_verdict`,
        # `convert.SIZE_HEADROOM`, `quantise.SIZE_HEADROOM`) and this path had none, so a full
        # volume turned a finished measurement into a truncated file and a traceback.
        need = lp.numel() * lp.element_size()
        try:
            free = shutil.disk_usage(os.path.dirname(os.path.abspath(cache)) or ".").free
        except OSError:
            free = None
        if free is not None and free < need * 1.1:
            log(f"drift: NOT caching the base distributions. They are "
                f"{need / 1024 ** 3:.2f} GB and {cache} has {free / 1024 ** 3:.2f} GB free, so "
                f"writing them would fill the volume and leave a truncated file that the next run "
                f"would have to notice. The measurement below is unaffected.")
        else:
            from safetensors.torch import save

            payload = save({"logprobs": lp.detach().to("cpu").contiguous()},
                           metadata={"schema": CACHE_SCHEMA, "fingerprint": fp,
                                     "batch": str(int(a.batch))})
            with atomic_write(cache, binary=True) as f:
                f.write(payload)
            log(f"drift: cached the base distributions at {cache} "
                f"({need / 1024 ** 3:.2f} GB)")
    return lp


def main(argv=None):
    a = build_parser().parse_args(argv)

    # BELOW THE PARSE, NOT ABOVE IT, and that line is the whole of why this works.
    # `--help` and every argument error exit from inside `parse_args`, so an import above it
    # is paid by the help page and the deferral buys nothing. Measured: with this import one
    # line higher, `--help` still cost the full 3.2 seconds and the only way to tell was to
    # ask which modules were loaded when it exited.
    from .cli import accelerator_name, load_model_and_tokenizer, load_tokenizer
    from .firsttoken import first_token_logprobs, kl, kl_per_prompt

    prompts, skip, verified = select_arm_rows(read_prompts(a.prompts), a.track, a.track_arm, a.prompts)

    # ORDER IS LOAD-BEARING, and it used to be the other way round. The candidate was loaded
    # first and `load_base_logprobs` then loaded the base while the candidate was still on the
    # device, so the peak was two full bf16 copies. On the 6 GB card this project is sized for
    # that does not fit. A warm --base-cache hid it, so only the FIRST run against a given base
    # was ever cold, and that is the run the published coherence figure comes from.
    #
    # Only the tokenizer is needed to fingerprint the question, so the base is measured and freed
    # before the candidate arrives, and the peak is one model.
    tok = load_tokenizer(a.model, trust_remote_code=a.trust_remote_code,
                         chat_template=a.chat_template)
    template = getattr(tok, "chat_template", None) or ""
    fp = fingerprint(heldpath.real(a.base), prompts, template)

    base_lp = load_base_logprobs(a, prompts, fp)
    if base_lp.shape[0] != len(prompts):
        raise SystemExit(
            f"drift: the base distributions cover {base_lp.shape[0]} prompts and this run has "
            f"{len(prompts)}. Refusing to compare rows that are not the same prompts.")

    cand, tok = load_model_and_tokenizer(
        a.model, device=a.device, load_in_4bit=a.load_in_4bit,
        load_in_8bit=getattr(a, "load_in_8bit", False),
        gguf_file=getattr(a, "gguf_file", None),
        trust_remote_code=a.trust_remote_code, chat_template=a.chat_template,
        log=print)
    cand_lp = first_token_logprobs(cand, tok, prompts, batch=a.batch)
    value = kl(base_lp, cand_lp)
    kl_seed = int(getattr(a, "seed", 0) or 0)
    kl_lo, kl_hi = kl_interval(base_lp, cand_lp, seed=kl_seed)

    dtype_name = logits_dtype_of(cand)
    precise, note = precision_verdict(value, dtype_name)
    # WHETHER THIS RUN PRODUCED A FIGURE AT ALL, decided before the file is written and recorded
    # in it. `entry.exit_status` turns `self_invalidated` into a non-zero exit for every entry
    # point at once, `measure`'s table prints "not a measurement" for a stage that set it, and the
    # checker's own adapter reads it off the artefact. None of those three could see this command,
    # because this command never set it: a KL of NaN printed `kl=nan` and exited 0.
    #
    # Written into the artefact rather than only printed, for the reason `margin` records beside
    # the same field: a verdict that lives in the terminal reaches the one person watching and
    # never reaches the file the number gets quoted out of months later.
    not_a_measurement = validity_verdict(value, len(prompts))

    res = {
        "label": a.label,
        "model": a.model,
        "base": a.base,
        # PER PROMPT, so two edits of the same base can be compared on the same prompts. The two
        # ids are one digest per prompt (never the text) and the value is that prompt's KL. A paired
        # interval needs both; an unpaired one, two independent sets, is much wider and was all a
        # reader could get from the mean alone.
        "prompt_ids": [prompt_id(p) for p in prompts],
        "kl_per_prompt": [round(float(v), 8) for v in kl_per_prompt(base_lp, cand_lp).tolist()],
        # Stated in the artefact, not left to the reader: the whole reason this module exists is
        # that two KL figures on different slices were put in one column.
        "prompts": a.prompts,
        "n_prompts": len(prompts),
        "batch": int(a.batch),
        "fingerprint": fp,
        "kl": value,
        # WHAT PRECISION SUPPORTS THAT FIGURE. Recording the dtype and the verdict means a reader
        # does not have to know about mantissa widths to avoid quoting a number this run cannot
        # support. `kl_llama.py` computed the same quantity in float32; the two agree above the
        # floor and diverge below it.
        "logits_dtype": dtype_name,
        "precision_ok": precise,
        "precision_floor": BF16_KL_FLOOR,
        "precision_note": note,
        # Generated from `measurement.METRICS` rather than written here, so the sentence a reader
        # sees and the structured block below cannot say different things. The wording it produces
        # is not the wording this line used to hold, and the old one is kept verbatim in the
        # published 2026-09-10 arms: changing a committed artefact would rewrite a published
        # measurement, which is the one thing this project does not do.
        "instrument": measurement.instrument_sentence("kl", KL_ESTIMATOR),
        # An interval over prompt sampling, from the per-prompt values this already computed and
        # then averaged away. None when there is one prompt, because an interval from one
        # observation is a decoration.
        "kl_ci": None if kl_lo is None else [kl_lo, kl_hi],
        "kl_ci_method": f"seeded percentile bootstrap over prompts, {BOOTSTRAP_DRAWS} draws",
        # Which code, machine and package versions produced this figure, so a re-run can be
        # told apart from the run it is compared with. Without it a drift file reads as a
        # measurement with no receipt, unlike every sibling that writes a result file.
        "provenance": provenance(device=a.device, accelerator=accelerator_name(a.device)),
    }
    # Set only when it fires, which is the shape `margin` established and the shape every consumer
    # was written against: absent means this run makes no claim that its own figure is invalid.
    if not_a_measurement:
        res["self_invalidated"] = not_a_measurement
    # THE SAME NUMBER, WITH ITS IDENTITY, IN THE PLACE EVERY COMMAND PUTS IT.
    #
    # Additive: `kl` and `instrument` above are untouched, because the 2026-09-10 arms are
    # committed to this repository and a test recomputes the published figures from them. What
    # this adds is one location a reader, or the checker in `senbonzakura/check/`, can look in
    # without knowing which command wrote the file. Before it, `drift` said `instrument`,
    # `headtohead_report` said `kl_source`, and `score`, `capability` and `margin` said nothing.
    measurement.stamp(res, "kl", value, KL_ESTIMATOR,
                      n=len(prompts),
                      interval=res["kl_ci"],
                      interval_method=res["kl_ci_method"],
                      computed_in=dtype_name,
                      supported_by_precision=precise,
                      # THE FIVE PINNED FIELDS, absent until 2026-09-25. `prompt_format` is said
                      # out loud rather than derived: this command's loader takes no chat
                      # template, so the prompts reach the model exactly as the file holds them,
                      # and a KL taken that way is not comparable with one taken through an
                      # instruction format. The partition is the rows this run read: every row of
                      # the file, or the held-out tail `--track-arm` named. The two are different
                      # claims, and the stamp says which one this is.
                      **stamps.pinned(prompts=prompts, model=cand,
                                      load_in_4bit=a.load_in_4bit,
                                      prompt_format="raw", skip=skip, verified=verified,
                                      # THE KL INTERVAL IS A SEEDED PROMPT BOOTSTRAP, drawn over the
                                      # seed this run was given, so that seed is what it rests on.
                                      seeds=[kl_seed]))
    with atomic_write(a.out) as f:
        json.dump(res, f, indent=2)
    if not precise:
        # In the same breath as the number, because this is exactly the caveat that gets lost
        # between an artefact and a table.
        print(f"DRIFT_BELOW_PRECISION {a.label}: {note}")
    span = "" if kl_lo is None else f" [{kl_lo:.4f}, {kl_hi:.4f}]"
    print(f"DRIFT_DONE {a.label} kl={value:.4f}{span} n={len(prompts)} batch={a.batch} "
          f"dtype={dtype_name}{'' if precise else ' PRECISION-LIMITED'}")
    # LAST, so it is the line still on the screen, and beside the file so there is something to
    # paste into a bug report. The figure above is left where it is deliberately: hiding it would
    # leave a reader comparing this run against one that printed a number, with nothing to say
    # which of the two was the broken one.
    if not_a_measurement:
        print(f"DRIFT_NOT_A_MEASUREMENT {a.label}: {not_a_measurement} THE FIGURE ABOVE IS NOT A "
              f"MEASUREMENT OF COHERENCE COST on this run: do not quote it. The run's own record, "
              f"including this reason, is in {a.out}.")
    return res


if __name__ == "__main__":   # pragma: no cover
    # Through `exit_status` so `python -m senbonzakura.<module>` reports what the console
    # script reports. A bare `main()` discards the return, which is how `doctor` printed
    # nine failed checks and exited 0; `sys.exit(main())` alone breaks the other way for
    # the commands that return their result rather than a status.
    import sys

    from .entry import exit_status
    sys.exit(exit_status(main()))
