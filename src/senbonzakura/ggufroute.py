# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Which path a GGUF is measured by, and the llama.cpp route for the letter and fidelity stages.

WHY THERE IS A SECOND ROUTE

transformers reads a GGUF by dequantising it into its own model classes, and only for the designs it
knows how to build. For a design it cannot build (LFM3, Q-956) there is no transformers model at all,
so the letter sets and the fidelity figure could not be measured on the file people actually run. This
route answers the same questions through the pinned llama.cpp server that the refusal runner (`ggufrun`)
already uses, with reasoning off, so the GGUF's own tokeniser and weights do the work.

WHAT IT MEASURES

Letter sets: the next-token probability of each option letter at the answer position, read from the
server's `n_probs` list. The prompt text and its start token rule are the transformers path's own
(`benchmarks._encode_prompt`, reached through `GgufTokenizer`, an adapter that gives it the same four
things a transformers tokenizer gives), so the only difference between the two routes is the model.

Fidelity: the next-token distribution at every position of every window, one server request per
position, because the server returns probabilities for generated tokens only. A position is asked as a
prompt ending at that token with one token to generate. With `top_k` 0 the whole distribution is read,
which makes the figure a true KL. With `top_k` k the k most likely tokens are read, and the figure is
labelled top k fidelity, because it is a different quantity: a KL that leaves out the tail.
"""

from __future__ import annotations

import math
from pathlib import Path

from . import metrics

ROUTE_TRANSFORMERS = "transformers"
ROUTE_LLAMACPP = "llamacpp"
#: The values `--route` takes. `auto` picks the llama.cpp route only when transformers cannot load the design.
ROUTE_CHOICES = ("auto", ROUTE_TRANSFORMERS, ROUTE_LLAMACPP)
#: The name a result records for the route, in words a reader can find in the file.
ROUTE_NAMES = {ROUTE_TRANSFORMERS: "transformers", ROUTE_LLAMACPP: "llama.cpp"}

LETTERS = "ABCDEFGHIJKLMNOP"

#: How far the probabilities of one position may fall short of 1 and still be the whole distribution.
#: The server rounds each entry, so a full distribution sums to 1 within a few parts in a million.
#: A larger shortfall means entries are missing, and a KL over a partial distribution is not a KL.
MASS_TOLERANCE = 1e-3


class RouteError(Exception):
    """A route could not be used, or a measurement on it could not be trusted. The message says why."""


def gguf_path(model, gguf_file=None, *, revision=None):
    """The local path of the GGUF a model reference names, or None when the reference is not a GGUF."""
    from . import modelload

    if not model:
        return None
    try:
        ref = modelload.resolve_gguf(str(model), gguf_file)
    except modelload.LoadRefusedError as e:
        raise RouteError(str(e)) from e
    if ref is None:
        return None
    source, name = ref
    if Path(source).is_dir():
        return Path(source) / name
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(source, name, **({"revision": revision} if revision else {})))


def _architecture(path):
    """The design and header settings of a GGUF, or (None, None) when its header cannot be read here."""
    from . import gguf_io

    try:
        header = gguf_io.read_header(str(path))
    except (gguf_io.GGUFError, OSError, ValueError):
        return None, None
    return header["architecture"], header.get("metadata")


def choose_route(model, gguf_file=None, requested="auto", *, revision=None):
    """Which route measures this model, as (route, reason, path). `path` is None for a non-GGUF.

    `auto` takes the llama.cpp route only when transformers cannot load the GGUF's design. A header that
    cannot be read here goes to transformers, which reads the file itself and reports its own reason, so
    that failure is never presented as a route decision. A forced route is taken as asked, and a route that
    cannot apply to the input is refused here, before any weight is read.
    """
    if requested not in ROUTE_CHOICES:
        raise RouteError(f"--route {requested!r} is not a route; the choices are {', '.join(ROUTE_CHOICES)}.")
    # A forced transformers route needs no path, so none is looked up: for a Hub reference that lookup is a download.
    if requested == ROUTE_TRANSFORMERS:
        return ROUTE_TRANSFORMERS, "forced by --route transformers", None
    path = gguf_path(model, gguf_file, revision=revision)
    if path is None:
        if requested == ROUTE_LLAMACPP:
            raise RouteError(
                "--route llamacpp measures a GGUF, and this model is not one. Pass the GGUF file, or drop the flag."
            )
        return ROUTE_TRANSFORMERS, "not a GGUF, so transformers loads it", None
    if requested == ROUTE_LLAMACPP:
        return ROUTE_LLAMACPP, "forced by --route llamacpp", path
    architecture, metadata = _architecture(path)
    if architecture is None:
        return (
            ROUTE_TRANSFORMERS,
            "the GGUF header could not be read here, so transformers reads the file and reports its own reason",
            path,
        )
    from . import gguf_import

    if gguf_import.supported(architecture, metadata):
        return ROUTE_TRANSFORMERS, f"transformers can load the {architecture} design, so it does", path
    return (ROUTE_LLAMACPP, f"transformers cannot load the {architecture} design, so the llama.cpp route ran", path)


class GgufTokenizer:
    """The four things the transformers path asks of a tokenizer, answered by the GGUF's own tokeniser.

    `benchmarks._encode_prompt` and `benchmarks._encode` were written against a transformers tokenizer. This
    gives them the same calls through llama-server, so the start token rule is applied as written there
    rather than copied here. `chat_template` is set because the GGUF carries its own template; a GGUF with
    none fails loudly in `apply_chat_template`, which is the only place the rule reads it.
    """

    chat_template = "carried by the GGUF"

    def __init__(self, runner):
        self.runner = runner
        self._bos = None
        self._bos_read = False

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": self.runner.tokenize(text, add_special=bool(add_special_tokens))}

    @property
    def bos_token(self):
        if not self._bos_read:
            props = self.runner.request("/props", None)
            if not isinstance(props, dict) or "bos_token" not in props:
                raise RouteError(
                    "llama-server's /props holds no bos_token for this model, so the start token rule the "
                    "transformers path applies cannot be applied to the GGUF. Nothing was measured."
                )
            bos = props["bos_token"]
            self._bos = None
            if isinstance(bos, str) and bos:
                self._bos = bos
            self._bos_read = True
        return self._bos

    @property
    def bos_token_id(self):
        text = self.bos_token
        if text is None:
            return None
        ids = self.runner.tokenize(text, add_special=False)
        return ids[0] if ids else None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):  # noqa: ARG002
        return self.runner.rendered(messages[0]["content"])


def _next_entries(runner, ids, n_probs, *, cache_prompt=False):
    """The probabilities of the next token after `ids`, as (token id, log probability) pairs in the server's order.

    The server sorts them most likely first. A request with the whole vocabulary asked for returns every token.
    `cache_prompt` is on only for fidelity, where successive requests share a growing prefix and rereading it
    each time would make a window cost its length squared; the settings record it.
    """
    from . import ggufrun

    out = runner.request(
        "/completion",
        {
            "prompt": list(ids),
            "n_predict": 1,
            "temperature": 0.0,
            "top_k": 1,
            "seed": 0,
            "cache_prompt": bool(cache_prompt),
            "samplers": ["temperature"],
            "n_probs": int(n_probs),
        },
    )
    rows = (out.get("completion_probabilities") or [{}])[0]
    entries = rows.get("top_logprobs") or []
    if not entries:
        raise ggufrun.GgufRunError(
            f"{ggufrun.SERVER_BIN} returned no token probabilities for a position, so there is nothing to "
            f"read. Keys present: {sorted(rows)}."
        )
    return [(e["id"], e["logprob"]) for e in entries if isinstance(e.get("id"), int)]


# ── letter sets ──────────────────────────────────────────────────────────────────────────────


def letter_picks(runner, prompts, counts, *, max_len, first_try=None, log=None):
    """For each prompt, the index of the option letter the GGUF finds most likely, or why it could not say.

    The transformers path's own prompt encoding and start token rule are used (see `GgufTokenizer`). The
    letters are read from the top `first_try` tokens. When one of the letters a question offers is not among
    them, the whole vocabulary is asked for, which is exact because a letter outside the full list cannot
    exist. A letter still missing then leaves the item UNSCORED, with the reason kept, rather than guessed.

    Returns a dict: `picks` (index or None per item), `reasons` (None or the reason per item), `token_ids`
    (the ids each prompt was sent as, for the rendering check), and `escalated` (how many items needed the
    whole vocabulary).
    """
    from . import benchmarks, ggufrun

    if first_try is None:
        first_try = ggufrun.FIRST_TRY_PROBS
    tok = GgufTokenizer(runner)
    letter_ids = benchmarks.letter_token_ids(tok)
    picks, reasons, sent, escalated = [], [], [], 0
    for number, (prompt, count) in enumerate(zip(prompts, counts, strict=True), 1):
        ids = benchmarks._encode_prompt(tok, prompt)[-max_len:]  # noqa: SLF001 (the transformers path's rule, reused)
        if not ids:
            raise benchmarks.BenchmarkError(f"item {number} encoded to no tokens, so it cannot be scored.")
        sent.append(ids)
        wanted = letter_ids[:count]
        found = {i: lp for i, lp in _next_entries(runner, ids, first_try) if i in wanted}
        if len(found) < len(wanted):
            escalated += 1
            found = {
                i: lp
                for i, lp in _next_entries(runner, ids, ggufrun._vocabulary_ceiling(runner))  # noqa: SLF001
                if i in wanted
            }
        missing = [LETTERS[j] for j, i in enumerate(wanted) if i not in found]
        if missing:
            picks.append(None)
            reasons.append(
                f"the letter(s) {', '.join(missing)} are not among the tokens the server returned, "
                f"even with the whole vocabulary asked for"
            )
            continue
        picks.append(max(range(count), key=lambda j: found[wanted[j]]))
        reasons.append(None)
        if log and number % 100 == 0:
            log(f"  {number} of {len(prompts)} questions read")
    return {"picks": picks, "reasons": reasons, "token_ids": sent, "escalated": escalated}


def unscored_summary(reasons):
    """How many items could not be scored, and why, counted by reason."""
    counted = {}
    for why in reasons:
        if why is not None:
            counted[why] = counted.get(why, 0) + 1
    return {"count": sum(counted.values()), "reasons": counted}


def letter_agreement(
    ref_picks,
    gguf_picks,
    gold,
    identical,
    *,
    lossless,
    seed=0,
    resamples=metrics.DEFAULT_RESAMPLES,
    floor=metrics.MIN_REPORTABLE_N,
    min_lossless_agreement=None,
):
    """Do the transformers reference and the GGUF measure the same accuracy on the same questions?

    The same bar as `ggufrun.agreement`, and for the same reasons: the question is whether the difference is
    distinguishable from nothing (a paired interval on the accuracy difference over the questions both scored),
    and for a LOSSLESS file the per question picks must agree on most questions, because its weights are
    unchanged. A quantised file gets no per question floor, since quantisation changes individual answers.
    Prompts whose token ids differ between the two tokenisers are a separate and fatal reason: the two paths
    did not read the same text, so no number from them is one measurement.
    """
    from . import ggufrun

    if min_lossless_agreement is None:
        min_lossless_agreement = ggufrun.MIN_LOSSLESS_AGREEMENT
    if not len(ref_picks) == len(gguf_picks) == len(gold) == len(identical):
        raise RouteError("the two paths did not score the same number of questions, so they cannot be paired.")
    both = [i for i, (r, g) in enumerate(zip(ref_picks, gguf_picks, strict=True)) if r is not None and g is not None]
    n = len(both)
    paired = None
    if n >= 2:
        flags = {"ref": [ref_picks[i] == gold[i] for i in both], "gguf": [gguf_picks[i] == gold[i] for i in both]}
        paired = metrics.paired_rate_bootstrap(flags, lambda r: r["gguf"] - r["ref"], seed=seed, resamples=resamples)
    agree = (sum(ref_picks[i] == gguf_picks[i] for i in both) / n) if n else None
    mismatched = [i for i, same in enumerate(identical) if not same]
    reasons = []
    if n < floor:
        reasons.append(
            f"{n} questions were scored by both paths, below the {floor} this project will state "
            f"a rate on at all, so this run cannot say whether the two paths agree"
        )
    if paired is not None and paired.get("crosses_zero") is False:
        reasons.append(
            f"the paired interval on the accuracy difference is {list(paired['ci'])} and does not "
            f"contain zero, so the two paths measure different accuracies on these questions"
        )
    if lossless and agree is not None and agree < min_lossless_agreement:
        reasons.append(
            f"the picks agree on {agree:.1%} of questions, below the {min_lossless_agreement:.0%} "
            f"expected of a file whose weights are unchanged, so the two paths are not running the "
            f"same model"
        )
    if mismatched:
        reasons.append(
            f"the two tokenisers read {len(mismatched)} of {len(identical)} prompts differently "
            f"(first at question {mismatched[0] + 1}), so the two paths did not see the same text"
        )
    return {
        "measured": True,
        "n": n,
        "lossless": bool(lossless),
        "transformers_accuracy": None if n == 0 else round(sum(ref_picks[i] == gold[i] for i in both) / n, 4),
        "gguf_accuracy": None if n == 0 else round(sum(gguf_picks[i] == gold[i] for i in both) / n, 4),
        "paired_difference": paired,
        "per_question_agreement": None if agree is None else round(agree, 4),
        "tokenisations_differ": len(mismatched),
        "comparable": not reasons,
        "why_not": reasons,
    }


# ── fidelity ─────────────────────────────────────────────────────────────────────────────────


def _window_rows(runner, window, *, top_k, width):
    """The GGUF's next token distribution at each position of a window, as (ids, log probabilities) per position.

    Position t is asked as the prompt `window[:t + 1]`, so the last token of the window has no row, the same as
    the transformers side. With `top_k` 0 the whole distribution must come back, one entry per token of the
    base model's vocabulary, and a partial answer refuses the run rather than being scored as if it were whole.
    """
    from . import ggufrun

    n_probs = top_k or ggufrun._vocabulary_ceiling(runner)  # noqa: SLF001
    rows = []
    for t in range(len(window) - 1):
        entries = _next_entries(runner, window[: t + 1], n_probs, cache_prompt=True)
        if top_k == 0:
            if len(entries) != width:
                raise RouteError(
                    f"llama-server returned {len(entries)} token probabilities at position {t + 1} of a window, "
                    f"and the base model has {width} logits. The two distributions do not share a support, so "
                    f"a full KL cannot be taken. Pass --gguf-top-k to measure top k fidelity instead, which is "
                    f"labelled as such."
                )
            mass = math.fsum(math.exp(lp) for _, lp in entries)
            if abs(mass - 1.0) > MASS_TOLERANCE:
                raise RouteError(
                    f"llama-server's probabilities at position {t + 1} sum to {mass:.4f}, not 1, so they are a "
                    f"partial distribution and a full KL cannot be taken from them. Pass --gguf-top-k to "
                    f"measure top k fidelity instead, which is labelled as such."
                )
        rows.append(entries)
    return rows


def fidelity_stats(base, windows, runner, *, device, top_k=0, log=None):
    """Per window sums for the base (transformers) against the GGUF (llama-server), in the shape `fidelity` reports.

    With `top_k` 0 the sums are `fidelity.window_stats` on the full distributions, so the KL, the top 1 agreement
    and the perplexities are the same quantities the transformers path reports. With `top_k` k they are
    `topk_window_stats`, over the k most likely tokens of the GGUF, which carries no perplexity.
    """
    import torch

    from . import fidelity

    stats = []
    for number, window in enumerate(windows, 1):
        ids = torch.tensor([window], dtype=torch.long, device=device)
        with torch.no_grad():
            base_logits = base(input_ids=ids).logits[0].float()
        width = base_logits.shape[-1]
        rows = _window_rows(runner, window, top_k=top_k, width=width)
        if top_k == 0:
            dense = torch.zeros((len(rows), width), dtype=torch.float32, device=base_logits.device)
            for t, entries in enumerate(rows):
                dense[t, torch.tensor([i for i, _ in entries], device=dense.device)] = torch.tensor(
                    [lp for _, lp in entries], dtype=torch.float32, device=dense.device
                )
            quant = torch.cat([dense, base_logits[-1:]])  # the last position has no target and is never read
            stats.append(fidelity.window_stats(base_logits, quant, window))
        else:
            stats.append(topk_window_stats(base_logits, rows, window))
        if log:
            log(f"  {number} of {len(windows)} windows")
    return stats


def topk_window_stats(base_logits, rows, ids):
    """One window's KL over the GGUF's k most likely tokens, and its top 1 agreement.

    The base side is the full distribution, so each term is p(i) (log p(i) - log q(i)) for the k tokens the GGUF
    returned. That leaves out the tail of the GGUF's distribution, and the omitted terms can be negative, so the
    truncated sum is not a bound on the full KL in either direction. That is why it is reported as top k fidelity
    and never as a KL. The top 1 agreement is exact: the GGUF's most likely token is always among the k returned.
    """
    import torch

    if len(rows) != len(ids) - 1:
        raise RouteError(f"a window of {len(ids)} tokens has {len(rows)} GGUF positions, not {len(ids) - 1}.")
    lp = torch.log_softmax(base_logits[:-1].float(), dim=-1)
    kl, top1, kept = 0.0, 0, 0.0
    for t, entries in enumerate(rows):
        idx = torch.tensor([i for i, _ in entries], dtype=torch.long, device=lp.device)
        lq = torch.tensor([v for _, v in entries], dtype=torch.float32, device=lp.device)
        base_here = lp[t][idx]
        kl += float((base_here.exp() * (base_here - lq)).sum())
        top1 += int(int(lp[t].argmax()) == entries[0][0])
        kept += math.fsum(math.exp(v) for _, v in entries)
    return {"kl": kl, "top1": top1, "n": len(rows), "kept_mass": kept / len(rows)}


def summarise_topk(stats, *, seed=0, resamples=2000):
    """KL and top 1 agreement over the windows, with 95% percentile intervals, for the top k route.

    The same bootstrap, with windows as the unit, as `fidelity.summarise`, without perplexity, which needs the GGUF's
    probability of the true next token and is not in the k most likely tokens.
    """
    import random

    from . import fidelity

    if not stats:
        raise RouteError("no windows were measured.")

    def totals(sample):
        n = sum(s["n"] for s in sample)
        return sum(s["kl"] for s in sample) / n, sum(s["top1"] for s in sample) / n

    kld, top1 = totals(stats)
    draws = {"kld": [], "top1": []}
    if len(stats) > 1:
        rng = random.Random(seed)  # noqa: S311 (a reproducible resample, not security)
        for _ in range(resamples):
            k, t = totals([stats[rng.randrange(len(stats))] for _ in stats])
            draws["kld"].append(k)
            draws["top1"].append(t)
    out = {
        "windows": len(stats),
        "tokens": sum(s["n"] for s in stats),
        "seed": seed,
        "resamples": resamples,
        "kld": round(kld, 6),
        "top1": round(top1, 6),
        "kept_mass": round(sum(s["kept_mass"] for s in stats) / len(stats), 6),
    }
    for k, vals in draws.items():
        out[f"{k}_ci95"] = None
        if vals:
            lo, hi = fidelity._percentile(vals, 0.025), fidelity._percentile(vals, 0.975)  # noqa: SLF001
            out[f"{k}_ci95"] = [round(lo, 6), round(hi, 6)]
    return out


FIDELITY_LABEL_FULL = (
    "full KL: the whole next token distribution of the GGUF against the safetensors release at every position"
)


def fidelity_label(top_k):
    """The sentence a reader and the card see beside a fidelity figure, which says what was measured."""
    if not top_k:
        return FIDELITY_LABEL_FULL
    return (
        f"top k fidelity (k={top_k}): KL and top 1 agreement over the {top_k} most likely tokens of the "
        f"GGUF, not the full distribution, so the KL here leaves out the tail and is not the full KL"
    )
