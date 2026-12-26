# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""How faithful a quantised build is to its full precision original: KLD, Top-1 agreement, perplexity.

A quantised model is a smaller copy of another, and the honest question about a copy is how far it
drifts from the original, not how it scores on a leaderboard. Three numbers answer it, all taken on
the same text with the same tokens:

- **KLD**: the mean Kullback-Leibler divergence from the original's next-token distribution to the
  copy's, in nats, over every position. Zero means the copy predicts exactly what the original does.
  It sees changes that never flip the top choice, which is why it is the number to watch.
- **Top-1 agreement**: how often the two models' single most likely next token is the same one.
- **Perplexity change**: the perplexity of each model on the text (against the true next token), and
  the difference. A copy can score lower perplexity than the original on a small sample by luck, so
  the change comes with an interval and a negative figure is not read as an improvement.

THE INTERVAL

Each text is cut into windows. Windows are the unit that is resampled (a percentile bootstrap, seeded),
because neighbouring tokens in one window are not independent and treating them as independent would
claim more precision than the sample has. The record keeps the window count, so a thin sample is
visible.

WHICH WEIGHTS ARE COMPARED

Whatever the loader hands back. A GGUF is read by `transformers`, which dequantises it to the values
the quantised weights represent, so the logits are those weights' logits in a different kernel. The
numbers are therefore the cost of the quantised WEIGHTS, and may differ in the last digits from what
llama.cpp's own perplexity tool reports for the same file. Both models are held in memory at once, so
this suits builds up to a few billion parameters on one card; pass a smaller `--windows` or `--ctx`
when memory is short.
"""
from __future__ import annotations

import json
import math
import random
import re

from ._prog import PROG


class FidelityError(Exception):
    """The comparison could not be made, and why."""


def window_ids(ids, ctx, max_windows):
    """Cut token ids into whole windows of `ctx` tokens, at most `max_windows` of them."""
    if ctx < 2:
        raise FidelityError("--ctx must be at least 2 tokens: one to read and one to predict.")
    windows = [ids[i:i + ctx] for i in range(0, len(ids) - ctx + 1, ctx)]
    if max_windows:
        windows = windows[:max_windows]
    if not windows:
        raise FidelityError(f"the text is {len(ids)} tokens, shorter than one {ctx} token window. "
                            f"Give it more text, or lower --ctx.")
    return windows


def window_span(text):
    """A window range such as 33-35: first and last window, counted from 1, both included."""
    m = re.fullmatch(r"(\d+)-(\d+)", text)
    if m is None:
        raise FidelityError(f"--window-range is FIRST-LAST, such as 33-35, and was {text!r}.")
    first, last = int(m.group(1)), int(m.group(2))
    if first < 1 or last < first:
        raise FidelityError(f"--window-range must start at window 1 or later and end at or after its start, "
                            f"and was {text!r}.")
    return first, last


def select_windows(windows, span):
    """The windows of a range, from a cut of the whole text. A range past the end of the text is refused."""
    first, last = span
    if last > len(windows):
        raise FidelityError(f"--window-range asks for windows {first} to {last}, but the text is {len(windows)} "
                            f"windows long.")
    return windows[first - 1:last]


def cut_windows(ids, a):
    """The windows to measure, the range they came from (None for a whole or first-N run), and how many the text has."""
    if a.window_range is None:
        windows = window_ids(ids, a.ctx, 64 if a.windows is None else a.windows)
        return windows, None, len(window_ids(ids, a.ctx, 0))
    if a.windows is not None:
        raise FidelityError("--window-range and --windows cannot both be set: --windows takes the first windows, "
                            "and --window-range picks the ones it names.")
    span = window_span(a.window_range)
    whole = window_ids(ids, a.ctx, 0)
    return select_windows(whole, span), span, len(whole)


def window_stats(base_logits, quant_logits, ids):
    """One window's sums: KL, Top-1 hits, each model's negative log likelihood, and token count.

    `base_logits` and `quant_logits` are [T, V] for the window; position t predicts token t + 1, so
    the last position has no target and is left out of every figure alike.
    """
    import torch

    if base_logits.shape != quant_logits.shape:
        raise FidelityError(f"the two models' outputs differ in shape ({tuple(base_logits.shape)} against "
                            f"{tuple(quant_logits.shape)}); they do not share a vocabulary.")
    lp = torch.log_softmax(base_logits[:-1].float(), dim=-1)
    lq = torch.log_softmax(quant_logits[:-1].float(), dim=-1)
    target = torch.as_tensor(ids[1:], device=lp.device)
    kl = (lp.exp() * (lp - lq)).sum(dim=-1)
    return {"kl": float(kl.sum()), "top1": int((lp.argmax(-1) == lq.argmax(-1)).sum()),
            "nll_base": float(-lp.gather(1, target[:, None]).sum()),
            "nll_quant": float(-lq.gather(1, target[:, None]).sum()), "n": int(target.numel())}


def _totals(stats):
    n = sum(s["n"] for s in stats)
    return {"kld": sum(s["kl"] for s in stats) / n, "top1": sum(s["top1"] for s in stats) / n,
            "ppl_base": math.exp(sum(s["nll_base"] for s in stats) / n),
            "ppl_quant": math.exp(sum(s["nll_quant"] for s in stats) / n)}


def _percentile(values, q):
    values = sorted(values)
    pos = q * (len(values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def summarise(stats, *, seed=0, resamples=2000):
    """The point estimates and their 95% bootstrap intervals over windows."""
    if not stats:
        raise FidelityError("no windows were measured.")
    point = _totals(stats)
    point["ppl_change"] = point["ppl_quant"] - point["ppl_base"]
    point["ppl_change_pct"] = 100.0 * point["ppl_change"] / point["ppl_base"]
    rng = random.Random(seed)  # noqa: S311 (a reproducible resample, not security)
    draws = {k: [] for k in ("kld", "top1", "ppl_change", "ppl_change_pct")}
    if len(stats) > 1:
        for _ in range(resamples):
            t = _totals([stats[rng.randrange(len(stats))] for _ in stats])
            draws["kld"].append(t["kld"])
            draws["top1"].append(t["top1"])
            change = t["ppl_quant"] - t["ppl_base"]
            draws["ppl_change"].append(change)
            draws["ppl_change_pct"].append(100.0 * change / t["ppl_base"])
    out = {"windows": len(stats), "tokens": sum(s["n"] for s in stats), "seed": seed, "resamples": resamples}
    for k, v in point.items():
        out[k] = round(v, 6)
    for k, vals in draws.items():
        out[f"{k}_ci95"] = [round(_percentile(vals, 0.025), 6), round(_percentile(vals, 0.975), 6)] if vals else None
    return out


def compare(base, quant, windows, device, *, batch=1, log=None, first=1, total=None):
    """Run every window through both models and return the per window sums."""
    import torch

    total = len(windows) if total is None else total
    stats = []
    for b in range(0, len(windows), batch):
        chunk = windows[b:b + batch]
        ids = torch.tensor(chunk, dtype=torch.long, device=device)
        with torch.no_grad():
            lb = base(input_ids=ids).logits
            lq = quant(input_ids=ids.to(quant.device)).logits.to(lb.device)
        for row, window in enumerate(chunk):
            stats.append(window_stats(lb[row], lq[row], window))
        if log:
            log(f"  {first - 1 + min(b + batch, len(windows))} of {total} windows")
    return stats


def shared_ids(tok, qtok, text):
    """The text's token ids, refused unless both tokenizers agree on them exactly."""
    ids = list(tok(text, add_special_tokens=False)["input_ids"])
    if list(qtok(text, add_special_tokens=False)["input_ids"]) != ids:
        raise FidelityError("the two models tokenise the text differently, so their predictions cannot be "
                            "compared position by position. Quantise from the same model and tokenizer.")
    return ids


def text_for(a, log=print):
    """The text to measure on: a file, or the prompts of a catalogued set (fetched with hashes checked)."""
    if a.text:
        try:
            with open(a.text, encoding="utf-8") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError) as e:
            raise FidelityError(f"cannot read --text {a.text}: {e}") from e
        return text, f"file:{a.text}"
    from . import benchmarks
    record, path = benchmarks.fetch_set(a.from_benchmark, a.catalogue, log=log)
    items = benchmarks.choose(benchmarks.read_items(path), a.sample_items, 0, a.seed)
    return "\n\n".join(str(it["prompt"]) for it in items), f"{a.from_benchmark}@{record['revision']}"


def build_parser():
    from . import argresolve
    from .argresolve import whole_number
    from .benchmarks import DEFAULT_CATALOGUE
    from .parser import TRUST_REMOTE_CODE_HELP

    ap = argresolve.ParserThatNamesUnknownFlags(
        allow_abbrev=False, prog=f"{PROG} fidelity",
        description="How far a quantised build drifts from its full precision original: KLD, Top-1 "
                    "agreement and perplexity change, on the same text, with 95% intervals.")
    ap.add_argument("base", metavar="BASE", help="the full precision model (a Hub id or a folder)")
    ap.add_argument("--quant", required=True, metavar="MODEL",
                    help="the quantised build: a folder or Hub id; with --quant-gguf-file, the folder or repo "
                         "holding the GGUF")
    ap.add_argument("--quant-gguf-file", dest="quant_gguf_file", default=None, metavar="NAME",
                    help="the GGUF file in --quant")
    ap.add_argument("--quant-4bit", dest="quant_4bit", action="store_true", help="load --quant in 4 bit (bitsandbytes)")
    ap.add_argument("--quant-8bit", dest="quant_8bit", action="store_true", help="load --quant in 8 bit (bitsandbytes)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", default=None, help="a UTF-8 text file to measure on")
    src.add_argument("--from-benchmark", dest="from_benchmark", default=None, metavar="NAME",
                     help="use the questions of a catalogued set as the text")
    ap.add_argument("--sample-items", dest="sample_items", type=whole_number("--sample-items"), default=400,
                    help="how many items of a catalogued set to join into the text (default 400)")
    ap.add_argument("--catalogue", default=DEFAULT_CATALOGUE, help="the catalogue's web address or a local folder")
    ap.add_argument("--route", choices=("auto", "transformers", "llamacpp"), default="auto",
                    help="how a GGUF --quant is read: auto uses the llama.cpp route only when transformers cannot load "
                         "its design; transformers or llamacpp forces one route")
    ap.add_argument("--gguf-top-k", dest="gguf_top_k", type=whole_number("--gguf-top-k"), default=0, metavar="K",
                    help="on the llama.cpp route, read the GGUF's K most likely tokens instead of its whole "
                         "distribution. 0 (the default) reads the whole distribution, which is a full KL. A K is "
                         "labelled top k fidelity in the result, because it is a different quantity")
    ap.add_argument("--ctx", type=whole_number("--ctx", minimum=2), default=512, help="tokens per window (default 512)")
    ap.add_argument("--windows", type=whole_number("--windows"), default=None,
                    help="most windows to measure (default 64, 0 = all); cannot be combined with --window-range")
    ap.add_argument("--window-range", dest="window_range", default=None, metavar="FIRST-LAST",
                    help="measure only these windows of the text, counted from 1, both ends included, as in 33-35. "
                         "The result is marked as a partial run, and a card will not use it")
    ap.add_argument("--batch", type=whole_number("--batch", minimum=1), default=1, help="windows per forward pass")
    ap.add_argument("--seed", type=whole_number("--seed"), default=0, help="seed for the interval")
    ap.add_argument("--bootstrap", type=whole_number("--bootstrap"), default=2000, help="resamples for the intervals")
    ap.add_argument("--device", default="cuda", help="device for both models (default cuda)")
    ap.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto",
                    help="weight precision for both models; auto is bfloat16 on a card and float32 on a CPU")
    ap.add_argument("--trust-remote-code", dest="trust_remote_code", action="store_true",
                    help=TRUST_REMOTE_CODE_HELP)
    ap.add_argument("--out", default=None, help="where the result is written (default: ./fidelity.json)")
    return ap


def main(argv=None, *, loader=None):
    from .argresolve import refuse_to_overwrite

    a = build_parser().parse_args(argv)
    if a.quant_4bit and a.quant_8bit:
        raise SystemExit("fidelity: --quant-4bit and --quant-8bit cannot both be set.")
    a.out = a.out or refuse_to_overwrite("fidelity.json", what="fidelity result")
    if loader is None:
        from .cli import load_model_and_tokenizer as loader
    from . import ggufroute, ggufrun
    try:
        route, route_reason, gguf_path = ggufroute.choose_route(a.quant, a.quant_gguf_file, a.route)
    except ggufroute.RouteError as e:
        raise SystemExit(f"fidelity: {e}") from e
    if a.gguf_top_k and route != ggufroute.ROUTE_LLAMACPP:
        raise SystemExit(f"fidelity: --gguf-top-k applies to the llama.cpp route, and this run is on the "
                         f"{ggufroute.ROUTE_NAMES[route]} route, so the figure would not change. Drop the flag, "
                         f"or pass --route llamacpp.")
    if route == ggufroute.ROUTE_LLAMACPP and (a.quant_4bit or a.quant_8bit):
        raise SystemExit("fidelity: --quant-4bit and --quant-8bit need transformers, and the llama.cpp route reads "
                         "the GGUF at its own precision. Drop the flag.")
    try:
        text, source = text_for(a)
        from .benchmarks import resolve_dtype
        dtype = resolve_dtype(a.dtype, a.device)
        base, tok = loader(a.base, device=a.device, dtype=dtype, trust_remote_code=a.trust_remote_code,
                           needs_chat_template=False, log=print)
        if route == ggufroute.ROUTE_LLAMACPP:
            with ggufrun.GgufRunner(str(gguf_path), log=print) as runner:
                ids = shared_ids(tok, ggufroute.GgufTokenizer(runner), text)
                windows, span, total = cut_windows(ids, a)
                first = span[0] if span else 1
                stats = ggufroute.fidelity_stats(base, windows, runner, device=a.device, top_k=a.gguf_top_k, log=print,
                                                 first=first, total=total)
                result = (ggufroute.summarise_topk(stats, seed=a.seed, resamples=a.bootstrap) if a.gguf_top_k
                          else summarise(stats, seed=a.seed, resamples=a.bootstrap))
                result["quant_runner"] = runner.provenance()
                result.update(ggufroute.raw_sum_record(stats))
            load = "llama.cpp"
        else:
            quant, qtok = loader(a.quant, device=a.device, dtype=dtype, load_in_4bit=a.quant_4bit,
                                 load_in_8bit=a.quant_8bit,
                                 gguf_file=a.quant_gguf_file, trust_remote_code=a.trust_remote_code,
                                 needs_chat_template=False, log=print)
            ids = shared_ids(tok, qtok, text)
            windows, span, total = cut_windows(ids, a)
            stats = compare(base, quant, windows, a.device, batch=a.batch, log=print,
                            first=span[0] if span else 1, total=total)
            result = summarise(stats, seed=a.seed, resamples=a.bootstrap)
            load = "4bit" if a.quant_4bit else "8bit" if a.quant_8bit else "gguf" if a.quant_gguf_file else "as stored"
    except (FidelityError, ggufroute.RouteError, ggufrun.GgufRunError) as e:
        raise SystemExit(f"fidelity: {e}") from e
    top_k = a.gguf_top_k if route == ggufroute.ROUTE_LLAMACPP else 0
    result.update({"base": a.base, "quant": a.quant, "quant_gguf_file": a.quant_gguf_file, "text": source,
                   "ctx": a.ctx, "dtype": str(dtype).removeprefix("torch.") if dtype else "auto", "quant_load": load,
                   "route": ggufroute.ROUTE_NAMES[route], "route_reason": route_reason,
                   "fidelity_basis": "top_k" if top_k else "full distribution", "top_k": top_k or None,
                   "window_range": list(span) if span else None,
                   "fidelity_label": ggufroute.fidelity_label(top_k)})
    print(f"fidelity of {a.quant} against {a.base} over {result['tokens']} tokens in {result['windows']} windows")
    print(f"  route          {result['route']}, because {route_reason}")
    print(f"  {result['fidelity_label']}")
    print(f"  KLD            {result['kld']:.5f} nats (95% interval {_fmt(result['kld_ci95'])})")
    print(f"  Top-1 agrees   {result['top1']:.2%} (95% interval {_fmt(result['top1_ci95'], pct=True)})")
    if "ppl_base" in result:
        print(f"  perplexity     {result['ppl_base']:.3f} -> {result['ppl_quant']:.3f}, change "
              f"{result['ppl_change']:+.3f} ({result['ppl_change_pct']:+.2f}%, 95% interval "
              f"{_fmt(result['ppl_change_ci95'])})")
    else:
        print("  perplexity     not measured: the k most likely tokens do not hold the GGUF's probability of the true "
              "next token at every position")
    from .crashsafe import atomic_write, provenance
    result["provenance"] = provenance(device=a.device)
    with atomic_write(a.out) as fh:
        json.dump(result, fh, indent=2)
    print(f"written to {a.out}")
    return 0


def _fmt(ci, pct=False):
    if not ci:
        return "not available with one window"
    return f"{ci[0]:.2%} to {ci[1]:.2%}" if pct else f"{ci[0]:.5f} to {ci[1]:.5f}"


if __name__ == "__main__":   # pragma: no cover
    # Through `exit_status` so `python -m senbonzakura.fidelity` reports what `senbonzakura fidelity`
    # reports; a bare `main()` would discard the return and exit 0 whatever the run said.
    import sys

    from .entry import exit_status
    sys.exit(exit_status(main()))
