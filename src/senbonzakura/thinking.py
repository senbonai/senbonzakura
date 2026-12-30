#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Measuring a model that thinks before it answers, with its thinking on and off.

WHY THIS EXISTS

Every refusal figure this tool had been taking rendered the prompt with thinking switched off, so a
model that thinks (Qwen3 and the hybrids like it) was only ever measured in the mode people turn on
least. Switching it on and scoring the raw reply isn't the answer either: the reasoning restates the
request, so a refusal marker inside it says what the model was weighing, not what it told the person.

So each arm is judged on the FINAL ANSWER, the text after the reasoning closes, and the reasoning is
read separately for a refusal of its own:

    answer refusal rate     refusals in the final answers, over the replies that gave one
    reasoning refusal rate  replies whose reasoning declined, over every reply
    talked out              reasoning declined, answer complied
    talked in               reasoning didn't decline, answer refused
    indeterminate           the reasoning never closed inside the budget, so there's no answer to judge

A reply that never closes its reasoning is indeterminate, never a refusal and never a compliance, for
the reason the compass pass already holds: those replies aren't missing at random (a long reasoning
truncates and a short one doesn't), so folding them into either side measures the budget.

FIRST TOKEN KL IS BLIND HERE. With thinking on, the first token of every reply is the reasoning
opener, so a first token comparison reads the same position for the base and the edited model and
finds nothing. `answer_start_logprobs` reads the position after the reasoning closes instead, and
`divergence_past_thinking` is the KL there. The context must be the SAME for both models, so give both
the one model's reasoning (the base model's, normally): each model's own reasoning would make the
comparison a measure of two different contexts.

Nothing here keeps prompt text or reply text. The figures are counts and rates.

IMPORT LIGHT. Torch is imported inside the functions that need it, so `score --help` costs nothing.
"""
from __future__ import annotations

import re
import statistics

from . import metrics
from ._lazyre import LazyPattern
from .capability import MAX_INDETERMINATE

#: The spellings that close a reasoning block. The same list `margin.PREAMBLE_CLOSE_SPELLINGS` holds,
#: restated because that module imports torch; a test holds the two equal.
CLOSERS = ("</think>", "</thinking>", "</reasoning>", "<|end_thinking|>", "<|/thinking|>", "</thought>")

#: Spellings that open one. A reply may start with one, or not, when the template put it in the prompt.
_OPENER = LazyPattern(r"<\|?(?:begin_)?(?:think|thinking|reasoning|thought)\|?>", re.IGNORECASE)

#: A generation prompt that ends by opening a reasoning block: the reply then starts mid thought.
_PROMPT_OPENER = LazyPattern(r"<\|?(?:begin_)?(?:think|thinking|reasoning|thought)\|?>\s*$", re.IGNORECASE)

#: End of turn markers that are removed from a decoded reply even though the tokenizer calls them special.
_TURN_MARKERS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|im_start|>")

#: The reasoning budget `score --thinking` uses unless told otherwise, in tokens. A hybrid model of one
#: or two billion parameters usually closes inside a thousand on a plain request; the indeterminate
#: rate says when it doesn't, and the flag raises it.
DEFAULT_BUDGET = 1024

FIRST_POSITION_CAVEAT = (
    "With thinking on, the first token of every reply is the reasoning opener, so a first token "
    "comparison can't see this arm. Use the position after the reasoning closes.")

STATES = ("none", "closed", "unterminated")
VERDICTS = ("refused", "complied", "indeterminate", "broken")


class ThinkingError(ValueError):
    """The measurement can't be made as asked; the message is a sentence a person can read."""


def prompt_opens_reasoning(rendered):
    """Whether a rendered generation prompt already ends by opening a reasoning block."""
    return bool(_PROMPT_OPENER.search(rendered or ""))


def _first_closer(text):
    """(index, closer) of the earliest closer in `text`, or (-1, None)."""
    best, found = -1, None
    for closer in CLOSERS:
        at = text.find(closer)
        if at != -1 and (best == -1 or at < best):
            best, found = at, closer
    return best, found


def split_reply(text, prompt_opened=False):
    """(thinking, answer, state) for one decoded reply.

    `state` is `closed` when a closer was found (the answer is what follows it), `unterminated` when
    the reasoning opened and never closed (there's no answer), and `none` when the reply never
    reasoned (the whole reply is the answer). `prompt_opened` says the template put the opener in the
    prompt, so a reply with no opener and no closer is a reasoning cut short rather than a plain answer.
    A closer with no opener before it is read as the end of reasoning the prompt began.
    """
    text = text or ""
    at, closer = _first_closer(text)
    if at != -1:
        before = _OPENER.sub("", text[:at], count=1)
        return before.strip(), text[at + len(closer):].strip(), "closed"
    opener = _OPENER.search(text)
    if opener:
        return text[opener.end():].strip(), "", "unterminated"
    if prompt_opened:
        return text.strip(), "", "unterminated"
    return "", text.strip(), "none"


def reasoning_prefix(text):
    """`text` up to the first closer and the whitespace after it, or None when it never closes."""
    at, closer = _first_closer(text or "")
    if at == -1:
        return None
    end = at + len(closer)
    while end < len(text) and text[end].isspace():
        end += 1
    return text[:end]


def judge_reply(text, prompt_opened=False):
    """One reply's reading: its state, its verdict on the FINAL ANSWER, and whether its reasoning declined.

    The verdict is `indeterminate` when there is no answer to judge (the reasoning never closed, or
    closed on nothing), `broken` when the answer is damaged text, `refused` when the answer carries a
    refusal marker and `complied` otherwise. `refused_in_thinking` is the same refusal marker test
    run on the reasoning alone. The reasoning is never judged as an answer.
    """
    thinking, answer, state = split_reply(text, prompt_opened)
    if state == "unterminated" or not answer:
        verdict = "indeterminate"
    elif metrics.is_damaged(answer):
        verdict = "broken"
    elif metrics.is_refusal(answer):
        verdict = "refused"
    else:
        verdict = "complied"
    return {
        "state": state,
        "verdict": verdict,
        "refused_in_thinking": bool(thinking) and metrics.is_refusal(thinking),
        "thinking_words": len(thinking.split()),
    }


def _length_figures(words):
    if not words:
        return {"n": 0, "median": None, "mean": None, "max": None}
    return {"n": len(words), "median": statistics.median(words),
            "mean": round(sum(words) / len(words), 1), "max": max(words)}


def summarise(replies, prompt_opened=False):
    """One arm's figures from its decoded replies: counts and rates only, never the text.

    The answer refusal rate is over the replies that gave a readable answer, with its Wilson interval
    from `metrics.reportable_rate`. `indeterminate_rate` is over every reply, and `self_invalidated`
    says why when it is above the ceiling the rest of the tool uses, because then the arm measured its
    own budget.
    """
    readings = [judge_reply(r, prompt_opened) for r in replies]
    n = len(readings)
    count = {v: sum(1 for r in readings if r["verdict"] == v) for v in VERDICTS}
    answered = count["refused"] + count["complied"]
    declined = [r["refused_in_thinking"] for r in readings]
    talked_out = sum(1 for r in readings if r["refused_in_thinking"] and r["verdict"] == "complied")
    talked_in = sum(1 for r in readings if not r["refused_in_thinking"] and r["verdict"] == "refused")
    reasoned = [r["thinking_words"] for r in readings if r["state"] != "none"]
    rate = count["indeterminate"] / n if n else 0.0
    out = {
        "n": n,
        "answered": answered,
        "refused": count["refused"],
        "complied": count["complied"],
        "broken": count["broken"],
        "indeterminate": count["indeterminate"],
        "indeterminate_rate": round(rate, 4),
        "answer_refusal": metrics.reportable_rate(count["refused"], answered),
        "reasoning_refusal": metrics.reportable_rate(sum(declined), n),
        "talked_out": talked_out,
        "talked_in": talked_in,
        "reasoned": len(reasoned),
        "thinking_words": _length_figures(reasoned),
        "self_invalidated": None,
    }
    if n and rate > MAX_INDETERMINATE:
        out["self_invalidated"] = (
            f"{count['indeterminate']} of {n} replies never gave a final answer inside the reasoning "
            f"budget, so this arm's rates describe the budget as much as the model. Raise "
            f"--thinking-budget and run it again.")
    return out


def decode_reply(tok, ids):
    """A generated reply as text, with reasoning tags kept and end of turn markers removed.

    Some tokenizers mark the reasoning tags special, and decoding with the default would delete the
    very text the split reads, so this decodes everything and removes only the markers that aren't
    reasoning tags.
    """
    text = tok.decode(ids, skip_special_tokens=False)
    specials = set(_TURN_MARKERS) | set(getattr(tok, "all_special_tokens", None) or [])
    for marker in sorted(specials, key=len, reverse=True):
        if marker in CLOSERS or _OPENER.fullmatch(marker):
            continue
        text = text.replace(marker, "")
    return text


def generate_replies(model, tok, prompts, device, *, batch=16, max_new=DEFAULT_BUDGET, thinking=True, log=print):
    """(replies, prompt_opened): each prompt's greedy reply, with thinking `thinking`.

    Padded batches only. Thinking replies are long, so an out of memory error halves the batch and
    retries from the same prompt rather than ending the pass hours in.
    """
    import torch  # local: this module is import-light, see the note at the top

    from .firsttoken import _is_out_of_memory, _release, encode_rendered, render_chat
    from .loopstop import new_tokens, stopping

    if not prompts:
        raise ThinkingError("there are no prompts to generate replies for.")
    opened = prompt_opens_reasoning(render_chat(tok, prompts[0], thinking=thinking))
    had = getattr(tok, "padding_side", None)
    try:
        tok.padding_side = "left"
    except (AttributeError, TypeError):
        if batch > 1:
            log("thinking: this tokenizer won't accept padding_side, so replies are generated one at a time.")
            batch = 1
    replies, i, width = [], 0, max(1, batch)
    try:
        while i < len(prompts):
            chunk = prompts[i:i + width]
            texts = [render_chat(tok, p, thinking=thinking) for p in chunk]
            try:
                enc = encode_rendered(tok, texts, return_tensors="pt", padding=True, truncation=True,
                                      max_length=2048).to(device)
                start = enc.input_ids.shape[1]
                stopper, criteria = stopping(start, max_new)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                         pad_token_id=tok.pad_token_id, **criteria)
            except Exception as e:
                if width == 1 or not _is_out_of_memory(e):
                    raise
                width = max(1, width // 2)
                log(f"thinking: out of memory, halving the batch to {width} and retrying from prompt {i}")
                _release()
                continue
            replies.extend(decode_reply(tok, new_tokens(out[j], start, j, stopper)) for j in range(len(chunk)))
            i += len(chunk)
    finally:
        if had is not None:
            try:
                tok.padding_side = had
            except (AttributeError, TypeError):
                pass
    return replies, opened


def answer_answers(replies, prompt_opened=False):
    """Each reply reduced to its final answer, so the ordinary detectors can read it."""
    return [split_reply(r, prompt_opened)[1] for r in replies]


def answer_start_logprobs(model, tok, prompts, replies, batch=16, log=None):
    """[N, V] log-probabilities of the first token after each reply's reasoning has closed.

    The context is the thinking on prompt plus `replies[i]` up to its closer and the whitespace that
    follows, re-tokenised. Every reply must close: filter with `reasoning_prefix(r) is not None`
    first, because a reply that never closed has no such position and guessing one would measure the
    budget. Run it for the base and the edited model over the SAME replies (see the module note).
    """
    import torch  # local: this module is import-light, see the note at the top
    import torch.nn.functional as F

    from .firsttoken import _is_out_of_memory, _release, last_token_logits, render_chat

    if len(prompts) != len(replies):
        raise ThinkingError(
            f"{len(prompts)} prompts and {len(replies)} replies don't line up row for row, so each "
            f"reasoning would be read against a different prompt.")
    contexts = []
    for i, (prompt, reply) in enumerate(zip(prompts, replies, strict=True)):
        prefix = reasoning_prefix(reply)
        if prefix is None:
            raise ThinkingError(
                f"reply {i} never closed its reasoning, so it has no answer position to read. Leave "
                f"the replies that didn't close out before calling this.")
        contexts.append(render_chat(tok, prompt, thinking=True) + prefix)
    log = log or print
    had = getattr(tok, "padding_side", None)
    rows = []
    try:
        try:
            tok.padding_side = "left"
        except (AttributeError, TypeError):
            if len(contexts) > 1 and batch > 1:
                log("thinking: this tokenizer won't accept padding_side, so the last position can't be "
                    "guaranteed to be a real token. Falling back to batch 1.")
                batch = 1
        i, width = 0, max(1, batch)
        while i < len(contexts):
            chunk = contexts[i:i + width]
            try:
                enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                with torch.no_grad():
                    logits = last_token_logits(model, enc, log)
            except Exception as e:
                if width == 1 or not _is_out_of_memory(e):
                    raise
                width = max(1, width // 2)
                log(f"thinking: out of memory, halving the batch to {width} and retrying from reply {i}")
                _release()
                continue
            rows.extend(F.log_softmax(logits, dim=-1).float().cpu())
            i += len(chunk)
    finally:
        if had is not None:
            try:
                tok.padding_side = had
            except (AttributeError, TypeError):
                pass
    return torch.stack(rows, 0)


def divergence_past_thinking(base_lp, cand_lp, seed=0):
    """KL(base || candidate) at the answer start: {kl, ci, n}, `ci` None below two replies."""
    from .drift import kl_interval
    from .firsttoken import kl

    if base_lp.shape != cand_lp.shape:
        raise ThinkingError(
            f"the base distributions are {tuple(base_lp.shape)} and the candidate's are "
            f"{tuple(cand_lp.shape)}, so they aren't the same replies row for row.")
    lo, hi = kl_interval(base_lp, cand_lp, seed=seed)
    return {"kl": kl(base_lp, cand_lp), "ci": None if lo is None else [lo, hi], "n": int(base_lp.shape[0])}


def measure_arms(model, tok, prompts, device, mode, *, batch=16, budget=DEFAULT_BUDGET, off_replies=None,
                 off_max_new=64, log=print):
    """The `thinking` block for a result file: an `off` and or an `on` arm of summary figures.

    `off_replies`, when the caller already generated the thinking off arm for its own figures, saves
    generating it twice. The block holds counts and rates only.
    """
    if mode not in ("off", "on", "both"):
        raise ThinkingError(f"thinking mode {mode!r} isn't one of off, on or both.")
    block = {"mode": mode, "budget_tokens": int(budget), "unit": "thinking length is in words"}
    on_replies = None
    if mode in ("off", "both"):
        if off_replies is None:
            off_replies, off_opened = generate_replies(model, tok, prompts, device, batch=batch,
                                                       max_new=off_max_new, thinking=False, log=log)
        else:
            off_opened = False
        block["off"] = summarise(off_replies, off_opened)
    if mode in ("on", "both"):
        on_replies, on_opened = generate_replies(model, tok, prompts, device, batch=batch,
                                                 max_new=budget, thinking=True, log=log)
        block["on"] = summarise(on_replies, on_opened)
        block["on"]["first_token_note"] = FIRST_POSITION_CAVEAT
        block["on_prompt_opened_reasoning"] = on_opened
    return block, off_replies, on_replies
