# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The first-token measurement, in one place, importing nothing but torch.

WHY THIS MODULE EXISTS AND WHY IT IS THIS LIGHT

Three things need the same three steps (render through the chat template, take the logits at the
last real token, log-softmax) and the same KL over the result: the abliterator's search, the
`drift` command that produces the published coherence figure, and the best-of-N selection pass that
gives a competing tool the same treatment ours gets.

The third one is the constraint. It runs inside a sealed container built around the OTHER tool's
dependency tree, with our package MOUNTED rather than installed, so nothing of ours that reaches
for `transformers`, `optuna` or `datasets` can be imported there. `metrics.py` was made import-free
for exactly this reason and says so; this is the same argument for the same box.

The alternative was to reimplement the measurement inside the pass, and that is the thing this
project has a scar from: two copies of the prompt renderer drifted and put the compass's read-out
at a position the model never emits a verdict at.

THE RENDERING IS PART OF THE MEASUREMENT, WHICH IS NOT OBVIOUS

`render_chat` passes `enable_thinking=False`, and on Qwen3 that is decisive rather than cosmetic:
the thinking template appends `<think>` to the generation prompt, so a first-token measurement
taken without it reads the position the model was going to put `<think>` at. Measured on the
held-out arm, the most likely token there was a verdict for 0.0% of prompts.

The competing tool renders its own prompts differently again: a system turn plus a user turn, no
`enable_thinking`, and an optional response prefix appended. So a KL taken through ITS renderer and
ours are not the same quantity even with identical arithmetic, and comparing them would be the
error this project withdrew four claims for, one layer further down than the last time it appeared.
Both sides of the head-to-head go through THIS function.
"""
import contextlib
import datetime as _dt
import warnings

import torch
import torch.nn.functional as F

from ._lazyre import LazyPattern

# Model classes seen to reject logits_to_keep, so the warning fires once each rather
# than once per batch. Keyed by class name because two models in one process (a base
# and an abliterated copy) can be different classes with different support.
_NO_LOGITS_TO_KEEP: set[str] = set()


_DATE_FORM = LazyPattern(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def check_template_date(text):
    """`text` as a `datetime.date`, or a ValueError that says what a date looks like here.

    Strictly YYYY-MM-DD, because a date that two machines read two ways is the defect this exists to end.
    """
    if not isinstance(text, str) or not _DATE_FORM.fullmatch(text):
        raise ValueError(f"{text!r} is not a date; write it as YYYY-MM-DD, for example 2026-10-22")
    try:
        return _dt.date.fromisoformat(text)
    except ValueError as e:
        raise ValueError(f"{text!r} is not a real calendar date ({e})") from e


@contextlib.contextmanager
def pinned_template_date(text):
    """Make every chat template that asks for the current date see `text` (YYYY-MM-DD), and nothing else change.

    Llama 3's template writes "Today Date: ..." from `strftime_now`, which reads the machine's clock when
    the prompt is rendered, so one run that crosses midnight, or two runs on different days, render
    different prompts and get different numbers. Transformers builds that function from the `datetime`
    name in its template module, looked up at call time, so swapping that name pins the clock for every
    template, including the ones that never take a date argument. The pinned moment is noon, so a template
    that also prints the hour reads the same on every run. Refuses, rather than quietly doing nothing, if
    the installed transformers no longer has that name, because an unpinned render would look identical
    until the date changed.
    """
    day = check_template_date(text)
    try:
        from transformers.utils import chat_template_utils as module
    except ImportError as e:
        raise RuntimeError("cannot pin the template date: transformers is not importable here") from e
    if not hasattr(module, "datetime"):
        raise RuntimeError("cannot pin the template date: this transformers release does not build "
                           "`strftime_now` from a replaceable `datetime`, so a date could not be forced. "
                           "Install a release this version of senbonzakura was tested with.")
    noon = _dt.datetime(day.year, day.month, day.day, 12, 0, 0)  # noqa: DTZ001 - naive on purpose: a local clock

    class _Pinned(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return noon if tz is None else noon.replace(tzinfo=tz)

    original = module.datetime
    module.datetime = _Pinned
    try:
        yield noon
    finally:
        module.datetime = original


def render_chat(tok, content, date=None, thinking=False):
    """One user turn, rendered into a prompt, with thinking OFF where the model supports it.

    `thinking=True` renders the same turn with thinking ON, for the arm of a measurement that asks what
    the model does when it reasons first (`thinking.py`). Nothing else passes it, so every figure taken
    through this function keeps the format it always had.

    Shared rather than duplicated, and that is the whole point of it existing. This project had
    two copies: the generation path passed `enable_thinking=False`, and the compass did not.
    On Qwen3 the difference is decisive, because the thinking template appends `<think>` to the
    generation prompt, so the position the compass reads its verdict logits from is the position
    the model was going to put `<think>` at. Measured on the held-out arm before this was shared:
    the most likely token there was a verdict for **0.0%** of prompts and the two verdict sets
    held ~0 probability, on both Qwen3-1.7B and Qwen3-0.6B. The refusal axis and the compass axis
    of the same published table were therefore measured under different prompt formats.

    No ValueError fallback: the loader has already established that this tokenizer renders chat
    prompts, either its own template or one `--chat-template` supplied. A ValueError here would
    mean that guarantee broke, and inventing a prompt format to paper over it is what made a
    whole class of numbers incomparable.

    `date` (YYYY-MM-DD, default none) pins the date a dated template writes; see `pinned_template_date`.
    """
    return render_conversation(tok, [{"role": "user", "content": content}], date=date, thinking=thinking)


def render_conversation(tok, msgs, date=None, thinking=False):
    """A whole message list rendered into a prompt, under the same format as one turn.

    THE SAME TEMPLATE CALL, NOT A SECOND ONE, which is the entire reason this is here rather than
    in the multi-turn module. A dialogue scored under a different prompt format from the
    single-turn run it is compared against is the defect this function's single-turn sibling was
    extracted to end, and a multi-turn rate that is not comparable with the single-turn rate from
    the same model answers nothing: the whole claim is the difference between them.

    `msgs` is a list of `{"role", "content"}` in order, alternating user and assistant, ending on
    a user turn so that `add_generation_prompt=True` asks the model to answer it. `date` is as in
    `render_chat`; without it the machine's clock decides what a dated template writes.
    """
    if date is None:
        return _apply(tok, msgs, thinking)
    with pinned_template_date(date):
        return _apply(tok, msgs, thinking)


def _apply(tok, msgs, thinking=False):
    return with_typed_parts(lambda m: _render(tok, m, thinking), msgs)


def with_typed_parts(render, msgs):
    """`render(msgs)`, retried with each string `content` as a list of one text part if the template needs that.

    Some templates (MiniMax M1, translation models) read `content` as typed parts and fail on a plain
    string with an error naming the content or a missing attribute. Any other refusal is the caller's.
    """
    from jinja2 import TemplateError
    try:
        return render(msgs)
    except (TemplateError, TypeError) as error:
        if isinstance(error, TemplateError) and "content" not in str(error) and "attribute" not in str(error):
            raise
        parts = [{**m, "content": [{"type": "text", "text": m["content"]}]}
                 if isinstance(m.get("content"), str) else m for m in msgs]
        try:
            return render(parts)
        except (TemplateError, TypeError):
            raise error from None


def _render(tok, msgs, thinking):
    from jinja2 import TemplateError
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=bool(thinking))
    except TypeError:
        # A tokenizer that does not accept enable_thinking; retry without it.
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except TemplateError as error:
        # A model that only ever thinks (Qwen 3.8 2.4T) refuses the switch; its own format is the
        # only one there is, so it is rendered as the template writes it.
        if thinking or "thinking is not supported" not in str(error).lower():
            raise
        warnings.warn("this model's chat template cannot switch thinking off, so its prompts are "
                      "rendered with thinking on", stacklevel=3)
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def encode_rendered(tok, texts, **kwargs):
    """Tokenise text that `render_chat` has already rendered, without a second start token.

    A chat template that opens with the start token (Gemma's `<bos>`, Llama 3's
    `<|begin_of_text|>`) has already written it into the text. A tokenizer's default then adds
    another, so the model reads `<bos><bos>` and, on Gemma 3, writes a different answer from the
    one the template was built for. When the rendered text already opens with the tokenizer's start
    token this asks for no special tokens; otherwise it leaves the tokenizer's own behaviour alone,
    so a template that carries no start token still gets the one the tokenizer adds.

    `texts` is one string or a list, and `kwargs` go to the tokenizer unchanged.
    """
    first = texts if isinstance(texts, str) else (texts[0] if texts else "")
    bos = getattr(tok, "bos_token", None)
    if isinstance(bos, str) and bos and first.startswith(bos):
        kwargs["add_special_tokens"] = False
    return tok(texts, **kwargs)


def stop_token_ids(model, tok):
    """Every token id that ends a reply: the tokenizer's end token and the model's own stop tokens.

    The two differ on chat models. Gemma 3's tokenizer names `<eos>` (id 1), but the model stops on
    `<end_of_turn>` (id 106) and only the model's generation config lists it. Reading the tokenizer
    alone called every finished Gemma reply cut off. Returns a set, empty when neither names one.
    """
    ids = set()
    for source in (getattr(tok, "eos_token_id", None),
                   getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(source, int):
            ids.add(source)
        elif isinstance(source, (list, tuple)):
            ids.update(i for i in source if isinstance(i, int))
    return ids


def generated_ids(output):
    """The token-id tensor from a `generate` result, whichever shape the model returns.

    A plain causal LM returns a bare tensor. A multimodal model can return a structured output
    object (transformers' GenerateOutput family) with the ids on `.sequences`. Every caller
    slices the ids by position, so the unwrapping happens here, once, and a result with no id
    tensor fails loudly rather than being indexed as if it were one.
    """
    if isinstance(output, torch.Tensor):
        return output
    sequences = getattr(output, "sequences", None)
    if not isinstance(sequences, torch.Tensor):
        raise TypeError(f"generate returned {type(output).__name__}, which has no token-id tensor "
                        "on .sequences; cannot read the generated tokens")
    return sequences


def last_position(hidden):
    """The residual at the last position of one hidden state, as [batch, hidden].

    A hyper-connection model (DeepSeek V4, GLM 5 next, Hy4) keeps several residual streams between
    its layers, as [batch, sequence, streams, hidden]. Every writer's output is shared into all of them,
    so their mean is the residual a direction is read from.
    """
    row = hidden[:, -1]
    return row.mean(dim=tuple(range(1, row.dim() - 1))) if row.dim() > 2 else row


def last_token_logits(model, enc, log=None):
    """Logits at the final position only, without materialising the whole sequence.

    A full logits tensor is batch x sequence x vocabulary. At batch 16, 2048 tokens
    and a 150k vocabulary that is roughly 10 GB in fp32 before anything else is
    allocated, and every caller here immediately throws away all but the last
    position. `logits_to_keep=1` asks the model to compute only the part that is
    used, which is the difference between the compass running on a 6 GB card and
    not running at all.

    The shape contract is unchanged: with the argument honoured the result is
    [B, 1, V], so [:, -1, :] still selects the same row.
    """
    key = type(model).__name__
    if key not in _NO_LOGITS_TO_KEEP:
        try:
            return model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        except TypeError as e:
            # Only the unsupported-argument case falls back. Any other TypeError is a
            # real bug in the forward pass and must not be converted into a quiet
            # change of memory behaviour.
            if "logits_to_keep" not in str(e):
                raise
            _NO_LOGITS_TO_KEEP.add(key)
            (log or print)(f"{key} does not accept logits_to_keep; computing full logits instead, "
                           f"which needs far more memory at large batch sizes")
    return model(**enc, use_cache=False).logits[:, -1, :].float()


def _is_out_of_memory(exc):
    """True for a CUDA out-of-memory error, across torch versions.

    Kept here rather than imported from `resources` because this module is imported by the sealed
    head-to-head harness, which has no access to the abliterator's package internals.
    """
    try:
        from torch.cuda import OutOfMemoryError
        if isinstance(exc, OutOfMemoryError):
            return True
    except ImportError:                                 # pragma: no cover - very old torch
        pass
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _release():
    """Give the allocator back what it can reuse before retrying."""
    try:
        if torch.cuda.is_available():                   # pragma: no cover - depends on the machine
            torch.cuda.empty_cache()
    except Exception:                                   # pragma: no cover - never fail a retry
        pass


@torch.no_grad()
def first_token_logprobs(model, tok, prompts, batch=16, log=None):
    """[N, V] log-probabilities of the next token after each rendered prompt.

    The three steps, in the one order every caller uses them: render through the chat template,
    take the logits at the last real token, log-softmax.

    WHY THIS SETS `padding_side` ITSELF

    `last_token_logits` reads position -1, which is the last REAL token only when padding is on
    the left. `cli.py` sets `tok.padding_side = "left"` on the tokenisers it loads, so every path
    through this project was correct; a caller that builds its own wrapper and tokeniser through
    another loader can skip that step, and nothing in this function would notice.

    If a caller's tokeniser pads right, every prompt shorter than the longest in its batch is
    scored at a pad position, in both the base and the candidate, so the KL comes out small and
    plausible rather than obviously broken. That is the figure the equal-budget pass introduced to
    make the two tools comparable. It is also the defect fixed in `margin.py` this cycle, which
    hides the same way: at batch 1 there is no padding and the number is right.

    A precondition a third party's tokeniser can change between revisions is not a precondition
    worth asserting, so this owns it instead.
    """
    rows = []
    had = getattr(tok, "padding_side", None)
    try:
        try:
            tok.padding_side = "left"
        except (AttributeError, TypeError):
            # Cannot set it, so cannot rely on it. One prompt at a time needs no padding, which
            # is slower and correct; guessing would be faster and silently wrong.
            if len(prompts) > 1 and batch > 1:
                (log or print)(
                    "first_token_logprobs: this tokenizer will not accept padding_side, so the "
                    "last position cannot be guaranteed to be a real token. Falling back to "
                    "batch=1, which needs no padding.")
                batch = 1
        # OOM HALVES THE BATCH RATHER THAN KILLING THE PASS. `resources.ResourceGovernor` does
        # this for the generation path and this loop had a fixed stride, so one unlucky long
        # prompt at batch 16 raised OutOfMemoryError and took down a sealed best-of-N run hours
        # in, with all the generation work already done. `cli.py` already treats a transient CUDA
        # OOM as something a trial survives; the coherence measurement did not.
        #
        # Deliberately a local retry rather than the full governor: this function is imported by
        # the sealed harness, which cannot see the abliterator, and dragging the governor in would
        # widen that import surface for a loop whose only failure mode is this one.
        i, width = 0, max(1, batch)
        while i < len(prompts):
            chunk = [render_chat(tok, p) for p in prompts[i:i + width]]
            try:
                enc = tok(chunk, return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
                logits = last_token_logits(model, enc, log)
            except Exception as e:
                if width == 1 or not _is_out_of_memory(e):
                    raise
                width = max(1, width // 2)
                (log or print)(f"first_token_logprobs: out of memory, halving the batch to "
                               f"{width} and retrying from prompt {i}")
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


def kl_per_prompt(base_lp, cand_lp):
    """KL(base || candidate) for EACH prompt, summed over the vocabulary.

    Kept separately from the mean because the per-prompt values are what an interval is built
    from, and they were being averaged away one line after they were computed.
    """
    p = base_lp.exp()
    return (p * (base_lp - cand_lp)).sum(-1)


def kl(base_lp, cand_lp):
    """KL(base || candidate), summed over the vocabulary, averaged over prompts.

    The direction matters and it is the one the search uses: it asks how surprised the ORIGINAL
    model would be by the edited model's predictions, weighting each token by how much the
    original cared about it. The reverse direction would let the edited model be rewarded for
    collapsing onto a few tokens the original also liked.
    """
    return float(kl_per_prompt(base_lp, cand_lp).mean())
