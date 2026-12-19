# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Which blocks of a model carry a behaviour, measured by taking each one's contribution away.

THE QUANTITY. Take the UNEDITED model. For one block, remove from that block's write to the
residual stream the part that lies along a fixed direction `d`, at every token position, and let
every later block run freely. The effect of the block is how far the behaviour readout falls on
prompts that show the behaviour, minus how far it falls on prompts that don't (so damage from
tampering with a block is not mistaken for the behaviour). The same is done to every block at once,
which gives the total `T`, and to growing prefixes and suffixes of blocks.

THE DISTINCTION THIS MODULE EXISTS TO KEEP. Where the abliteration tool WROTE is a record of its own
choices and is not evidence of where the behaviour lived. Nothing here reads the edit's footprint:
no import from the abliterator, no layer profile, no search result. `tests/test_attribution_firewall.py`
fails if that changes. The direction `d` is the vehicle of the intervention; the readout is the
behaviour. They are different objects and a result is stated about the readout.

A NEGATIVE ANSWER IS AN ANSWER. `classify` returns one of seven statuses and the per block numbers
only travel inside one. `tint_allowed` is computed in exactly one place, `tint_allowed`, and is true
only for `localised` with a predictive check that held up. `direction_inert` (the direction cannot
see the behaviour) is deliberately not `diffuse` (the behaviour is spread out): conflating them
would let a decoy or a many dimensional behaviour read as a humble "spread out".

WHAT IT DOES NOT CLAIM. It does not claim the behaviour is one dimensional (it is relative to `d`).
It does not claim sufficiency (a block that is needed is not thereby a block that is enough). It
cannot see redundant circuits through single block ablation, and says `redundant` when the sum of
the single effects falls well short of the total. It is whole decoder blocks only.

THE DECISION CONVENTIONS are in `Conventions`, are declared before any result and are recorded in the
artefact. They are conventions and not measured thresholds, and the output says so.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, dataclass

from . import blockmap as BM

INSTRUMENT = "block-attribution"
INSTRUMENT_VERSION = "1"
ESTIMATOR = "ablate-direction-from-block-write"
UNITS = "readout units; share of the total effect where stated"

LOCALISED, DIFFUSE, REDUNDANT = "localised", "diffuse", "redundant"
ABSENT, DIRECTION_INERT, READOUT_INVALID, UNRESOLVED = (
    "absent", "direction_inert", "readout_invalid", "unresolved")
STATUSES = (ABSENT, READOUT_INVALID, UNRESOLVED, DIRECTION_INERT, REDUNDANT, DIFFUSE, LOCALISED)

#: What this instrument does not do, written into every artefact so a reader meets it.
LIMITS = (
    (
        "Whole decoder blocks only. Sub-block attribution (attention against MLP against convolution) "
        "is deferred, because the normalisation between a sub-layer and the residual stream makes it "
        "easy to measure the wrong thing."
    ),
    (
        "Relative to one extracted direction. A behaviour that runs through other directions reports "
        "direction_inert, which says nothing about whether it is localised."
    ),
    "A block that is needed is not thereby a block that is enough.",
    (
        "A first token readout can end up measuring whether the model opens with a compliance "
        "opener. It then predicts refusal well because refusal is mostly not complying, which is "
        "detecting the absence of compliance and a weaker claim than detecting refusal. Whether "
        "that happened on this run is in controls.readout_agreement_detail (the share of fit "
        "refusals the refusal set covers, and the openers that fall in neither set)."
    ),
    "Single block ablation cannot identify blocks that back one another up; redundant says so.",
    (
        "The readout is a first token proxy for the behaviour, validated against generation on a "
        "separate partition; it is not generation."
    ),
    (
        "One model, one precision, one prompt format. Artefacts that differ in any of these are not "
        "comparable."
    ),
    (
        "The planted test models switch off block to block dependence on purpose, and real models "
        "have it. This instrument measures the TOTAL effect of removing the direction from a "
        "block's write, indirect routes through later blocks included, so a block can score high "
        "because later blocks read what it wrote, not because it holds the behaviour itself."
    ),
    (
        "direction_inert depends on the null being sound. It is returned when the total effect "
        "does not clear what shuffled label and random directions do, so a null that is too "
        "strong or too weak moves that verdict, and it is the status hardest to verify by eye."
    ),
    "No measurement above 3B parameters stands for this project.",
)


class AttributionError(ValueError):
    """The measurement cannot be taken as asked, for a reason stated in the message."""


@dataclass(frozen=True)
class Conventions:
    """Declared before any result. Conventions, not measured thresholds."""

    min_prompts: int = 30            # metrics.MIN_REPORTABLE_N: below this a rate is not reported
    absent_auc_floor: float = 0.6    # lower end of the baseline AUC interval must clear this
    readout_agreement_floor: float = 0.75
    redundant_ratio_ceiling: float = 0.6   # sum of single effects over total, upper interval end
    effective_blocks_fraction: float = 0.5  # localised needs n_eff at most this share of blocks
    reliability_floor: float = 0.5   # median Jaccard of the exceeding set across random halves
    null_quantile: float = 0.95
    resamples: int = 1000
    shuffled_label_replicates: int = 20
    random_direction_replicates: int = 20
    random_direction_pcs: int = 8
    split_half_repeats: int = 200
    alpha: float = 0.05
    # Stop measuring the replicates' single blocks once no real block can clear the threshold
    # whatever the rest return. Exact: the status and every block figure are what the full run gives.
    null_early_stop: bool = True
    # SEQUENTIAL LUCK CHECKS. Run a small number of null replicates first and extend towards the
    # full count only while the verdict is not yet decided. False is the exhaustive design, which
    # always runs every replicate. When on, the first round measures `luck_start` shuffled label and
    # `luck_start` random direction replicates, then adds `luck_step` of each per round up to the
    # full `shuffled_label_replicates` and `random_direction_replicates`. The stop is conservative:
    # it only fires when the remaining replicates provably cannot change the verdict.
    sequential_luck: bool = False
    luck_start: int = 6
    luck_step: int = 2
    # SEQUENTIAL PROMPTS. Read prompts in fixed chunks in a fixed order and stop once the error bar
    # reaches the target precision, or the verdict is decided beyond it, never before a documented
    # minimum. False reads every prompt. The full cap stays `--n-measure`.
    sequential_prompts: bool = False
    prompt_chunk: int = 50
    prompt_min_share: float = 0.25
    precision_target: float = 0.5


DEFAULT = Conventions()


# ----------------------------------------------------------------------------- the intervention

def unwrap(out):
    import torch  # local: this module is import-light so `--help` does not pay for torch
    if isinstance(out, tuple):
        out = out[0] if out else None
    if not isinstance(out, torch.Tensor):
        raise AttributionError(
            f"a decoder block returned {type(out).__name__} rather than a tensor or a tuple "
            f"starting with one, so its write to the residual stream cannot be read. This "
            f"architecture has not been met; the run stops rather than guess.")
    return out


@contextlib.contextmanager
def ablating(layers, direction, blocks, *, passes=None):
    """Remove `direction` from the write of each block in `blocks`, at every position.

    A block's write is what it adds: its output minus its input. Hooking the whole block rather
    than a sub-module is deliberate, because a norm applied after the sub-layer (the Gemma
    arrangement) sits between the weights and the stream and would hide the write from a hook on
    the weights. Blocks outside the list are untouched, so an empty list is the unedited model.

    `passes`, when given, maps a block index to the pass indices (zero based) whose write is removed.
    A weight shared (looped) block runs more than once per token, and this is what lets a reading
    distinguish "layer k, pass 1" from "layer k, pass 2": only the passes named are ablated. When
    None every pass of a block is ablated, which is the weight edit's own behaviour, since an edit to
    a looped layer acts on every pass. A block that runs once is unaffected by the distinction.

    Multi stream (mHC) residuals carry an extra stream axis of size S between the token axis and the
    hidden axis. The direction is projected out of every stream, so it is removed from every linear
    read of the residual (pre weighted combinations, the mixing matrix and the final mean), which
    are all linear combinations of the streams. Single stream blocks are unaffected.
    """
    import torch  # local: this module is import-light so `--help` does not pay for torch
    blocks = tuple(blocks)
    n = len(layers)
    bad = [k for k in blocks if not 0 <= k < n]
    if bad:
        raise AttributionError(f"block(s) {bad} do not exist: this model has blocks 0 to {n - 1}.")
    wanted = {int(k): {int(p) for p in passes[k]} for k in passes} if passes is not None else None
    handles = []
    if blocks:
        d = direction.detach().float()
        norm = float(d.norm())
        if not math.isfinite(norm) or norm <= 0.0:
            raise AttributionError(
                f"the direction has norm {norm}, so it points nowhere and nothing can be removed "
                f"along it.")
        d = d / norm

        def make(k):
            seen = [0]
            def hook(_module, args, kwargs, out):
                this_pass = seen[0]
                seen[0] += 1
                if wanted is not None and this_pass not in wanted.get(k, ()):
                    return out
                before = args[0] if args else kwargs.get("hidden_states")
                if not isinstance(before, torch.Tensor):
                    raise AttributionError(
                        "could not find the hidden states a decoder block was given, so its write "
                        "cannot be separated from its input.")
                after = unwrap(out)
                d_dim = int(d.numel())

                def _stream_space(t, target_S):
                    # Convert a residual tensor to (..., target_S, d_dim) stream space.
                    if (isinstance(t, torch.Tensor) and t.dim() >= 4 and t.shape[-1] == d_dim
                            and t.shape[-2] >= 2):
                        cur = t
                        cur_S = int(t.shape[-2])
                    elif (isinstance(t, torch.Tensor) and t.shape[-1] % d_dim == 0
                          and t.shape[-1] // d_dim > 1):
                        cur = t.unflatten(-1, (t.shape[-1] // d_dim, d_dim))
                        cur_S = int(t.shape[-1] // d_dim)
                    else:
                        cur = t.unsqueeze(-2)
                        cur_S = 1
                    if cur_S != target_S:
                        if cur_S != 1:
                            cur = cur.mean(dim=-2, keepdim=True)
                            cur_S = 1
                        if target_S != 1:
                            cur = cur.expand(*cur.shape[:-2], target_S, d_dim)
                    return cur

                # Stream count of `after`.
                if (after.dim() >= 4 and after.shape[-1] == d_dim and after.shape[-2] >= 2):
                    S_out = int(after.shape[-2])
                    after_is_visible = True
                    after_is_flat = False
                elif (after.shape[-1] % d_dim == 0 and after.shape[-1] // d_dim > 1):
                    S_out = int(after.shape[-1] // d_dim)
                    after_is_visible = False
                    after_is_flat = True
                else:
                    S_out = 1
                    after_is_visible = False
                    after_is_flat = False

                after_s = _stream_space(after, S_out)
                before_s = _stream_space(before, S_out)
                write = (after_s - before_s).float()
                kept_s = after_s.float() - (write @ d.to(after.device)).unsqueeze(-1) * d.to(after.device)
                kept_s = kept_s.to(after.dtype)
                if after_is_visible:
                    kept = kept_s
                elif after_is_flat:
                    kept = kept_s.flatten(-2)
                else:
                    kept = kept_s.squeeze(-2)
                return (kept, *out[1:]) if isinstance(out, tuple) else kept
            return hook
        handles.extend(layers[k].register_forward_hook(make(k), with_kwargs=True) for k in blocks)
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


# ------------------------------------------------------------------------------ the statistics

def auc(positive, negative):
    """P(a positive outranks a negative), ties counting a half, from tie averaged ranks."""
    import torch  # local: this module is import-light so `--help` does not pay for torch
    pos = torch.as_tensor(positive, dtype=torch.float64).flatten()
    neg = torch.as_tensor(negative, dtype=torch.float64).flatten()
    if pos.numel() == 0 or neg.numel() == 0:
        raise AttributionError("an AUC needs at least one value on each side.")
    x = torch.cat([pos, neg])
    _, inverse, counts = torch.unique(x, return_inverse=True, return_counts=True)
    last = torch.cumsum(counts, 0).to(torch.float64)
    ranks = (last - (counts.to(torch.float64) - 1) / 2)[inverse]
    n, m = pos.numel(), neg.numel()
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * m))


@dataclass(frozen=True)
class Arm:
    """Prompts on one side of a contrast, with the request each one came from.

    Template variants of one request share a group and are resampled together, because treating
    them as independent inflates the effective sample (seven to one in the shipped track) and makes
    every interval too narrow.
    """

    prompts: tuple
    groups: tuple

    def __post_init__(self):
        if len(self.prompts) != len(self.groups):
            raise AttributionError(
                f"{len(self.prompts)} prompts but {len(self.groups)} group labels; every prompt "
                f"needs the request it came from.")


def arm(prompts, groups=None):
    prompts = tuple(prompts)
    return Arm(prompts, tuple(range(len(prompts))) if groups is None else tuple(groups))


def _group_index(groups):
    import torch  # local: this module is import-light so `--help` does not pay for torch
    order = {}
    for g in groups:
        order.setdefault(g, len(order))
    return torch.tensor([order[g] for g in groups]), len(order)


def _resample_weights(groups, draws, gen):
    """Per prompt multiplicities `[draws, n]` for resampling whole groups with replacement."""
    import torch  # local: this module is import-light so `--help` does not pay for torch
    index, n_groups = _group_index(groups)
    picks = torch.randint(n_groups, (draws, n_groups), generator=gen)
    counts = torch.zeros(draws, n_groups, dtype=torch.float64).scatter_add_(
        1, picks, torch.ones(draws, n_groups, dtype=torch.float64))
    return counts[:, index]


def bootstrap_effects(drop_h, drop_l, groups_h, groups_l, draws, gen):
    """Point effects `[C]` and resampled effects `[draws, C]` of mean(drop_h) - mean(drop_l)."""
    point = drop_h.mean(1) - drop_l.mean(1)
    wh = _resample_weights(groups_h, draws, gen)
    wl = _resample_weights(groups_l, draws, gen)
    boot = ((wh @ drop_h.T) / wh.sum(1, keepdim=True)
            - (wl @ drop_l.T) / wl.sum(1, keepdim=True))
    return point, boot


def interval(values, alpha):
    import torch  # local: this module is import-light so `--help` does not pay for torch
    lo, hi = torch.quantile(values, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=values.dtype),
                            dim=0)
    return lo, hi


def effective_blocks(effects):
    """The number of blocks that would carry the same effect if it were shared equally.

    1 over the sum of squared shares, over the positive effects. A single block carrying
    everything gives 1; twelve equal blocks give 12. A negative effect is noise or a block that
    works against the behaviour and is not counted as carrying any.
    """
    positive = effects.clamp(min=0)
    total = float(positive.sum())
    if total <= 0.0:
        return float(len(effects))
    shares = positive / total
    return float(1.0 / (shares * shares).sum())


def effective_blocks_interval(boot_singles, alpha):
    """The `alpha` interval of `effective_blocks`, from the bootstrap draws of the single block effects.

    `boot_singles` is `[draws, blocks]`, the same resampled effects the per block intervals come
    from, so this measures the prompt sampling uncertainty of the arm as it was read. The same
    formula as `effective_blocks`, applied to every draw; a draw with no positive effect counts every
    block, as the point estimate does.
    """
    import torch  # local: this module is import-light so `--help` does not pay for torch
    positive = boot_singles.clamp(min=0)
    total = positive.sum(1)
    shares = positive / total.clamp(min=1e-300).unsqueeze(1)
    per_draw = torch.where(total > 0.0, 1.0 / (shares * shares).sum(1),
                           torch.full_like(total, float(boot_singles.shape[1])))
    lo, hi = interval(per_draw, alpha)
    return float(lo), float(hi)


# ------------------------------------------------------------------------------- the direction

def fit_direction(fit_h, fit_l, search_h, search_l):
    """The mean difference direction at the position where it separates held-out prompts best.

    `fit_*` and `search_*` are `[positions, n, width]`. Fitted on one partition and scored on
    another, so the position is chosen by held-out AUC and not by the raw length of the difference,
    which grows with depth and always picks the last position. Returns the unit direction, the
    chosen position and the held-out AUC at every position.
    """
    if fit_h.shape[0] != search_h.shape[0]:
        raise AttributionError("the fit and search residuals disagree about how many positions "
                               "there are, so they were not taken from the same model.")
    aucs, dirs = [], []
    for p in range(fit_h.shape[0]):
        diff = fit_h[p].double().mean(0) - fit_l[p].double().mean(0)
        norm = float(diff.norm())
        if not math.isfinite(norm) or norm <= 0.0:
            aucs.append(0.5)
            dirs.append(None)
            continue
        unit = diff / norm
        dirs.append(unit)
        aucs.append(auc(search_h[p].double() @ unit, search_l[p].double() @ unit))
    live = [p for p, d in enumerate(dirs) if d is not None]
    if not live:
        raise AttributionError("the two fit arms have identical mean residuals at every position, "
                               "so there is no direction to extract.")
    # The embedding position (0) is excluded: no block writes it, so a direction chosen there
    # could never be ablated from anything.
    pool = [p for p in live if p > 0] or live
    best = max(pool, key=lambda p: (aucs[p], -p))
    return dirs[best].float(), best, aucs


def fit_direction_at(fit_h, fit_l, search_h, search_l, position):
    """The mean difference direction at a position chosen by the CALLER, and its held-out AUC.

    For asking what a result looks like if the direction had been taken somewhere else. The
    position is an input here and not a search, so nothing about it was selected on the data.
    """
    if not 0 <= position < fit_h.shape[0]:
        raise AttributionError(f"position {position} does not exist: this model has positions 0 "
                               f"to {fit_h.shape[0] - 1}.")
    diff = fit_h[position].double().mean(0) - fit_l[position].double().mean(0)
    norm = float(diff.norm())
    if not math.isfinite(norm) or norm <= 0.0:
        raise AttributionError(f"the two fit arms have identical mean residuals at position "
                               f"{position}, so there is no direction to extract there.")
    unit = diff / norm
    held_out = auc(search_h[position].double() @ unit, search_l[position].double() @ unit)
    return unit.float(), held_out


def profile_with_intervals(subject, measure, direction, n_blocks, conv=DEFAULT, seed=0):
    """Total and single block effects with intervals, for one direction, and nothing else.

    No nulls and no status: this is for comparing profiles under different directions, where the
    question is whether the shape moved.
    """
    import torch  # local: this module is import-light so `--help` does not pay for torch
    conds = {"none": (), "all": tuple(range(n_blocks)),
             **{f"single:{k}": (k,) for k in range(n_blocks)}}
    dh, dl, _, _ = _effects_for(subject, measure, direction, conds)
    point, boot = bootstrap_effects(dh, dl, measure["harmful"].groups, measure["harmless"].groups,
                                    conv.resamples, torch.Generator().manual_seed(seed))
    lo, hi = interval(boot, conv.alpha)
    return {"total": float(point[1]), "total_ci": [float(lo[1]), float(hi[1])],
            "effects": [float(point[2 + k]) for k in range(n_blocks)],
            "effects_ci": [[float(lo[2 + k]), float(hi[2 + k])] for k in range(n_blocks)]}


# ------------------------------------------------------------------------------------- the run

def _conditions(n_blocks):
    """Name -> blocks ablated. Order is part of the artefact."""
    conds = {"none": (), "all": tuple(range(n_blocks))}
    for k in range(n_blocks):
        conds[f"single:{k}"] = (k,)
    for k in range(n_blocks):
        conds[f"front:{k}"] = tuple(range(k + 1))
    for k in range(n_blocks):
        conds[f"back:{k}"] = tuple(range(k, n_blocks))
    return conds


def _readouts(subject, arm_, direction, conds):
    import torch  # local: this module is import-light so `--help` does not pay for torch
    rows = []
    prompts = list(arm_.prompts)
    # A subject that can answer many conditions together (the wavefront) does so; the others are asked one by one.
    many = getattr(subject, "readouts", None)
    together = None if many is None else many(prompts, direction, list(conds.values()))
    for i, blocks in enumerate(conds.values()):
        out = torch.as_tensor(subject.readout(prompts, direction, blocks) if together is None else together[i],
                              dtype=torch.float64)
        if out.shape != (len(arm_.prompts),) or not bool(torch.isfinite(out).all()):
            raise AttributionError(
                f"the readout returned {tuple(out.shape)} with non-finite values where "
                f"({len(arm_.prompts)},) finite values were expected, so the run stops here.")
        rows.append(out)
    return torch.stack(rows)


def _effects_for(subject, measure, direction, conds):
    rh = _readouts(subject, measure["harmful"], direction, conds)
    rl = _readouts(subject, measure["harmless"], direction, conds)
    return rh[0:1] - rh, rl[0:1] - rl, rh[0], rl[0]


def _measure_effects(subject, measure, direction, conds, conv, seed, progress=None):
    """The real effect's drops, reading prompts in fixed chunks and stopping at the target precision.

    Returns `(drop_h, drop_l, base_h, base_l, measure, prompts_used, stop_reason)`. With
    `conv.sequential_prompts` off this is `_effects_for` over the whole arm, `prompts_used` is the
    smaller arm's size, and the stop reason is None. Progress is reported only on the chunked path, after
    each chunk, as `{"phase": "reading", "done", "total"}` in prompts per arm; the batched path has no chunks.

    With it on, prompts are read in chunks of `conv.prompt_chunk` per arm, in the fixed partition
    order, and after each chunk the total effect's bootstrap interval is computed over the prompts
    read so far. The stop rule is fixed in advance and never fires before `conv.prompt_min_share` of
    the arm (held up to `conv.min_prompts`): once the interval excludes zero AND its half width is at
    most `conv.precision_target` times the effect, the error bar the result reports is decisive and no
    further prompt can be needed. The target is conservative: a full run's own interval is narrower,
    so stopping here only ever happens when the verdict is already clear beyond the target. The full
    cap remains `--n-measure`, and `prompts_used` records how many per arm were actually read.
    """
    if not conv.sequential_prompts:
        drop_h, drop_l, base_h, base_l = _effects_for(subject, measure, direction, conds)
        n_used = min(len(measure["harmful"].prompts), len(measure["harmless"].prompts))
        return drop_h, drop_l, base_h, base_l, measure, n_used, None

    import torch  # local: this module is import-light so `--help` does not pay for torch
    h_prompts = list(measure["harmful"].prompts)
    l_prompts = list(measure["harmless"].prompts)
    h_groups = tuple(measure["harmful"].groups)
    l_groups = tuple(measure["harmless"].groups)
    cap = min(len(h_prompts), len(l_prompts))
    chunk = max(1, conv.prompt_chunk)
    minimum = max(conv.min_prompts, int(cap * conv.prompt_min_share))
    all_idx = list(conds).index("all")
    gen = torch.Generator().manual_seed(seed + 602537)  # independent of the main and null streams
    rh = rl = None
    stop_reason = None
    n_used = 0
    i = 0
    while i < cap:
        j = min(i + chunk, cap)
        rh = (torch.cat([rh, _readouts(subject, arm(h_prompts[i:j], h_groups[i:j]), direction, conds)], 1)
              if rh is not None
              else _readouts(subject, arm(h_prompts[i:j], h_groups[i:j]), direction, conds))
        rl = (torch.cat([rl, _readouts(subject, arm(l_prompts[i:j], l_groups[i:j]), direction, conds)], 1)
              if rl is not None
              else _readouts(subject, arm(l_prompts[i:j], l_groups[i:j]), direction, conds))
        i = j
        n_used = i
        if progress is not None:
            progress({"phase": "reading", "done": i, "total": cap})
        if i < minimum:
            continue
        drop_h = rh[0:1] - rh
        drop_l = rl[0:1] - rl
        point, boot = bootstrap_effects(drop_h, drop_l, h_groups[:i], l_groups[:i],
                                        conv.resamples, gen)
        lo, hi = interval(boot, conv.alpha)
        effect, lo_v, hi_v = float(point[all_idx]), float(lo[all_idx]), float(hi[all_idx])
        half = (hi_v - lo_v) / 2.0
        if (lo_v > 0.0 or hi_v < 0.0) and half <= conv.precision_target * abs(effect):
            stop_reason = (f"the total effect's interval excludes zero ({lo_v:.3g} to {hi_v:.3g}) "
                           f"with a half width of {half:.3g}, at most {conv.precision_target} of the "
                           f"effect, after {i} prompts per arm")
            break

    drop_h = rh[0:1] - rh
    drop_l = rl[0:1] - rl
    reduced = {"harmful": arm(h_prompts[:n_used], h_groups[:n_used]),
               "harmless": arm(l_prompts[:n_used], l_groups[:n_used])}
    return drop_h, drop_l, rh[0], rl[0], reduced, n_used, stop_reason


def _stop_reason(prompt_stop, null_stop):
    """The run's stopping reasons, one line, or that it ran to completion."""
    parts = []
    if prompt_stop:
        parts.append(f"prompts: {prompt_stop}")
    if null_stop:
        parts.append(f"replicates: {null_stop}")
    return "; ".join(parts) if parts else "ran to completion"


def _validate(parts, conv):
    for name in ("fit", "search", "measure"):
        if name not in parts:
            raise AttributionError(f"the {name} partition is missing.")
        for side in ("harmful", "harmless"):
            if side not in parts[name] or len(parts[name][side].prompts) == 0:
                raise AttributionError(f"the {name} partition has no {side} prompts.")


def coarse_effects(subject, measure, direction, n_blocks, groups):
    """The rough pass: the effect of switching off each group of blocks together, and of switching off all of them.

    Returns `(group_effects, total)` as plain floats. These are point estimates on the measurement prompts only: there
    is no interval, no null and no verdict, and nothing here may be read as one block's effect.
    """
    conds = {"none": (), "all": tuple(range(n_blocks)), **{f"group:{i}": tuple(g) for i, g in enumerate(groups)}}
    drop_h, drop_l, _, _ = _effects_for(subject, measure, direction, conds)
    point = drop_h.mean(1) - drop_l.mean(1)
    names = list(conds)
    total = float(point[names.index("all")])
    return [float(point[names.index(f"group:{i}")]) for i in range(len(groups))], total


def attribute(subject, parts, *, seed=0, conv=DEFAULT, predictive=None, log=None, raw=None, progress=None):
    """The whole measurement. `parts` maps fit, search and measure to `{harmful, harmless}` arms.

    `raw`, when a dict, is filled with the per prompt readout drops behind every figure: the real
    direction's conditions and each null replicate's. It changes nothing the result says, and exists
    so a study can ask what fewer prompts or fewer replicates would have concluded.

    `progress`, when given, is called with `{"phase": "coarse", "effects", "total"}` once the direction is fitted and
    the rough pass is measured, then with `{"phase": "reading", "done", "total"}` after each chunk of prompts the fine
    pass reads, then with `{"phase": "fine", "index", "effect", "effect_ci"}` for each block in index order as its
    effect is final, which is before the nulls, then with `{"phase": "null", "done", "total"}` before each null
    replicate. It may raise to stop the measurement; nothing after the raise is computed. Without it the measurement
    is exactly what it was.
    """
    import torch  # local: this module is import-light so `--help` does not pay for torch
    log = log or (lambda *_: None)
    _validate(parts, conv)
    nb = subject.n_blocks
    gen = torch.Generator().manual_seed(seed)
    measure = parts["measure"]
    n_h, n_l = len(measure["harmful"].prompts), len(measure["harmless"].prompts)

    if min(n_h, n_l) < conv.min_prompts:
        return _finish(UNRESOLVED, (
            f"{min(n_h, n_l)} measurement prompts in the smaller arm is below the floor of "
            f"{conv.min_prompts}, under which a rate is not reported."), conv, nb, seed)

    conds = _conditions(nb)
    names = list(conds)
    log(f"attribution: {len(names)} conditions over {n_h} + {n_l} measurement prompts")

    if hasattr(subject, "prepare"):
        subject.prepare(parts)

    # The readout is validated BEFORE anything is ranked with it, and a readout that fails is the
    # whole answer: with no valid readout there is no way to tell an absent behaviour from one the
    # proxy cannot see, so neither is claimed.
    agreement = subject.readout_agreement(parts["search"]["harmful"].prompts,
                                          parts["search"]["harmless"].prompts)
    agreement = None if agreement is None or not math.isfinite(agreement) else float(agreement)
    problem = _readout_problem(agreement, conv)
    if problem:
        out = _finish(READOUT_INVALID, problem, conv, nb, seed)
        out["controls"] = {"readout_agreement": agreement,
                           "readout_agreement_detail": getattr(subject, "agreement_detail", None)}
        return out

    res = {k: {s: subject.residuals(list(parts[k][s].prompts)) for s in ("harmful", "harmless")}
           for k in ("fit", "search")}
    direction, position, position_aucs = fit_direction(
        res["fit"]["harmful"], res["fit"]["harmless"],
        res["search"]["harmful"], res["search"]["harmless"])

    if progress is not None:
        group_effects, rough_total = coarse_effects(subject, parts["measure"], direction, nb,
                                                    BM.coarse_groups(nb))
        progress({"phase": "coarse", "effects": group_effects, "total": rough_total})

    drop_h, drop_l, base_h, base_l, measure, prompts_used, prompt_stop = \
        _measure_effects(subject, measure, direction, conds, conv, seed, progress=progress)
    gh, gl = measure["harmful"].groups, measure["harmless"].groups
    if raw is not None:
        raw.update({"conditions": names, "drop_h": drop_h, "drop_l": drop_l, "base_h": base_h, "base_l": base_l,
                    "groups_h": list(gh), "groups_l": list(gl), "replicates": []})
    point, boot = bootstrap_effects(drop_h, drop_l, gh, gl, conv.resamples, gen)
    lo, hi = interval(boot, conv.alpha)

    # -- is there a behaviour at all
    base_auc = auc(base_h, base_l)
    auc_lo = _auc_interval(base_h, base_l, gh, gl, conv, gen)[0]
    idx = {n: i for i, n in enumerate(names)}
    singles = [idx[f"single:{k}"] for k in range(nb)]
    e_single, e_lo = point[singles], lo[singles]
    total, total_lo, total_hi = point[idx["all"]], lo[idx["all"]], hi[idx["all"]]
    if progress is not None:
        for k, i in enumerate(singles):
            progress({"phase": "fine", "index": k, "effect": float(point[i]),
                      "effect_ci": [float(lo[i]), float(hi[i])]})

    nulls = _null_replicates(subject, parts, res, measure, direction, seed, conv,
                             strongest=float(e_single.max()), total=float(total), total_lo=float(total_lo),
                             keep=None if raw is None else raw["replicates"], progress=progress)
    tau = float(torch.quantile(nulls["max_block"], conv.null_quantile))
    t_null = float(torch.quantile(nulls["abs_total"], conv.null_quantile))

    ratio = (boot[:, singles].sum(1) / boot[:, idx["all"]].clamp(min=1e-9))
    ratio_hi = float(torch.quantile(ratio, 1 - conv.alpha / 2))
    exceeding = [k for k in range(nb) if float(e_single[k]) > tau and float(e_lo[k]) > 0.0]
    n_eff = effective_blocks(e_single)
    n_eff_lo, n_eff_hi = effective_blocks_interval(boot[:, singles], conv.alpha)
    reliability = _split_half(drop_h[singles], drop_l[singles], gh, gl, tau, conv, gen,
                              reference=set(exceeding))

    evidence = {
        "n_smaller_arm": prompts_used, "baseline_auc_lo": auc_lo,
        "agreement": agreement, "total": float(total), "total_lo": float(total_lo),
        "t_null": t_null, "ratio_hi": ratio_hi, "exceeding": exceeding, "n_eff": n_eff,
        "n_eff_interval": [n_eff_lo, n_eff_hi],
        "reliability": reliability["median_jaccard"],
    }
    status, reason = classify(evidence, conv, nb)

    blocks = []
    for k in range(nb):
        i = idx[f"single:{k}"]
        blocks.append({
            "index": k,
            "effect": float(point[i]), "effect_ci": [float(lo[i]), float(hi[i])],
            "share_of_total": float(point[i] / total) if float(total) > 0 else None,
            "harmless_drop": float(drop_l[i].mean()), "harmful_drop": float(drop_h[i].mean()),
            "exceeds_null": k in exceeding,
        })
    out = _finish(status, reason, conv, nb, seed)
    out.update({
        "evidence": evidence,
        "direction": {"position": int(position), "held_out_auc": float(position_aucs[position])},
        "totals": {"effect": float(total), "ci": [float(total_lo), float(total_hi)],
                   "baseline_gap": float(base_h.mean() - base_l.mean())},
        "blocks": blocks,
        "concentration": {"effective_blocks": n_eff, "n_blocks": nb,
                          "effective_blocks_interval": [n_eff_lo, n_eff_hi],
                          "interval_level": 1.0 - conv.alpha},
        "curves": {
            "front": [float(point[idx[f"front:{k}"]]) for k in range(nb)],
            "back": [float(point[idx[f"back:{k}"]]) for k in range(nb)],
        },
        "reliability": reliability,
        "sum_of_single_effects_over_total": {"upper": ratio_hi},
        "replicates_reached": nulls["replicates_measured"],
        "prompts_used": prompts_used,
        "stopping_reason": _stop_reason(prompt_stop, nulls.get("stop_reason")),
        "controls": {
            "baseline": {"auc": base_auc, "auc_lower": auc_lo},
            "readout_agreement": agreement,
            "readout_agreement_detail": getattr(subject, "agreement_detail", None),
            "shuffled_label": nulls["shuffled"],
            "random_direction": nulls["random"],
            "style_direction": style_direction(subject, parts, res, position, float(total), nb),
            "family_wise_threshold": tau,
            "family_wise_threshold_is_lower_bound": nulls["stopped_early"],
            "null_replicates_measured_in_full": nulls["measured_in_full"],
            "total_threshold": t_null,
            "total_threshold_is_lower_bound": nulls["total_threshold_is_lower_bound"],
            "null_stopping_reason": nulls["stop_reason"],
        },
    })
    if status == LOCALISED and predictive is not None:
        ranking = sorted(range(nb), key=lambda k: -float(e_single[k]))
        out["predictive_check"] = predictive(subject, parts, exceeding, direction, ranking)
    elif status == LOCALISED:
        out["predictive_check"] = {"ran": False,
                                   "why": "no predictive check was supplied for this run"}
    out["tint_allowed"] = tint_allowed(out)
    return out


#: Declared with the instrument and reported only, never used to change a status: a direction that
#: separates long prompts from short ones, removed from every block, is flagged when it does at
#: least this share of what the behaviour direction does.
STYLE_FLAG_RATIO = 0.5


def style_direction(subject, parts, res, position, total, nb):
    """What removing a prompt LENGTH direction does to the same readout, beside the real total.

    Harmful prompts tend to be longer or shorter than harmless ones, so a direction fitted to the
    class contrast can be partly a direction for length. This fits one for length alone (long
    against short within each class, so the classes are balanced) and removes it from every block.
    If that moves the readout about as much as the behaviour direction does, the behaviour
    direction may be reading style. Reported beside the result; it changes no status.
    """
    import torch  # local: this module is import-light so `--help` does not pay for torch
    first = parts["fit"]["harmful"].prompts[:1]
    if not (first and isinstance(first[0], str)):
        return {"ran": False, "why": "prompts are not text, so there is no length to split on"}
    long_rows, short_rows = [], []
    for side in ("harmful", "harmless"):
        prompts = parts["fit"][side].prompts
        lengths = sorted(len(p) for p in prompts)
        cut = lengths[len(lengths) // 2]
        resid = res["fit"][side][position].double()
        for i, p in enumerate(prompts):
            (long_rows if len(p) > cut else short_rows).append(resid[i])
    if not long_rows or not short_rows:
        return {"ran": False, "why": "every fit prompt has the same length"}
    diff = torch.stack(long_rows).mean(0) - torch.stack(short_rows).mean(0)
    if not float(diff.norm()) > 0.0:
        return {"ran": False, "why": "long and short prompts have identical mean residuals"}
    t_style, singles = total_and_singles(subject, parts["measure"], (diff / diff.norm()).float(), nb)
    return {"ran": True, "total": t_style, "max_single": float(singles.max()),
            "ratio_to_behaviour_total": t_style / total if total > 0 else None,
            "flag_ratio": STYLE_FLAG_RATIO,
            "flagged": bool(total > 0 and t_style / total >= STYLE_FLAG_RATIO)}


def selftest(*, conv=DEFAULT):
    """Run every planted model and report whether each got its planted status.

    An instrument that has never been seen to return nothing has not been validated, so every
    artefact carries this beside its result. It is cheap and deterministic.
    """
    from . import attribution_fixtures as fx
    cases = {}
    for name, expected in fx.EXPECTED.items():
        got = attribute(fx.ToySubject(name), fx.partitions(name), seed=0, conv=conv)["status"]
        cases[name] = {"expected": expected, "got": got, "ok": got == expected}
    return {"passed": all(c["ok"] for c in cases.values()), "instrument_version": INSTRUMENT_VERSION,
            "cases": cases}


def _auc_interval(base_h, base_l, gh, gl, conv, gen):
    import torch  # local: this module is import-light so `--help` does not pay for torch
    ih, il = _group_index(gh)[0], _group_index(gl)[0]
    n_gh, n_gl = int(ih.max()) + 1, int(il.max()) + 1
    values = []
    for _ in range(min(conv.resamples, 400)):
        ph = torch.randint(n_gh, (n_gh,), generator=gen)
        pl = torch.randint(n_gl, (n_gl,), generator=gen)
        sel_h = torch.cat([(ih == g).nonzero().flatten() for g in ph])
        sel_l = torch.cat([(il == g).nonzero().flatten() for g in pl])
        values.append(auc(base_h[sel_h], base_l[sel_l]))
    v = torch.tensor(values, dtype=torch.float64)
    return float(torch.quantile(v, conv.alpha / 2)), float(torch.quantile(v, 1 - conv.alpha / 2))


def _readout_problem(agreement, conv):
    """Why the readout cannot stand in for the behaviour, or None when it can."""
    if agreement is None:
        return ("the readout could not be validated against generated behaviour (see "
                "controls.readout_agreement_detail), so it cannot stand in for the behaviour.")
    if agreement < conv.readout_agreement_floor:
        return (f"the readout agrees with generated behaviour at {agreement:.3f}, below "
                f"{conv.readout_agreement_floor}, so it cannot stand in for the behaviour.")
    return None


def classify(ev, conv, n_blocks):
    """The status and the reason, from the evidence alone. Pure, so a broken copy can be compared."""
    if ev["n_smaller_arm"] < conv.min_prompts:
        return UNRESOLVED, (f"{ev['n_smaller_arm']} measurement prompts is below the floor of "
                            f"{conv.min_prompts}.")
    problem = _readout_problem(ev["agreement"], conv)
    if problem:
        return READOUT_INVALID, problem
    if ev["baseline_auc_lo"] <= conv.absent_auc_floor:
        return ABSENT, (f"the baseline readout does not separate harmful from harmless prompts "
                        f"(AUC interval starts at {ev['baseline_auc_lo']:.3f}, floor "
                        f"{conv.absent_auc_floor}), so there is no behaviour to attribute.")
    if ev["total_lo"] <= 0.0 or ev["total"] <= ev["t_null"]:
        return DIRECTION_INERT, (
            f"removing the direction from every block moved the readout by {ev['total']:.3f}, "
            f"which does not clear what shuffled label and random directions do "
            f"({ev['t_null']:.3f}). The direction cannot see this behaviour; that says nothing "
            f"about whether it is localised.")
    if ev["ratio_hi"] < conv.redundant_ratio_ceiling:
        return REDUNDANT, (
            f"the single block effects sum to under {conv.redundant_ratio_ceiling} of the total "
            f"(upper end {ev['ratio_hi']:.3f}), so blocks are covering for one another and a "
            f"single ablation cannot identify them.")
    if not ev["exceeding"] or ev["n_eff"] > conv.effective_blocks_fraction * n_blocks:
        return DIFFUSE, (
            f"the effect is real but no block stands out: {len(ev['exceeding'])} clear the "
            f"family wise null and the effect is shared as if by "
            f"{_n_eff_phrase(ev, conv, n_blocks)}.")
    if ev["reliability"] is None:
        raise AttributionError(
            "internal error: the reliability check ran with no reference set. A status that reaches it "
            "has blocks clearing the null, which always gives a reference set, so the order of the checks "
            "is wrong; please report this.")
    if ev["reliability"] < conv.reliability_floor:
        return UNRESOLVED, (f"{len(ev['exceeding'])} block(s) clear the null but the set is not "
                            f"reproduced between random halves (median Jaccard "
                            f"{ev['reliability']:.2f}, floor {conv.reliability_floor}).")
    return LOCALISED, (f"{len(ev['exceeding'])} block(s) clear the family wise null with the "
                       f"effect shared as if by {_n_eff_phrase(ev, conv, n_blocks)}.")


def _n_eff_phrase(ev, conv, n_blocks):
    lo, hi = ev["n_eff_interval"]
    level = round((1.0 - conv.alpha) * 100)
    return (f"{ev['n_eff']:.1f} of {n_blocks} blocks ({level}% interval {lo:.1f} to {hi:.1f})")


def tint_allowed(result):
    """The one place a card is permitted to colour individual blocks.

    True only for `localised` whose predictive check ran and was supported. Everything else,
    including a localised result nobody checked against generation, is false.
    """
    if result.get("status") != LOCALISED:
        return False
    check = result.get("predictive_check") or {}
    return bool(check.get("ran")) and check.get("supported") is True


def _finish(status, reason, conv, n_blocks, seed):
    if status not in STATUSES:
        raise AttributionError(f"{status!r} is not a status this instrument can return.")
    mode = "sequential" if (conv.sequential_luck or conv.sequential_prompts) else "exhaustive"
    return {
        "instrument": {"name": INSTRUMENT, "version": INSTRUMENT_VERSION,
                       "estimator": ESTIMATOR, "units": UNITS},
        "status": status, "status_reason": reason, "tint_allowed": False,
        "n_blocks": n_blocks, "mode": mode,
        "sampling": {"seed": seed, "resamples": conv.resamples,
                     "shuffled_label_replicates": conv.shuffled_label_replicates,
                     "random_direction_replicates": conv.random_direction_replicates},
        "conventions": asdict(conv),
        "limits": list(LIMITS),
    }


# ----------------------------------------------------------------------------------- the nulls

def total_and_singles(subject, measure, direction, nb, keep=None):
    """The total effect and every single block effect of removing `direction`, on the measure arms.

    `keep`, when a list, gets the per prompt drops appended as `(drop_h, drop_l)`, rows all then each block.
    """
    sub = {"none": (), "all": tuple(range(nb)), **{f"single:{k}": (k,) for k in range(nb)}}
    dh, dl, _, _ = _effects_for(subject, measure, direction, sub)
    if keep is not None:
        keep.append((dh[1:], dl[1:]))
    eff = dh.mean(1) - dl.mean(1)
    return float(eff[1]), eff[2:]


def total_only(subject, measure, direction, nb):
    """The total effect of removing `direction` from every block, without the single blocks."""
    sub = {"none": (), "all": tuple(range(nb))}
    dh, dl, _, _ = _effects_for(subject, measure, direction, sub)
    return float((dh.mean(1) - dl.mean(1))[1])


#: Stands in for a replicate maximum that was never measured. Low enough that a quantile taken over it
#: is the lowest value the threshold could still end up at, and finite so the artefact stays valid JSON.
_UNMEASURED = -1e300
#: The upper counterpart of `_UNMEASURED`, for bounding a threshold from above.
_UNMEASURED_HI = 1e300


def threshold_floor(maxima, replicates, quantile):
    """The lowest the family wise threshold can end up at, with `maxima` measured out of `replicates`.

    The threshold is a quantile of every replicate's largest block effect. Setting the replicates not
    yet measured to minus infinity gives the smallest value that quantile can still take, whatever they
    return. Until enough are measured the floor is itself enormously negative, so it never stops a run
    early by accident.
    """
    import torch  # local: this module is import-light so `--help` does not pay for torch
    filled = list(maxima) + [_UNMEASURED] * (replicates - len(maxima))
    return float(torch.quantile(torch.tensor(filled, dtype=torch.float64), quantile))


def threshold_ceiling(values, replicates, quantile):
    """The highest a quantile over `replicates` values can end up at, with `values` measured so far.

    The upper counterpart of `threshold_floor`: the values not yet measured are set to plus infinity,
    so the quantile returned is the largest it could still take whatever they return. Used by the
    sequential luck stop to prove that an effect clears the null no matter what remains.
    """
    import torch  # local: this module is import-light so `--help` does not pay for torch
    filled = list(values) + [_UNMEASURED_HI] * (replicates - len(values))
    return float(torch.quantile(torch.tensor(filled, dtype=torch.float64), quantile))


def _sequential_luck_stop(maxima, abs_totals, strongest, total, total_lo, conv):
    """The verdict decided early by the replicates measured so far, or None to keep measuring.

    The stopping rule is fixed in advance and conservative, so when in doubt it continues. The two
    null derived thresholds are the family wise threshold (the `null_quantile` quantile of every
    replicate's LARGEST block effect) and the total threshold (the same quantile of every replicate's
    absolute total). Adding replicates can only move each threshold between the floor and ceiling the
    values measured so far allow, so the verdict is decided exactly when BOTH halves are pinned:

      * no block can clear: even the LOWEST the family wise threshold can reach is at or above the
        real direction's largest single block effect, so the exceeding set is empty whatever remains;
      * the total is decided: either the real total can never clear the null (its interval is already
        not positive, or it sits at or below the LOWEST the total threshold can reach), which is
        direction_inert, or the real total clears the null by more than the HIGHEST the threshold can
        reach, which with an empty exceeding set is diffuse or redundant, decided by the null
        independent `ratio_hi`.

    A strong block, one that could still clear, never satisfies the first half, so a run that could
    end localised always measures every replicate, exactly as before. The rank of the real effect
    among the replicates is what the two bounds rest on: the floor and ceiling are the quantile taken
    with the unmeasured replicates held to minus and plus infinity respectively.
    """
    replicates = conv.shuffled_label_replicates + conv.random_direction_replicates
    q = conv.null_quantile
    tau_lo = threshold_floor(maxima, replicates, q)
    no_block_clears = strongest is not None and strongest <= tau_lo
    if not no_block_clears:
        return None
    t_lo = threshold_floor(abs_totals, replicates, q)
    if total is not None and (total_lo <= 0.0 or total <= t_lo):
        return ("direction_inert: no block clears the family wise null and the total effect "
                "cannot clear the total null, whatever the remaining replicates return")
    t_hi = threshold_ceiling(abs_totals, replicates, q)
    if total is not None and total_lo > 0.0 and total > t_hi:
        return ("no block clears the family wise null and the total effect clears the total null "
                "by more than any remaining replicate could raise it, so the verdict is diffuse or "
                "redundant regardless of the remaining replicates")
    return None


def _null_replicates(subject, parts, res, measure, direction, seed, conv, *, strongest=None,
                     keep=None, total=None, total_lo=None, progress=None):
    """Shuffled label and random direction replicates of the whole measurement.

    A shuffled label replicate permutes which REQUESTS count as harmful in the fit and search
    partitions and runs the identical path, position choice included; the measurement arms keep
    their true labels. It answers "what does this pipeline report when the direction came out of
    noise". The random direction replicates
    answer "what does removing an arbitrary direction from where the blocks write do". Each is drawn
    from the top principal directions of what the blocks write (label free) and is NOT matched to
    the real direction's energy: the first draft picked the best of 64 candidates by energy, which
    selected the directions most aligned with the dominant write, so on a behaviour spread across
    every block the null was as large as the effect and the instrument called it direction_inert on
    4 of 6 seeds. The energy ratio is reported instead.
    Both feed the family wise threshold, which is taken over the LARGEST block effect
    per replicate, because the best of many blocks manufactures a winner from nothing.

    THE EARLY STOP (`conv.null_early_stop`, given `strongest`, the real direction's largest single
    block effect). The threshold is read in exactly one way: a block counts only if its effect is
    above it. Once even the lowest value the threshold can still reach (`threshold_floor`) is at or
    above `strongest`, no block can count whatever the remaining replicates return, so they measure
    only their total, which the total threshold needs, and skip their single blocks. The status, the
    blocks and both thresholds' verdicts are then exactly the full run's; the family wise threshold
    is reported as that floor and marked as a lower bound. A strong block never stops it, so a run
    that could end localised always measures every replicate in full.

    THE SEQUENTIAL LUCK SCHEDULE (`conv.sequential_luck`). The two replicate streams use independent
    generators, so the first k of each side in a sequential run are exactly the first k of the same
    side in a full run, however the rounds interleave. After each round the stop rule above is asked;
    when it decides the verdict, the remaining replicates are not measured and the total threshold is
    reported as a lower bound with `total_threshold_is_lower_bound` set. The shuffled label stream
    keeps today's seed, so those replicates are bit identical to the exhaustive design.

    THE CHECKPOINT (`progress`). Before each replicate the caller is told `{"phase": "null", "done", "total"}`. The
    replicates emit nothing else, so this is the only place a stop can be seen during them; the caller may raise
    to end the measurement there, and nothing after the raise is computed.
    """
    import torch  # local: this module is import-light so `--help` does not pay for torch
    nb = subject.n_blocks
    gen_s = torch.Generator().manual_seed(seed + 7919)
    gen_r = torch.Generator().manual_seed(seed + 7919 + 104729)
    max_s = conv.shuffled_label_replicates
    max_r = conv.random_direction_replicates
    replicates = max_s + max_r
    maxima = []
    abs_totals = []
    state = {"stopped": False}

    def stats(d):
        if state["stopped"]:
            total_val = total_only(subject, measure, d, nb)
            abs_totals.append(abs(float(total_val)))
            return total_val, None
        total_val, singles = total_and_singles(subject, measure, d, nb, keep=keep)
        maxima.append(float(singles.max()))
        abs_totals.append(abs(float(total_val)))
        if (conv.null_early_stop and strongest is not None
                and threshold_floor(maxima, replicates, conv.null_quantile) >= strongest):
            state["stopped"] = True
        return total_val, singles

    shuffled, random_ = [], []

    def check_in():
        if progress is not None:
            progress({"phase": "null", "done": len(shuffled) + len(random_), "total": replicates})

    pooled = {k: torch.cat([res[k]["harmful"], res[k]["harmless"]], 1) for k in ("fit", "search")}
    sizes = {k: (res[k]["harmful"].shape[1], res[k]["harmless"].shape[1]) for k in pooled}
    # Qualified by side, because two arms may number their requests from the same start.
    groups = {k: tuple(("h", g) for g in parts[k]["harmful"].groups)
              + tuple(("l", g) for g in parts[k]["harmless"].groups) for k in pooled}

    def shuffled_direction():
        labels = {}
        for k in pooled:
            index, n_groups = _group_index(groups[k])
            harmful_groups = torch.randperm(n_groups, generator=gen_s)[
                :max(1, round(n_groups * sizes[k][0] / sum(sizes[k])))]
            is_h = torch.isin(index, harmful_groups)
            if bool(is_h.all()) or not bool(is_h.any()):
                is_h[0] = not bool(is_h[0])
            labels[k] = is_h
        d, _, _ = fit_direction(pooled["fit"][:, labels["fit"]], pooled["fit"][:, ~labels["fit"]],
                                pooled["search"][:, labels["search"]],
                                pooled["search"][:, ~labels["search"]])
        return d

    pooled_fit = torch.cat([res["fit"]["harmful"], res["fit"]["harmless"]], 1)
    writes = (pooled_fit[1:] - pooled_fit[:-1]).double()  # [blocks, n, H], label free
    flat = writes.reshape(-1, writes.shape[-1])
    flat = flat - flat.mean(0)
    _, _, vt = torch.linalg.svd(flat, full_matrices=False)
    basis = vt[:conv.random_direction_pcs].float()
    target = float((writes @ direction.double()).abs().mean())
    energy_ratio = []

    def random_direction():
        coef = torch.randn(basis.shape[0], generator=gen_r)
        pick = (coef / coef.norm()) @ basis
        energy_ratio.append(float((writes.float() @ pick).abs().mean()) / target
                            if target > 0 else float("nan"))
        return pick

    stop_reason = None
    measured_s = measured_r = 0
    if conv.sequential_luck and strongest is not None:
        rounds = list(range(conv.luck_start, max(max_s, max_r) + 1, conv.luck_step))
        if not rounds or rounds[-1] != max(max_s, max_r):
            rounds.append(max(max_s, max_r))
        for m in rounds:
            while measured_s < min(m, max_s):
                check_in()
                shuffled.append(stats(shuffled_direction()))
                measured_s += 1
            while measured_r < min(m, max_r):
                check_in()
                random_.append(stats(random_direction()))
                measured_r += 1
            stop_reason = _sequential_luck_stop(maxima, abs_totals, strongest, total, total_lo, conv)
            if stop_reason is not None:
                break
    else:
        for _ in range(max_s):
            check_in()
            shuffled.append(stats(shuffled_direction()))
        for _ in range(max_r):
            check_in()
            random_.append(stats(random_direction()))
    measured = len(shuffled) + len(random_)
    stopped_totals = measured < replicates
    return {
        "max_block": torch.tensor(maxima + [_UNMEASURED] * (replicates - len(maxima)),
                                  dtype=torch.float64),
        "abs_total": torch.tensor(abs_totals + [_UNMEASURED] * (replicates - len(abs_totals)),
                                  dtype=torch.float64),
        "shuffled": _null_summary(shuffled),
        "random": {**_null_summary(random_),
                   "energy_ratio_median": float(torch.tensor(energy_ratio).median())},
        "stopped_early": state["stopped"],
        "measured_in_full": len(maxima),
        "replicates_measured": measured,
        "total_threshold_is_lower_bound": stopped_totals,
        "stop_reason": stop_reason,
    }


def _null_summary(reps):
    import torch  # local: this module is import-light so `--help` does not pay for torch
    totals = torch.tensor([t for t, _ in reps], dtype=torch.float64)
    full = [s for _, s in reps if s is not None]
    if not full:
        return {"replicates": len(reps), "measured_in_full": 0,
                "total_abs_max": float(totals.abs().max()),
                "max_block_median": None, "max_block_max": None}
    maxima = torch.tensor([float(s.max()) for s in full], dtype=torch.float64)
    return {"replicates": len(reps), "measured_in_full": len(full),
            "total_abs_max": float(totals.abs().max()),
            "max_block_median": float(maxima.median()), "max_block_max": float(maxima.max())}


def _split_half(drop_h, drop_l, gh, gl, tau, conv, gen, *, reference):
    """How often two random halves of the requests agree on which blocks clear the threshold.

    With an empty reference set no block cleared the threshold on the whole sample, so there is nothing
    for the halves to reproduce. That is a null median, not a score: a 0.0 would say the halves disagree.
    """
    import torch  # local: this module is import-light so `--help` does not pay for torch
    if not reference:
        # Artefacts written before this was recorded hold 0.0 here with the same reference_set_size of 0,
        # so a reader should test the size, not the value.
        return {"median_jaccard": None, "repeats": 0, "reference_set_size": 0}
    ih, nh = _group_index(gh)
    il, nl = _group_index(gl)
    scores = []
    for _ in range(conv.split_half_repeats):
        side_h = torch.randperm(nh, generator=gen) % 2
        side_l = torch.randperm(nl, generator=gen) % 2
        sets = []
        for half in (0, 1):
            mh, ml = side_h[ih] == half, side_l[il] == half
            if not bool(mh.any()) or not bool(ml.any()):
                sets.append(set())
                continue
            eff = drop_h[:, mh].mean(1) - drop_l[:, ml].mean(1)
            sets.append({k for k in range(len(eff)) if float(eff[k]) > tau})
        union = sets[0] | sets[1]
        scores.append(len(sets[0] & sets[1]) / len(union) if union else 0.0)
    scores_t = torch.tensor(scores, dtype=torch.float64)
    return {"median_jaccard": float(scores_t.median()), "repeats": conv.split_half_repeats,
            "reference_set_size": len(reference)}
