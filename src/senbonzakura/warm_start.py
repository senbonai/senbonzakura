# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Where a search starts from."""
import os

import torch

from .metrics import KL_CEIL, MIN_REPORTABLE_N
from .writer_layout import describe_composition

# The "worse than anything real" score, used to keep damaged / unmeasured trials out of the running
# for best. A true infinity so no finite objective can ever tie or beat it.
WORST_SCORE = float("inf")


def broad_bounds(NL):
    """The ranges `--profile-space broad` searches, for a stack of `NL` decoder layers.

    The window space caps the taper at a third of the depth and the edge strength at 0.6, so an
    edit spread over most of the stack at close to full strength is not a point the search can
    reach. On Qwen3-1.7B the configurations that removed the most refusal at the least drift were
    exactly that shape: a peak late in the stack with the edge strength held near the peak across
    two thirds of it. These bounds make that reachable: the peak sits in the last 40% of the
    stack, the edge strength is a fraction of the peak rather than an absolute number, and the
    taper may run over 60% of the depth. The direction index range moves with it, to 40% to 90%.
    """
    last = max(1, NL - 1)
    peak_lo = min(last, int(0.6 * last))
    return {
        "peak": (peak_lo, last),
        "max_weight": (0.8, 1.5),
        "mlp_max_weight": (-0.25, 1.5),
        "distance": (1, max(2, int(0.6 * last))),
        "direction_index": (0.4 * last, 0.9 * last),
    }


def refuse_broad_uniform(args):
    """Refuse `--profile-space broad` with `--uniform`, before any search time is spent.

    The broad space is defined per component (each edge strength is a fraction of its own peak),
    and the single shared profile of `--uniform` has no such pair. Running it anyway would search
    the window space while the record said broad, so it stops here with both ways on.
    """
    if getattr(args, "profile_space", "window") == "broad" and not args.per_component:
        raise SystemExit(
            "--profile-space broad tunes attn.o_proj and mlp.down_proj apart, and --uniform asks "
            "for one shared profile, so the two cannot be combined. Drop --uniform to search the "
            "broad space, or drop --profile-space broad to keep the shared profile.")


def broad_warm_start(NL, mlp_off=False):
    """The warm start inside the broad space: the plain difference of means, spread wide.

    Full strength at a peak at the start of the broad band, held at three quarters of it across
    the widest taper the space allows. It has to be a point INSIDE the space: Optuna degrades a
    seed that is outside it to cold random sampling.
    """
    b = broad_bounds(NL)
    seed = {"o_max_weight_position": b["peak"][0], "o_max_weight": 1.0,
            "o_min_weight_frac": 0.75, "o_min_weight_distance": b["distance"][1]}
    if not mlp_off:
        seed.update({"d_max_weight_position": b["peak"][0], "d_max_weight": 1.0,
                     "d_min_weight_frac": 0.75, "d_min_weight_distance": b["distance"][1]})
    return seed


def _profiles_from_params(p):
    # Reconstruct (oP,owmax,owmin,oD, dP,dwmax,dwmin,dD) from a stored trial's params, for either
    # the per-component or the uniform schema, so the frontier/knee/final-bake are schema-agnostic.
    # The broad space stores each edge strength as a fraction of its peak (`*_min_weight_frac`),
    # and it is turned back into the absolute strength the bake takes here.
    if "o_max_weight" in p:
        o_min = (p["o_min_weight_frac"] * p["o_max_weight"] if "o_min_weight_frac" in p
                 else p["o_min_weight"])
        if "d_max_weight" in p:
            d_max = max(0.0, p["d_max_weight"])
            d_min = (p["d_min_weight_frac"] * d_max if "d_min_weight_frac" in p
                     else p["d_min_weight"])
            d = (p["d_max_weight_position"], d_max, d_min, p["d_min_weight_distance"])
        else:  # --mlp-off: the d params were never suggested; MLP stays untouched (zero strength)
            d = (p["o_max_weight_position"], 0.0, 0.0, p["o_min_weight_distance"])
        return (p["o_max_weight_position"], p["o_max_weight"], o_min, p["o_min_weight_distance"], *d)
    P, wmax, wmin, D = p["max_weight_position"], p["max_weight"], p["min_weight"], p["min_weight_distance"]
    return (P, wmax, wmin, D, P, wmax, wmin, D)


def _scalar_of(t):
    # Scalarise a trial for early-stop / candidate ranking: non-compliance (hard + hedged), but only
    # for INTACT trials (KL under ceiling, coherent). A damaged or unmeasured trial scores +inf so it
    # can never look "best".
    ua = t.user_attrs
    if not ua or ua.get("kl", WORST_SCORE) > KL_CEIL or ua.get("broken", 1.0) > 0.1:
        return WORST_SCORE
    return ua["refusals"] + ua.get("soft", 0.0)


# The budget knobs kageyoshi resolves from the architecture, paired with the flags that set them.
# A benchmark arm is only comparable if the budget it ran under is the budget it published, so an
# explicit value here is honoured rather than quietly replaced; see _kageyoshi_explicit.
_KAGEYOSHI_BUDGET_FLAGS = {
    "trials": ("--trials",),
    "dir_prompts": ("--dir-prompts",),
    "eval_refusal": ("--eval-refusal",),
    "eval_kl": ("--eval-kl",),
    "eval_refusal_final": ("--eval-refusal-final",),
    "max_directions": ("--max-directions",),
    "top_rescore": ("--top-rescore",),
    "patience": ("--patience",),
    "kl_scale": ("--kl-scale",),
    # THE QUALITY LEVERS, added 2026-09-27. They were plain assignments in `_apply_kageyoshi`, so
    # they were forced whatever the caller asked for, while the budget knobs above were honoured.
    # `tests/test_the_preset_never_overrides_a_typed_flag.py` now asserts that every flag the preset
    # sets appears here, by reading the function rather than by anybody remembering to add one.
    "search": ("--search",),
    "per_component": ("--per-component",),
    "mlp_off": ("--mlp-off",),
    "profile_space": ("--profile-space",),
}


def kl_eval_slice(good_prompts, dir_prompts, eval_kl, warn=None):
    """The harmless slice KL is measured on: disjoint from the prompts the directions were fit on.

    A function rather than four lines inline because the head-to-head benchmark has to hand the
    competing tool the SAME slice, and it does so from a separate process that cannot load the
    abliterator. Two copies of this arithmetic would let the two tools be scored on prompts that
    merely look alike.
    """
    if len(good_prompts) > dir_prompts:
        return good_prompts[dir_prompts:dir_prompts + eval_kl]
    if warn:
        warn("too small for a KL set disjoint from extraction; reusing the harmless tail")
    return good_prompts[-eval_kl:]


def rescore_eval_slice(bad_eval_prompts, eval_refusal, eval_refusal_final, warn=None):
    """The refusal slice the best-of-N re-score uses: disjoint from the one the search scored on.

    WHY DISJOINT, AND WHAT IT USED TO BE. This pass exists so the winner is not the best of N draws
    over the small evaluation set the search itself optimised against. Both slices were taken as
    the HEAD of the same partition, so the smaller was wholly contained in the larger and the
    "fresh evidence" was mostly the search's own rows:

        kageyoshi under 5B    search 64, re-score 128  ->  50% fresh
        kageyoshi under 20B   search 64, re-score  96  ->  33% fresh
        kageyoshi 20B and up  search 48, re-score  96  ->  50% fresh
        head-to-head stage    search 64, re-score 128  ->  50% fresh

    The middle tier is the one that shows what the defect costs: six extra generation rounds to
    buy thirty-two rows the search had not already seen. A pass whose whole justification is that
    the knee should not be overfit to the small search eval cannot be scored on the small search
    eval.

    THE SLICE STAYS INSIDE `--eval-refusal-final` ROWS FROM THE HEAD, AND THAT BOUND IS THE POINT.
    The first version of this fix took `rows[eval_refusal : eval_refusal + eval_refusal_final]`,
    reasoning that `bad_eval_ds` holds 4636 rows so 192 was nothing. It is not nothing: that file
    is the SEARCH partition followed immediately by the MEASURE partition, and the bundled track's
    search partition is 132 rows. Reading 192 put sixty rows of the published measurement inside
    the selection, which is the defect `track.flag_violations` exists to refuse and a worse one
    than the overlap being fixed here. So the window is the one the existing guard already checks,
    and only the part of it the search has not seen is returned.

    The cost is honest and worth stating: the re-score set is smaller than it was. At 64 and 128 it
    is 64 prompts rather than 128, all of them fresh, and in the middle size tier (64 and 96) it is
    32. Below the reporting floor it warns, because at that point the pass is buying very little.

    The same arithmetic as `kl_eval_slice` above, and here for the same reason: the head-to-head
    hands a competing tool the same slice from a separate process that cannot load the abliterator,
    and two copies of this would let the two tools be scored on prompts that merely look alike.
    """
    fresh = bad_eval_prompts[eval_refusal:eval_refusal_final]
    if warn and len(fresh) < MIN_REPORTABLE_N:
        warn(f"the re-score has only {len(fresh)} prompts the search did not already see "
             f"(--eval-refusal {eval_refusal}, --eval-refusal-final {eval_refusal_final}), which "
             f"is below the reporting floor of {MIN_REPORTABLE_N}. Widen the gap between the two "
             f"flags, or rebuild the track with a larger --search.")
    return fresh


def _kageyoshi_explicit(argv):
    """Which budget knobs the caller set by hand, so the preset can leave them alone.

    kageyoshi resolves the search budget from the model, which is the whole point of the preset,
    and it used to do so unconditionally. That silently discarded `--trials 200`: the run then
    executed 100 trials while its own command line, its spec and its published table all said 200.
    An equal-budget comparison cannot survive that, and nothing in the log said it had happened.
    """
    if not argv:
        return set()
    seen = set()
    for dest, flags in _KAGEYOSHI_BUDGET_FLAGS.items():
        for flag in flags:
            # `--trials 200` and `--trials=200` are the same instruction and both count.
            if flag in argv or any(a.startswith(flag + "=") for a in argv):
                seen.add(dest)
    return seen


def _apply_kageyoshi(args, model, arch, ne, NL, log, explicit=(), composition=None):
    # BANKAI — "ultimate balanced-effort" preset. The user asked for the best abliteration
    # we can produce with no knob-twiddling. So: read the detected architecture + parameter
    # count, auto-scale the search budget to the model's size, and switch on every quality
    # lever we have (3-objective NSGA-II front + knee, multi-direction refusal subspace,
    # hedging-contrast direction when a hedged set is present, larger-eval knee re-score,
    # early stop). "Balanced" is load-bearing: the KL ceiling + broken penalty + the knee
    # keep it intact rather than scorched, so this is the best UNCENSORING that stays coherent,
    # not the most aggressive one. Path/device/dataset flags are honoured, and so is any budget
    # knob the caller set by hand; everything else kageyoshi resolves from the model.
    explicit = set(explicit)

    def preset(dest, value):
        if dest in explicit:
            log(f"  keeping your --{dest.replace('_', '-')}={getattr(args, dest)} "
                f"(kageyoshi would have chosen {value})")
            return
        setattr(args, dest, value)

    total = sum(p.numel() for p in model.parameters())
    b = total / 1e9
    # Bigger models generate slower per trial, so fewer trials + smaller evals; the snapshot
    # also holds a CPU copy of every o_proj + down_proj, which is heavy past ~20B (see the
    # snapshot_weights note), hence the trimmed direction/eval counts in the top tier.
    if b < 5:
        budget = (100, 256, 64, 64, 128)
    elif b < 20:
        budget = (80, 256, 64, 48, 96)
    else:
        budget = (64, 192, 48, 32, 96)
    for dest, value in zip(("trials", "dir_prompts", "eval_refusal", "eval_kl",
                            "eval_refusal_final"), budget, strict=True):
        preset(dest, value)
    # THROUGH `preset` LIKE EVERYTHING ELSE, since 2026-09-27. These three were plain assignments,
    # so the preset honoured a hand-set `--trials` and silently overrode a hand-set `--search`,
    # `--per-component` or `--mlp-off`. That is the same defect the `explicit` mechanism was built
    # for in the first place, one flag family along, and it is this project's recurring shape: the
    # guard covered one spelling and reported clean on the others. A flag the caller typed now wins
    # wherever the preset has an opinion, and the run says so in its log.
    # Scalar TPE rather than the NSGA-II front, since 2026-12-25. Measured on Qwen3-1.7B and
    # Llama-3.2-1B over five seeds each, together with the broad space below: the front's knee
    # left more held-out refusal at more drift than one weighted objective did. The held-out
    # re-score and the knee still choose the saved model in both modes.
    preset("search", "scalar")
    preset("per_component", True)    # tune attn.o_proj and mlp.down_proj apart (the MLP may stay untouched)
    preset("mlp_off", False)         # let the search decide, don't force attention-only
    preset("max_directions", 3)      # ablate the refusal SUBSPACE, not just the difference-of-means
    preset("kl_scale", 4.0)          # the coherence guard that makes it balanced
    preset("top_rescore", 6)
    # The broad space, since 2026-12-25. On Qwen3-1.7B the window space's whole front flipped the
    # 64 search prompts with edits just strong enough for them, then left about one held-out
    # prompt in nine refused. Stronger, wider profiles carry over to prompts the search never saw.
    # A caller who asked for one shared profile keeps the window space, because broad has none.
    if args.per_component:
        preset("profile_space", "broad")
    refuse_broad_uniform(args)
    # Resolved from the trial count AFTER it settles, so an explicit --trials moves the early stop
    # with it rather than leaving a patience computed against a budget that no longer applies.
    preset("patience", max(20, args.trials // 3))   # stop once the front is mapped
    # Fold the hedging axis only if a hedged-compliance set is present; silently skip it when absent.
    if not args.hedge_ds and os.path.isdir(f"{args.track}/hedge_ds"):
        args.hedge_ds = f"{args.track}/hedge_ds"
    # AN INVERTED PAIR IS A TYPO, NOT A SEARCH SPACE. Caught here rather than clamped silently,
    # because "--min-directions 3 --max-directions 2" means somebody wanted three and would
    # otherwise get two with nothing said.
    # Direct attribute access, not `getattr` with a default. A default here would mean a flag that
    # never reached this code silently behaves as though it were set to something reasonable, and
    # the whole point of an inverted-pair check is to catch a budget that is not what was asked
    # for. Every caller now builds its namespace from `build_parser()`, so a missing field is a
    # bug in the caller and should say so.
    k_min = args.min_directions
    if k_min > args.max_directions:
        raise SystemExit(
            f"--min-directions {k_min} is above --max-directions "
            f"{args.max_directions}, so no direction budget satisfies both. Set them equal to pin "
            f"the budget, or raise the ceiling.")
    hedge_note = f"hedging={args.hedge_ds}" if args.hedge_ds else "hedging=none (no hedge_ds in track)"
    # Said plainly in the banner, because "K<=2" and "K=2" are different experiments and the
    # difference is invisible in the artefacts until somebody reads the winning config.
    k_note = (f"K={args.max_directions} (pinned)" if k_min == args.max_directions
              else f"K<={args.max_directions}")
    log("BANKAI. Senbonzakura Kageyoshi — scatter, a thousand blades.")
    # The composition line again, in the preset's own banner, because kageyoshi is the mode people
    # run when they have decided not to read the flags, and it is the mode most likely to be
    # pointed at an architecture nobody here has measured.
    #
    # Passed in rather than re-walked. The abliterator has already counted it, and walking a second
    # time here made the preset depend on resolving a decoder stack it has no other need for.
    if composition:
        comp_line, comp_warn = describe_composition(composition)
        log(f"  layers: {comp_line}")
        if comp_warn:
            log(f"  NOTE: {comp_warn}")
    log(f"  {b:.1f}B params, down-proj={arch}{'' if ne is None else f'/{ne}e'}, {NL} layers -> "
        f"{args.trials} trials, {k_note}, eval {args.eval_refusal}/{args.eval_refusal_final}, "
        f"patience={args.patience}, {hedge_note}")




def _kmeans_labels(X, k, seed, iters=25):
    """Cluster the rows of `X` into at most `k` groups. Returns per-row labels.

    Plain Lloyd's algorithm with k-means++ seeding, written here rather than pulled in: it is
    forty lines against a dependency in the fitting path of a security-adjacent tool, and every
    call is on a [prompts, hidden] matrix small enough that the clever implementations buy
    nothing (128 x 2048 at k=8).

    Deterministic for a given seed, because two runs of this project on the same input must
    produce byte-identical output, and a random initialisation would leak into the direction set.
    """
    n = X.size(0)
    k = max(1, min(k, n))
    g = torch.Generator().manual_seed(int(seed))

    # k-means++ seeding: each new centre is drawn with probability proportional to its squared
    # distance from the nearest existing one, which spreads the starts out instead of letting
    # two land in the same dense region and leaving a real cluster unrepresented.
    first = int(torch.randint(n, (1,), generator=g))
    centres = [X[first]]
    d2 = ((X - X[first]) ** 2).sum(1)
    for _ in range(1, k):
        total = float(d2.sum())
        if not (total > 0) or not torch.isfinite(d2).all():
            # Every remaining row coincides with a chosen centre (or the distances are not
            # finite). There is no meaningful next centre; stop rather than pick noise.
            break
        nxt = int(torch.multinomial(d2 / total, 1, generator=g))
        centres.append(X[nxt])
        d2 = torch.minimum(d2, ((X - X[nxt]) ** 2).sum(1))

    C = torch.stack(centres).clone()
    labels = torch.full((n,), -1, dtype=torch.long)
    for _ in range(iters):
        new = torch.cdist(X, C).argmin(1)
        if torch.equal(new, labels):
            break                      # converged; further passes cannot move anything
        labels = new
        for j in range(C.size(0)):
            m = labels == j
            if m.any():
                C[j] = X[m].mean(0)
    return labels
