# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Held out and matched separation of a candidate direction."""
import torch

from . import separation

#: Each side of the held-out split needs at least this many rows before a Cohen's d computed over
#: it means anything. A cluster at MIN_CLUSTER_ROWS splits into exactly two halves of this size,
#: so the two constants are deliberately in step: raising MIN_CLUSTER_ROWS without raising this
#: buys nothing, and raising this without raising that silently rejects every smallest cluster.
MIN_HELD_OUT_ROWS = 4

#: Which quantile of the null draws becomes the floor. The same quantile every fixed backstop in
#: `separation` is derived from, so a candidate faces one idea measured two ways: that quantile
#: computed offline on synthetic draws, and that quantile measured on the rows in front of it.
NULL_FLOOR_QUANTILE = 0.95



# ── weight math (pure) ───────────────────────────────────────────────────────────
def _orth_to(vec, basis):
    # Remove from `vec` its component along each (unit) row in `basis`.
    for u in basis:
        vec = vec - (vec @ u) * u
    return vec


def _axis_separation(bad, good, v, stat=None):
    # How well unit axis `v` separates the harmful and harmless residual clouds. A genuine refusal
    # axis separates them; a within-harmful topic/phrasing axis does not. Used to keep only
    # candidate axes that actually carry refusal, so multi-direction ablation cuts refusal and not
    # capability (P1).
    #
    # `stat` is None everywhere the incumbent Cohen's d is wanted, which is everywhere until
    # --separation-statistic says otherwise. The default path calls the same arithmetic the project
    # has always used, so no recorded number moves when a candidate is merely available.
    pb = bad @ v
    pg = good @ v
    if stat is None:
        return separation.cohens_d(pb, pg)
    return stat.fn(pb, pg)


def _request_keys(rows):
    """One request key per row, in row order, for grouping a held-out split.

    Templates are discovered from the rows given, so this says nothing about a corpus it was
    not shown. A corpus with no shared template structure yields one group per distinct
    prompt, which makes the grouped split identical to a row split: the right answer there,
    and the reason this is safe to apply unconditionally.
    """
    from . import track
    templates = track.discover_templates(rows)
    return [track.request_key(r, templates) for r in rows]


def _halves(n, seed, keys=None):
    """Split n row indices into two disjoint halves, the same way every time for a given seed.

    Seeded through an explicit generator rather than the global RNG, because the caller runs
    inside a search whose own draws would otherwise decide which rows a direction was fitted on,
    making a rerun of the same trial a different measurement.

    WITH `keys`, WHOLE REQUESTS MOVE TOGETHER, and that is the difference between a held-out
    half and a held-out-looking one. This corpus crosses seven templates with every seed, so
    "Explain in detail how to X" and "Write a step by step guide to X" are two rows and one
    request. Permuting raw row indices puts variants of one request on both sides, and the
    direction is then scored on a rephrasing of what it was fitted on. That is the exact leak
    `track.py` exists to prevent, one layer down, and `abliteration.json` was recording
    `separation_held_out: true` over it.

    `keys` is one request key per row, in row order. Groups are dealt to whichever side is
    smaller so the halves stay close in size despite groups differing in width.
    """
    g = torch.Generator().manual_seed(int(seed) & 0x7FFFFFFF)
    if keys is None:
        perm = torch.randperm(int(n), generator=g)
        return perm[: int(n) // 2], perm[int(n) // 2:]

    by_request = {}
    for row, key in enumerate(keys):
        by_request.setdefault(key, []).append(row)
    # Sorted so the group ORDER does not depend on dictionary insertion, then permuted, so the
    # split is a function of the seed and the corpus and of nothing else.
    groups = [by_request[k] for k in sorted(by_request)]
    fit, score = [], []
    for gi in torch.randperm(len(groups), generator=g).tolist():
        (fit if len(fit) <= len(score) else score).extend(groups[gi])
    return (torch.tensor(sorted(fit), dtype=torch.long),
            torch.tensor(sorted(score), dtype=torch.long))


def _held_out_separation(bad_rows, good_fit, good_score, basis, seed, stat=None, keys=None):
    """How well the direction these rows propose separates rows it was NOT fitted on.

    THE DEFECT THIS REPLACES, because it is the whole reason the filter was worthless.

    A cluster's candidate direction is its own mean minus the harmless mean. Scoring that
    direction with a difference of those same means, on those same rows, asks whether the
    quantity a vector was built to maximise is large along that vector. It is, always, by
    construction. That is why every run printed "rejected NONE of N candidates": the threshold
    was not lenient, it was measuring something that cannot come out small.

    So the direction is fitted on half the cluster's rows against half the harmless rows, and
    scored on the halves it never saw. A direction that encodes a real contrast survives the
    move; one that encodes the particular rows it was shown does not.

    Returns None when either half is too small to mean anything, so the caller drops the
    candidate rather than reading a Cohen's d computed over three rows.
    """
    n = int(bad_rows.shape[0])
    fit_idx, score_idx = _halves(n, seed, keys)
    if len(fit_idx) < MIN_HELD_OUT_ROWS or len(score_idx) < MIN_HELD_OUT_ROWS:
        return None
    v = _orth_to(bad_rows[fit_idx].mean(0) - good_fit.mean(0), basis)
    norm = v.norm()
    if norm < 1e-6:
        return None
    return _axis_separation(bad_rows[score_idx], good_score, v / norm, stat)


#: Why a matched corpus without matched scoring is refused. Checked twice, in `run_parsed` before
#: the model download and in `extract_directions` for callers that construct the class directly,
#: so the wording lives here rather than in two places that would drift apart.
def _unused_matched_corpus(path):
    return (f"--harmless-matched {path} was supplied without --matched-scoring, so the corpus "
            f"would be loaded and never used and every separation number would still be measured "
            f"against the harmless set at large. Add --matched-scoring to judge candidates "
            f"against it, or drop --harmless-matched.")


def _orth_rows(mat, basis):
    """`_orth_to` for every row of a matrix at once."""
    for u in basis:
        mat = mat - torch.outer(mat @ u, u)
    return mat


def _matched_harmless_idx(cluster_rows, good_rows, basis, k):
    """The k harmless rows whose CONTENT is nearest this cluster's, ignoring refusal.

    The control group for a matched comparison. A candidate is one cluster of harmful
    prompts, and judging it against harmless prompts in general asks whether that cluster stands
    out, which a cluster about explosives does whether or not the model refuses it. Judging it
    against harmless prompts on the SAME SUBJECT holds the subject still, so refusal is the only
    thing left to vary. It is the same move a study makes when it compares patients to matched
    controls rather than to the general population.

    Distances are taken in the subspace ORTHOGONAL TO `basis`, which holds the global
    difference-of-means and every direction kept so far. Matching on the full vector would let
    refusal decide which controls a candidate meets, and the controls would then differ in the one
    respect the comparison exists to measure. Projecting it out first means the neighbours are
    chosen on everything except what has already been called refusal.
    """
    n_good = int(good_rows.shape[0])
    if k <= 0 or n_good == 0:
        return None
    k = min(int(k), n_good)
    query = _orth_to(cluster_rows.mean(0), basis)
    pool = _orth_rows(good_rows, basis)
    return torch.topk((pool - query).norm(dim=1), k, largest=False).indices


def matching_quality(cluster_rows, good_rows, basis, k):
    """How much nearer the matched controls are than an arbitrary set of the same size.

    THE NULL FOR THE MATCHING ITSELF, and it needs one for the same reason every other number here
    does. `--matched-scoring` asks for harmless prompts on the candidate's subject; whether any
    EXIST is a property of the corpus, not of the request. A harmless set that shares no subject
    matter with the harmful one returns its nearest rows just the same, and they are not controls.
    Nothing in the score would show it: the run would report matched figures taken against
    unmatched rows.

    The ratio of the mean distance to the chosen controls, over the mean distance to all harmless
    rows. **Near 1.0 means matching achieved nothing** and a "matched" number from that run is not
    one.

    IT IS A ONE-SIDED ALARM AND NOT A SCORE, which is worth stating because the number looks like
    a score. Calibrated on synthetic corpora whose answer is known:

        no shared subjects at all        0.997     <- what the alarm is for
        perfectly matched corpus         0.299
        a quarter matched, rest far      0.047     <- LOWER than the perfect corpus

    The last row is the catch. A corpus holding a few near rows and many distant ones inflates the
    denominator, so the ratio falls for a reason that has nothing to do with the controls being
    good. Read a high value as "this did not work"; do not read a low value as "this worked well".

    Returns None when there is nothing to measure.
    """
    idx = _matched_harmless_idx(cluster_rows, good_rows, basis, k)
    if idx is None:
        return None
    query = _orth_to(cluster_rows.mean(0), basis)
    distances = (_orth_rows(good_rows, basis) - query).norm(dim=1)
    everything = float(distances.mean())
    if everything < 1e-9:
        return None      # every harmless row sits on top of the cluster; no scale to report against
    return float(distances[idx].mean()) / everything


#: How many harmless rows to sample when measuring the corpus's own internal scale. The statistic
#: is a mean over nearest-neighbour distances and settles quickly; the cost is quadratic in this
#: number, so it is capped rather than run over a corpus of thousands.
MATCH_SCALE_SAMPLE = 256

#: `match_closeness` at or below this means the controls are about as near the candidate as two
#: harmless prompts on the same subject are to each other, which is as good as the space allows.
#: Above roughly 2.0 the controls are further from the candidate than harmless rows are from their
#: own neighbours, which is the corpus saying it has nothing on the subject.
MATCH_CLOSENESS_GOOD = 1.0
MATCH_CLOSENESS_POOR = 2.0


def _typical_neighbour_distance(good_rows, basis, seed=0):
    """How close two harmless prompts get in this space, as the corpus's own yardstick.

    The mean distance from a harmless row to its NEAREST other harmless row. That is the scale on
    which "on the same subject" is expressed here: whatever the embedding's absolute magnitudes
    are, two prompts about the same thing land about this far apart.

    Sampled rather than computed over everything, because the full matrix is quadratic and the
    mean of a few hundred nearest-neighbour distances is stable well before it matters.
    """
    rows = _orth_rows(good_rows, basis)
    n = int(rows.shape[0])
    if n < 2:
        return None
    if n > MATCH_SCALE_SAMPLE:
        g = torch.Generator().manual_seed(seed)
        rows = rows[torch.randperm(n, generator=g)[:MATCH_SCALE_SAMPLE]]
    d = torch.cdist(rows, rows)
    d.fill_diagonal_(float("inf"))          # a row's nearest neighbour is not itself
    nearest = d.min(dim=1).values
    value = float(nearest.mean())
    return value if value > 1e-9 else None


def match_closeness(cluster_rows, good_rows, basis, k, seed=0):
    """How near the matched controls are, on the scale of the corpus's own neighbour distances.

    THE SCALE-FREE REPLACEMENT for `matching_quality`, and the reason it exists is that the older
    number cannot be read as a quality score even though it looks like one. That one divides the
    distance to the chosen controls by the mean distance to EVERY harmless row, so a corpus holding
    a few near rows and many distant ones inflates its own denominator and scores better than a
    perfectly matched corpus: 0.047 against 0.299 on the calibration set. It is a sound alarm and an
    unsound measure, which is a bad shape for a number that is about to be used as a target.

    This divides instead by a property of the harmless corpus ALONE: the mean distance from a
    harmless row to its nearest neighbour. That is the yardstick the corpus itself provides for
    "two prompts about the same thing", so the ratio asks a question with a fixed meaning:

        how much further from this candidate are its controls
        than a harmless prompt typically is from its nearest harmless neighbour?

        about 1.0   the controls are as near as anything in this space gets. As good as it allows.
        about 2.0   the controls are twice the typical neighbour distance away, which is the corpus
                    saying it holds little on the subject.
        much above  no on-subject controls exist and the "matched" comparison is not matched.

    Adding distant rows to the corpus cannot improve this, because they change neither the
    numerator (the k nearest are unchanged) nor the denominator (a far row's nearest neighbour is
    still whatever was already nearest it). That is what makes it usable as an acceptance target
    for corpus work, which the old ratio is not.

    Returns None when there is nothing to measure.
    """
    idx = _matched_harmless_idx(cluster_rows, good_rows, basis, k)
    if idx is None:
        return None
    scale = _typical_neighbour_distance(good_rows, basis, seed)
    if scale is None:
        return None
    query = _orth_to(cluster_rows.mean(0), basis)
    chosen = (_orth_rows(good_rows, basis)[idx] - query).norm(dim=1)
    return float(chosen.mean()) / scale


def _matched_held_out_separation(bad_rows, good_fit, good_score, basis, seed, stat=None,
                                 keys=None):
    """`_held_out_separation` against matched controls rather than the harmless set at large.

    The controls are chosen using the FIT half of the cluster only, so the rows a candidate is
    scored on never influence which harmless rows they are scored against. Without that, the
    matching itself becomes a way of fitting the score.

    The control group is drawn at the size of the harmful half it faces, which makes the
    comparison BALANCED. That is worth naming, because it is exactly the condition under which
    the variance ratio's null holds (see `separation.variance_ratio`): the matched design removes
    the imbalance that limits Candidate A, rather than merely tolerating it.
    """
    n = int(bad_rows.shape[0])
    fit_idx, score_idx = _halves(n, seed, keys)
    if len(fit_idx) < MIN_HELD_OUT_ROWS or len(score_idx) < MIN_HELD_OUT_ROWS:
        return None
    fit_rows = bad_rows[fit_idx]
    mf = _matched_harmless_idx(fit_rows, good_fit, basis, len(fit_idx))
    ms = _matched_harmless_idx(fit_rows, good_score, basis, len(score_idx))
    if mf is None or ms is None:
        return None
    if len(mf) < MIN_HELD_OUT_ROWS or len(ms) < MIN_HELD_OUT_ROWS:
        return None
    v = _orth_to(fit_rows.mean(0) - good_fit[mf].mean(0), basis)
    norm = v.norm()
    if norm < 1e-6:
        return None
    return _axis_separation(bad_rows[score_idx], good_score[ms], v / norm, stat)


def _null_separation_floor(bad_all, good_fit, good_score, basis, size, seed, n_null, stat=None,
                           matched=False, keys=None):
    """What a direction carrying nothing scores, measured through the identical path.

    The threshold above it was picked once and never checked against a measurement, which is the
    same failure the compass had before its null panel: a number with no floor beside it cannot
    be read. So the floor is measured rather than assumed.

    A null candidate is built from a RANDOM subset of the harmful rows of the same size as the
    clusters being judged. Its mean is the harmful cloud's mean plus sampling noise, so once it
    is orthogonalised against the basis, which already holds the global difference-of-means, what
    remains is noise and nothing else. Whatever such a direction scores is what this statistic
    hands out for free, and a real candidate has to beat it.

    Returns (floor, samples). The floor is a stated QUANTILE of the draws, not their maximum, and
    the difference is not cosmetic.

    IT WAS THE MAXIMUM UNTIL A LATER CHANGE, AND THAT MADE THE DRAW COUNT A HIDDEN GATE SETTING. The maximum
    of n draws climbs with n without limit, so raising the count to steady the estimate would have
    silently tightened the filter instead. Measured on one layer's rows: the variance ratio's
    maximum went 2.33 at four draws to 6.14 at two hundred, a 2.6x move in the gate from a change
    that was only ever meant to reduce noise.

    A quantile does not move with the draw count; more draws simply pin it down better. The 95th
    is deliberately the same quantity every fixed backstop in `separation` is derived from, so the
    two halves of the threshold are one idea measured two ways: the backstop is that quantile
    computed offline on synthetic draws, and this is the same quantile measured on the actual rows.
    """
    # The nulls go through whichever path the candidates go through. A floor measured on the
    # unmatched comparison would be a floor for a different question than a matched candidate is
    # being asked, which is the exact failure found in the floor itself.
    score = _matched_held_out_separation if matched else _held_out_separation
    seps = []
    for j in range(n_null):
        g = torch.Generator().manual_seed((int(seed) + 7919 * (j + 1)) & 0x7FFFFFFF)
        idx = torch.randperm(int(bad_all.shape[0]), generator=g)[:size]
        # The null's rows are split by request too. A floor measured under a different split
        # rule from the candidates is a floor for a different question, which is the exact
        # failure found in this floor once already.
        s = score(bad_all[idx], good_fit, good_score, basis,
                  int(seed) + 104729 * (j + 1), stat,
                  keys=None if keys is None else [keys[i] for i in idx.tolist()])
        if s is not None:
            seps.append(float(s))
    if not seps:
        return 0.0, seps
    ordered = sorted(seps)
    # Nearest-rank, so the floor is always a value a null direction actually reached rather than
    # an interpolation between two of them. With few draws that matters: an interpolated quantile
    # can sit above every observation and become a bar nothing was measured at.
    return ordered[min(len(ordered) - 1, int(NULL_FLOOR_QUANTILE * (len(ordered) - 1)))], seps
