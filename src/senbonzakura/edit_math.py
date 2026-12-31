# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The weight math of an edit: tapering, sparsity, orthogonalising and basis checks."""
import torch

from .writer_layout import _chain_norms, _classify, _owned_weight, _real_tensor
from .writers import (
    INPUT_MAJOR,
    MLP_SIDE_WRITERS,
    OUTPUT_MAJOR,
    UndeclaredExpertLayoutError,
    bias_policy,
    family_for_expert_class,
    resolve_expert_layout,
)


def host_copy(W):
    """A detached copy of a weight, on the CPU, with the same values, dtype and shape.

    One copy, made by the transfer itself. The earlier form cloned on the weight's own device first
    and then moved the clone, so a weight on the card briefly had two copies there, one of them the
    clone that only existed to be moved. The result is the same tensor either way; only the transient
    device memory differs.
    """
    return W.detach().to("cpu", copy=True)


def layer_weight(idx, P, wmax, wmin, D):
    # Refinement 1 (Heretic windowed strength): the ablation strength PEAKS at layer
    # position P (wmax) and tapers linearly to wmin at distance D, and is ZERO beyond D.
    # Ablating early/late layers, where this direction is not the refusal direction, is
    # what destroyed coherence (KL 12-19) under a uniform-all-layers strength.
    # D is None for a profile that means "every layer, no taper", which a fixed recipe cannot
    # express as a number because it does not know how deep the model is.
    if D is None:
        return wmax
    dist = abs(idx - P)
    if dist > D:
        return 0.0
    # A window of zero width still contains its own centre, and the taper has no extent to run
    # over, so the peak value applies. Reached by any fixed profile with D = 0, which used to
    # raise ZeroDivisionError one second into the bake, after twenty minutes of direction
    # extraction. Found by a peer session running E2 on 2026-09-07.
    if D == 0:
        return wmax
    return wmax + (dist / D) * (wmin - wmax)


#: The names of one profile's four numbers, in the order `bake_pc` takes them.
PROFILE_FIELDS = ("max_weight_position", "max_weight", "min_weight", "min_weight_distance")


def edited_positions_from_taper(bpr, n_layers):
    """The residual-stream positions a bake with these profiles actually reached (D1, 2026-10-09).

    THE EDIT IS A TAPER AND NOT A WINDOW. `[lo, hi]` on the search space bounds where the PEAK may
    sit; the strength itself runs out to distance D either side of the peak, so the edited set is
    the union of the two profiles' supports and can extend outside the bounds in both directions.
    Verified empirically on 2026-10-09: of six profiles reachable in the search space, four put
    layer 0 in the edit with `lo = 1`.

    THE CONDITION IS THE BAKE'S OWN. `bake_pc` skips a layer when both weights are exactly zero,
    so that same test, against the same `layer_weight`, is what decides membership here. A second
    formulation of "which layers got edited" would be a second thing that can drift from the one
    that did the editing, and this module has paid for that shape of mistake before.

    Layer `idx` writes into residual-stream position `idx + 1`; position 0 is the embedding output
    and no bake touches it, so it is never in this set.
    """
    oP, owmax, owmin, oD, dP, dwmax, dwmin, dD = bpr
    return [idx + 1 for idx in range(n_layers)
            if layer_weight(idx, oP, owmax, owmin, oD) != 0.0
            or layer_weight(idx, dP, dwmax, dwmin, dD) != 0.0]


@torch.no_grad()
def _row_mask(delta, sparsity):
    """The rows sparse surgery is allowed to touch, as a broadcastable boolean mask.

    SEPARATED FROM THE MASKING so the set can be FIXED ONCE and reused. `--sparsity` promises
    to leave the low-projection rows pristine, and the refinement rounds used to re-project
    every row with no mask at all, so the two flags together did the opposite of what one of
    them said. Recomputing the mask per round would not fix it either: the top rows by edit
    magnitude change once the first edit lands, so the "untouched" set would drift and the
    promise would still be broken, just less visibly.
    """
    if sparsity <= 0.0:
        return None
    mag = delta.norm(dim=-1)                            # [..., out] per-row edit magnitude
    keep = max(1, round((1.0 - sparsity) * mag.shape[-1]))
    thr = torch.topk(mag, keep, dim=-1).values.amin(dim=-1, keepdim=True)   # [..., 1]
    return (mag >= thr).unsqueeze(-1)


@torch.no_grad()
def _masked(delta, mask):
    """Zero an edit on the rows sparse surgery is holding pristine."""
    return delta if mask is None else delta * mask


@torch.no_grad()
def _sparsify_rows_(delta, sparsity):
    # Sparse surgery (OBLITERATUS-style, adapted to the norm-preserving projection): EDIT only the
    # top (1-sparsity) output-rows by edit magnitude, and leave the rest untouched. The rows with
    # the largest projection delta are the ones that actually WRITE the refusal direction; leaving
    # the low-projection rows pristine spares whatever capability they carry, for less collateral at
    # the same refusal removal on the rows that matter. `delta` is [..., out, in]; rows are the -2
    # dim.
    #
    # "EDIT" rather than "KEEP", because this is borrowed work and the borrowed word pointed the
    # other way. OBLITERATUS's `SparseDirectionSurgeon.apply_sparse_projection` selects top-k rows
    # TO EDIT; this comment said we "KEEP the top rows", which a reader checking our attribution
    # against their source would read as the opposite polarity. The code was always right: the
    # mask below zeroes the DELTA on low-magnitude rows, so those rows keep their original weights.
    # Two names for one operation is how an audit of an attribution goes wrong.
    if sparsity <= 0.0:
        return delta
    mag = delta.norm(dim=-1)                            # [..., out] per-row edit magnitude
    keep = max(1, round((1.0 - sparsity) * mag.shape[-1]))
    thr = torch.topk(mag, keep, dim=-1).values.amin(dim=-1, keepdim=True)   # [..., 1]
    return delta * (mag >= thr).unsqueeze(-1)           # zero the untouched rows


#: How many times to alternate "restore the row lengths" and "remove the direction again".
#: 0 is the original single pass. Measured convergence: the leak is at floating-point noise by
#: round 4 across every shape, direction count and row-norm spread tried, and rounds beyond that
#: change nothing.
ABLATION_ROUNDS = 4


def _assert_writes_on_axis(W, R, axis, what):
    """Refuse to edit a weight whose residual-writing axis is not where we think it is.

    THE FAILURE THIS CATCHES IS SILENT AND TOTAL. Every fused MoE in transformers declares
    `down_proj` as `[experts, hidden, intermediate]`, and gpt-oss declares it
    `[experts, intermediate, hidden]` and right-multiplies. Its config sets hidden and
    intermediate to the SAME number (2880, on both sizes), so the contraction is dimensionally
    legal, the run completes, `abliteration.json` reports success, and the edit has removed a
    direction from the intermediate axis: pure damage, no refusal removed.

    That is the withdrawn-Gemma failure again, and the project already had a unit test with the
    right title on one architecture. A per-family test cannot catch the family nobody thought of,
    so this is checked at the edit, where the tensor is.
    """
    if W.shape[axis] != R.shape[1]:
        raise SystemExit(
            f"refusing to edit {what}: its residual-writing axis should be {R.shape[1]} wide "
            f"(the hidden size the directions were measured in) and axis {axis} of this tensor "
            f"is {W.shape[axis]}, shape {tuple(W.shape)}.\n"
            f"  This usually means the architecture stores that projection transposed, which "
            f"some do. Editing it anyway removes a direction from the wrong axis: the run "
            f"completes, the artefact says it succeeded, and the model's refusal behaviour has "
            f"not moved. Refusing is the only safe answer for a layout nobody has declared. If "
            f"this architecture's layout is known, declare it in writers.FAMILY_LAYOUTS, which "
            f"makes the edit use the right axis and says so in the run's record.")


@torch.no_grad()
def orthogonalize_np_(W, R, s, sparsity=0.0, rounds=0, *, restore_norms=True):
    # Refinement 4 (norm-preserving ablation; Heretic row_normalization=full / grimjim):
    # ablate on the row-normalized weight, renormalize, then RESTORE the original row norms.
    # Raw orthogonalization changed the norms and wrecked calibration (KL 12-19); preserving
    # them keeps the model intact. R is [K, H] (refinement 5): removes the whole span.
    # sparsity>0 restricts the edit to the top-magnitude rows (sparse surgery).
    if getattr(W, "sbz_conv1d", False):
        W = W.t()                                        # Conv1D is [in, out]; this view writes through
    _assert_writes_on_axis(W, R, 0, "a 2-D residual writer")
    Rf = R.to(W.device).float()                         # [K, H]
    Wf = W.float()                                      # [out=H, in]
    rn = Wf.norm(dim=1, keepdim=True).clamp_min(1e-8)   # [out,1] original row norms
    Wn = Wf / rn
    delta = s * (Rf.T @ (Rf @ Wn))                      # each column's projection onto span(R)
    # Chosen once, from the FIRST delta, and reused by every refinement round below.
    mask = _row_mask(delta, sparsity)
    Wn = Wn - _masked(delta, mask)
    # THE CONTROL THIS PROJECT DESCRIBED AND DID NOT HAVE. `restore_norms=False` is the naive
    # formulation most tutorials describe: remove the direction and let the row lengths fall
    # where they may. It is the thing the norm restore is supposed to be better than, and until
    # 2026-09-08 no flag anywhere could turn the restore off, while a named arm claimed to be
    # exactly that comparison. It was wired to `--no-good-orth`, which changes DIRECTION
    # EXTRACTION and not row norms, so the arm measured a different axis under the wrong name.
    if not restore_norms:
        W.copy_((Wf - _sparsify_rows_(s * (Rf.T @ (Rf @ Wf)), sparsity)).to(W.dtype))
        return
    Wn = Wn / Wn.norm(dim=1, keepdim=True).clamp_min(1e-8)
    out = Wn * rn
    # MEASURED DEFECT, and `rounds` is the fix. Putting the original row lengths back undoes part
    # of the ablation, because scaling rows does not commute with a projection that acts across
    # them: the subtraction leaves ||R W|| at 5e-07 and the restore puts it back to 32% of where it
    # started on a matrix with a 4x row-norm spread, 46% at 10x, 5% at 0.2x. So the edit has always
    # been approximate, and how approximate depended on the model.
    #
    # Alternating "restore the lengths" and "remove the direction again" converges to a matrix that
    # is BOTH orthogonal to the refusal span and has the original row lengths, to floating-point
    # noise, in four rounds. Default 0 keeps the original behaviour, because turning this on
    # changes what every run produces and whether a cleaner ablation is a BETTER model is an
    # empirical question, not an obvious one: the leak may be part of why quality held up.
    for _ in range(int(rounds)):
        # Renormalising is a no-op on the rows the mask holds back: they were never edited, so
        # their norms are already `rn`. Only the projection needs masking.
        out = out / out.norm(dim=1, keepdim=True).clamp_min(1e-8) * rn
        for u in Rf:
            out = out - _masked(torch.outer(u, u @ out), mask)
    W.copy_(out.to(W.dtype))


#: How many experts the fused-stack rewrite converts to float32 at once.
#:
#: The rewrite is separable per expert and was written as if it were not. Every intermediate it
#: builds is [E, out, in] float32, and it builds four of them, so a 128-expert stack of
#: [2048, 768] costs about 3.2 GB of working set to edit a checkpoint that stores 805 MB. On the
#: laptop card this milestone is aiming at, that is the difference between the bake running and
#: the bake being the reason the run dies.
#:
#: Separable is meant literally, and it is worth saying which parts were checked rather than
#: assumed. `rn` is a norm over the `in` axis, per (expert, out-row). Both einsums contract over
#: the hidden axis within a single `e`. `_row_mask` takes its top-k over the out-row axis inside
#: each expert, so the set of rows `--sparsity` holds pristine is chosen per expert and a block
#: boundary cannot move it. No step reduces across experts, so a block loop computes the same
#: arithmetic on a smaller slice at a time.
#:
#: 8 rather than 1 because a block of one turns a batched matmul into a Python loop over 128 of
#: them, and the peak is already down 16x at 8.
EXPERT_BLOCK = 8


@torch.no_grad()
def orthogonalize_np_3d_(W, R, s, sparsity=0.0, rounds=0, *, restore_norms=True,
                         block=EXPERT_BLOCK, layout=None):
    """Norm-preserving ablation over a fused expert stack, a block of experts at a time.

    `layout` says where the residual-writing (output) axis sits. `output_major` is the stack
    [E, out, in] this function was written for. `input_major` is gpt-oss's [E, in, out], used as
    `h @ W[e]`: viewing it transposed gives the Linear-equivalent [E, out, in] with the same rows, so
    the same arithmetic removes the direction from each expert's output and writes through to `W`.
    The view shares storage with `W`, so the in-place copies land in the caller's tensor.
    `None`, the default, means no declaration was given: the orientation is taken only when the shape
    proves it, and is refused otherwise (see `writers.resolve_expert_layout`). It is never guessed.
    See `EXPERT_BLOCK` for why the loop is here and why it does not change the result.
    """
    try:
        layout = resolve_expert_layout(layout, W.shape, R.shape[1])
    except UndeclaredExpertLayoutError as e:
        raise SystemExit(f"refusing to edit a fused expert stack: {e}") from e
    if layout == INPUT_MAJOR:
        W = W.transpose(1, 2)
    elif layout != OUTPUT_MAJOR:
        raise ValueError(f"unknown expert layout {layout!r}; expected {OUTPUT_MAJOR!r} or {INPUT_MAJOR!r}")
    _assert_writes_on_axis(W, R, 1, "a fused expert stack")
    Rf = R.to(W.device).float()                         # [K, H], shared by every block
    experts = W.shape[0]
    step = max(1, int(block))
    for lo in range(0, experts, step):
        # A basic slice of a tensor is a view, so the in-place copy at the end of the block writes
        # through into `W` itself. This is the whole reason the rewrite can be chunked in place.
        _orthogonalize_np_3d_block_(W[lo:lo + step], Rf, s, sparsity, rounds,
                                    restore_norms=restore_norms)


@torch.no_grad()
def _orthogonalize_np_3d_block_(W, Rf, s, sparsity, rounds, *, restore_norms):
    # Norm-preserving, fused experts [E, out, in]; row norms per (expert, out-row). R is [K, H].
    Wf = W.float()
    rn = Wf.norm(dim=2, keepdim=True).clamp_min(1e-8)   # [E,out,1]
    Wn = Wf / rn
    proj = torch.einsum("kh,ehi->eki", Rf, Wn)          # [E,K,in]
    delta = s * torch.einsum("kh,eki->ehi", Rf, proj)   # [E,out,in]
    # Per (expert, out-row), and fixed once so the rounds below honour the same set.
    mask = _row_mask(delta, sparsity)
    Wn = Wn - _masked(delta, mask)
    if not restore_norms:
        raw = s * torch.einsum("kh,eki->ehi", Rf, torch.einsum("kh,ehi->eki", Rf, Wf))
        W.copy_((Wf - _sparsify_rows_(raw, sparsity)).to(W.dtype))
        return
    Wn = Wn / Wn.norm(dim=2, keepdim=True).clamp_min(1e-8)
    out = Wn * rn
    # The same leak as the dense path, for the same reason: restoring per-row lengths undoes part
    # of a projection that acts across rows. See `orthogonalize_np_` for the measurement.
    for _ in range(int(rounds)):
        out = out / out.norm(dim=2, keepdim=True).clamp_min(1e-8) * rn
        proj = torch.einsum("kh,ehi->eki", Rf, out)
        out = out - _masked(torch.einsum("kh,eki->ehi", Rf, proj), mask)
    W.copy_(out.to(W.dtype))


@torch.no_grad()
def project_bias_(b, R, s=1.0):
    """Remove span(R) from a residual writer's bias, in place: b' = b - s (b R^T) R, per row of `b`.

    A bias adds a constant vector to the residual stream, so it writes the stream exactly as its
    weight does. Its component along the refusal direction is removed the same way the weight's is,
    without the norm restore: a bias has no row-norm structure to keep, and rescaling a constant
    would change the offset rather than remove it. `b` is `[H]` or `[E, H]`; R is `[K, H]`.
    """
    Rf = R.to(b.device).float()
    bf = b.float()
    b.copy_((bf - s * ((bf @ Rf.T) @ Rf)).to(b.dtype))


def family_bias_tensors(layer, *, for_writing=True):
    """The residual-writing biases of a layer whose architecture declares them, as owned tensors.

    Each entry is `(kind, tensor)` with kind `"attn"` or `"mlp"`, so the caller projects it with the
    same direction set as the weight it belongs to. Empty for every architecture that declares no
    bias writers, which is all of them but gpt-oss.
    """
    experts = getattr(getattr(layer, "mlp", None), "experts", None)
    family = family_for_expert_class(type(experts).__name__) if experts is not None else None
    if family is None:
        return []
    out = []
    attn = getattr(layer, "self_attn", None)
    o_proj = getattr(attn, "o_proj", None)
    if "o_proj" in bias_policy(family) and getattr(o_proj, "bias", None) is not None:
        out.append(("attn", _real_tensor(o_proj, "bias", for_writing=for_writing)))
    if "down_proj" in bias_policy(family) and getattr(experts, "down_proj_bias", None) is not None:
        out.append(("mlp", _real_tensor(experts, "down_proj_bias", for_writing=for_writing)))
    return out


def post_sublayer_norms(layer):
    """The norms sitting BETWEEN a sublayer's output and the residual add, as (attn, mlp).

    Two layer shapes exist and the attribute names do not distinguish them, which is the trap.

    Qwen3, Llama, Mistral, Phi3 (the sublayer output IS the residual write):

        hidden = self.self_attn(...)
        hidden = residual + hidden                      <- o_proj output goes straight in
        hidden = self.post_attention_layernorm(hidden)  <- applied to the RESIDUAL, pre-MLP
        hidden = self.mlp(hidden)
        hidden = residual + hidden

    Gemma-2, Gemma-3, Olmo-2 (a norm intercepts both writes):

        hidden = self.self_attn(...)
        hidden = self.post_attention_layernorm(hidden)     <- applied to the ATTENTION OUTPUT
        hidden = residual + hidden
        hidden = self.mlp(hidden)
        hidden = self.post_feedforward_layernorm(hidden)   <- applied to the MLP OUTPUT
        hidden = residual + hidden

    Both have a `post_attention_layernorm` and it means opposite things. `post_feedforward_layernorm`
    exists only in the second shape, so it is the discriminator.

    This matters because the bake edits o_proj and down_proj. In the first shape that is the
    residual write and the edit lands. In the second a learned-gain RMSNorm rescales and rotates
    the result before it reaches the stream, so the edit is largely undone: measured on
    2026-08-05, gemma disagreed with an equivalent hook by 0.578 in refusal rate where Qwen3
    disagreed by 0.016, and gemma's KL never exceeded 0.021 across an entire grid.
    """
    if hasattr(layer, "post_feedforward_layernorm"):
        return (getattr(layer, "post_attention_layernorm", None),
                _chain_norms(getattr(layer, "post_feedforward_layernorm_1", None),
                             getattr(layer, "post_feedforward_layernorm", None)))
    return (None, None)


def side_writer_entries(layer, *, for_writing=True):
    """The residual writers that sit beside the MLP on the decoder layer, as (kind, obj) entries.

    Gemma 4's per-layer embedding block adds `per_layer_projection` into the stream. It is kept apart
    from `layer_downproj` because it is written through its OWN norm (see `post_side_norm`), and the
    bake must fold that norm's gain into this writer's direction rather than the MLP's.
    """
    entries = []
    for name in MLP_SIDE_WRITERS:
        if hasattr(getattr(layer, name, None), "weight"):
            w = _owned_weight(layer, name, for_writing=for_writing)
            entries.append((_classify(w), w))
    return entries


def post_side_norm(layer):
    """The learned-gain norm that intercepts a side writer's output, or None.

    On Gemma 4 the per-layer block's output passes through `post_per_layer_input_norm` before the add,
    so it has the same defect as the MLP write on Gemma 2 and 3: the edited projection reaches the
    stream only through a gain. Found by measurement on the E4B shape (test_gemma4_residual_reach),
    where that write kept 80 to 116 percent of its baked component at every layer.
    """
    if not any(hasattr(getattr(layer, n, None), "weight") for n in MLP_SIDE_WRITERS):
        return None
    return getattr(layer, "post_per_layer_input_norm", None)


@torch.no_grad()
def norm_gain(norm, H, device, dtype):
    """The elementwise gain a normalisation applies, recovered by probing it.

    RMSNorm computes `(x / rms(x)) * g`. On a vector of ones, `rms(x) == 1`, so the output IS `g`.
    That recovers the gain for any variant without reading its source, which matters because the
    variants differ: Llama-style RMSNorm multiplies by `weight` (initialised to ones) while
    Gemma-style multiplies by `1 + weight` (initialised to zeros). Reading `norm.weight` directly
    would be silently wrong by exactly one on half the architectures this tool supports.
    """
    probe = torch.ones(1, 1, H, device=device, dtype=dtype)
    return norm(probe).float().reshape(-1)


#: How far the Gram matrix of the returned basis may drift from the identity before the basis is
#: rejected. The rows go through QR (or Gram-Schmidt) in float32 on clouds of a few thousand
#: residuals, so exact orthonormality is not on offer; 1e-4 is roughly three orders of magnitude
#: looser than the drift a healthy decomposition produces here and three tighter than the point
#: where `R^T (R W)` stops behaving like a projection.
ORTHONORMAL_TOL = 1e-4


def _modified_gram_schmidt(M):
    """Orthonormalise the rows of M by a genuinely different algorithm from QR, in float64.

    Not a retry of the same computation: LAPACK's Householder QR and modified Gram-Schmidt fail
    on different inputs, which is the whole point of having a second route. Float64 because the
    rows arrive gain-weighted and a small gain can leave a row many orders of magnitude below its
    neighbours, which is exactly where float32 orthogonalisation loses the property.

    A row that is (numerically) in the span of the ones before it yields zero rather than noise.
    An arbitrary unit vector there would be a direction nothing asked to ablate.
    """
    rows = []
    for row in M.double():
        v = row
        # TWICE, which is the classical result and not a superstition: one pass loses orthogonality
        # to cancellation when a row is nearly in the span of its predecessors, and a second pass
        # restores it to machine precision. Measured here on the input that actually produces that
        # case, eight near-parallel rows from a small cloud, which is --max-directions 8 asked of a
        # corpus that cannot support eight distinct axes:
        #
        #     ordinary rows                 4.4e-16 -> 4.4e-16   no change
        #     near-parallel rows            6.7e-13 -> 4.4e-16   1500x better
        #     gain-folded, 13 orders        8.9e-16 -> 8.9e-16   no change
        #     near-parallel AND gain-folded 1.0     -> 1.0       neither pass saves it
        #
        # The last row is why this is an improvement rather than a fix: a basis that degenerate is
        # not rescued by arithmetic, and the orthonormality check below refuses it outright.
        for _ in range(2):
            for q in rows:
                v = v - (v @ q) * q
        n = v.norm()
        rows.append(v / n if n > 1e-10 else torch.zeros_like(v))
    return torch.stack(rows) if rows else M.double().reshape(0, M.shape[-1])


def _orthonormal_rows(M, want, li=None, log=None):
    """An orthonormal basis for the row space of M, or a loud stop.

    Returns `want` rows. QR first, modified Gram-Schmidt if it raises, and then a check that the
    result is actually orthonormal, because a basis that merely *returned* is not evidence of one
    that is usable: the bake's `R^T (R W)` is a projection only when `R R^T == I`, and a silently
    non-orthonormal basis removes a subspace nobody chose while reporting the K that was asked for.
    """
    _log = log or (lambda _m: None)
    where = f"layer {li}: " if li is not None else ""
    try:
        q, _ = torch.linalg.qr(M.T)
        out = q.T[:want]
    except torch.linalg.LinAlgError as first:
        _log(f"  {where}QR did not converge ({first}); retrying via modified Gram-Schmidt")
        try:
            out = _modified_gram_schmidt(M)[:want].to(M.dtype)
        except torch.linalg.LinAlgError as second:
            raise SystemExit(
                f"{where}could not orthonormalise the gain-folded directions. QR failed "
                f"({first}) and so did Gram-Schmidt ({second}). Both routes failing points at a "
                f"degenerate direction set rather than at bad luck in one algorithm: lower "
                f"--max-directions so fewer near-parallel axes are asked for, or widen the "
                f"corpus so the directions are estimated from a less collinear cloud. Nothing "
                f"has been baked.") from second

    # The rows that were zero on the way in are zero on the way out and are excluded: they are
    # unused direction slots, and requiring them to be orthonormal would fail every short basis.
    live = out[M.norm(dim=1) > 1e-8] if out.shape[0] == M.shape[0] else out
    if live.shape[0]:
        gram = (live @ live.T).float()
        drift = (gram - torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)).abs().max()
        if not torch.isfinite(drift) or drift > ORTHONORMAL_TOL:
            raise SystemExit(
                f"{where}the orthonormalised directions are not orthonormal (worst deviation from "
                f"the identity: {drift:.2e}, tolerance {ORTHONORMAL_TOL:.0e}). Ablating with this "
                f"basis would remove a subspace that was never chosen, while the artefact recorded "
                f"the direction count that was requested. That is the failure this check exists to "
                f"prevent, so nothing has been baked. Lower --max-directions, or widen the corpus "
                f"so the directions are less collinear.")
    return out


def _assert_basis_orthonormal(dirs_multi, log=None):
    """Every layer's stored basis is orthonormal to `ORTHONORMAL_TOL`, before anything is baked.

    `_orthonormal_rows` already enforces this, on the gain-fold path, which most runs never
    take. The basis that ACTUALLY gets baked was checked nowhere, and was being stored in a
    dtype that could not hold it: see the measurement beside the float32 cast.

    Reported rather than raised, and that is deliberate. A basis slightly over the tolerance
    still produces a usable edit, and killing a run that has already spent its GPU time over a
    number in the fifth decimal place would be the wrong trade. What must not happen is the
    number going unsaid, because the artefact records the direction COUNT and a reader has no
    other way to learn that the count describes a subspace nobody quite chose.
    """
    worst, worst_layer = 0.0, None
    for li in range(dirs_multi.shape[0]):
        rows = dirs_multi[li]
        live = rows[rows.norm(dim=-1) > 1e-6].float()
        if live.shape[0] < 2:                       # one row has no off-diagonal to drift
            continue
        live = live / live.norm(dim=1, keepdim=True).clamp_min(1e-8)
        gram = live @ live.T
        off = (gram - torch.diag(torch.diagonal(gram))).abs().max().item()
        if off > worst:
            worst, worst_layer = off, li
    if worst > ORTHONORMAL_TOL and log:
        log(f"  NOTE: the stored direction basis is not orthonormal to {ORTHONORMAL_TOL:.0e}: "
            f"worst off-diagonal {worst:.2e} at position {worst_layer}. The ablation removes a "
            f"subspace slightly different from the one the direction count names. Fewer "
            f"directions, or a wider corpus, reduces it.")
    return worst


def fold_norm_gain(R, g):
    """Re-express directions so that ablating them BEFORE a norm zeroes them AFTER it.

    For a post-sublayer norm, the residual actually receives `y = (x / rms(x)) * g`, where `x` is
    what the edited weight produces. So

        R . y  =  (1 / rms(x)) * ((R * g) . x)

    and since `rms(x)` is a positive scalar it cannot change whether that is zero. Therefore

        R . y == 0   for every row of R   <=>   x is orthogonal to every row of (R * g)

    So the subspace to remove from `x` is the span of the gain-weighted directions, not of R
    itself. This is exact rather than an approximation: the normalisation's input-dependent scale
    divides out of the orthogonality condition entirely.

    The rows are re-orthonormalised because `R * g` is not orthonormal even when R is, and the
    bake's `R^T (R W)` is a projection only for an orthonormal basis. QR preserves the span, which
    is the thing that has to be right.

    That last sentence is a load-bearing claim, so it is checked rather than assumed. This is the
    successor to the non-converging SVD fixed in 6f87937: the decomposition that chooses what gets
    ablated used to fall back to a weaker basis and report the strength it had asked for, so a K=3
    run applied K=1 at some layers with nothing on record saying so. QR is a different algorithm
    with the same failure surface, and the same rule applies to it. Two routes, then a verification
    of the property the bake depends on, then a loud stop.
    """
    M = R.float() * g.to(R.device).float()
    out = _orthonormal_rows(M, R.shape[0])
    # A row of R that was already zero (an unused direction slot) must stay zero rather than be
    # replaced by whatever QR puts in an empty column, which would ablate an arbitrary direction.
    keep = M.norm(dim=1) > 1e-8
    return out * keep.unsqueeze(1).to(out.dtype)
