# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Which tensors of a model write to the residual stream."""
from . import modelmap
from ._prog import PROG
from .writers import (
    ATTN_BLOCKS,
    CROSS_ATTN_BLOCKS,
    DIRECT_WRITERS,
    DOWN_PROJECTIONS,
    EXPERT_CLASS_LAYOUTS,
    INPUT_MAJOR,
    LAYER_EXPERT_BLOCKS,
    MIXER_BLOCKS,
    MLP_BLOCKS,
    MLP_SIDE_WRITERS,
    OUTPUT_MAJOR,
    READER_LEAVES,
    family_for_expert_class,
    is_left_unedited,
)


def _decoder_layers(model):
    # The list of decoder blocks. The paths used to be listed here and now live in `modelmap`,
    # which is the one module that answers architecture-shape questions; `residualleak` used to
    # import THIS function for the same reason and now reads the map directly. Still raises loud
    # if nothing matches, because the editor cannot proceed without the stack, so an unsupported
    # model fails at load with a clear message instead of an opaque AttributeError deep in the
    # search. The message is unchanged.
    #
    # THE DECLARED DEPTH IS PASSED IN AND IT IS A SAFETY CHECK, NOT AN OPTIMISATION. The path list
    # grew in 2026-10-08 to cover the multimodal wrappers, and on one of those a shorter path can
    # resolve to a VISION TOWER. Handing the resolver the depth the text config declares makes it
    # pick the stack that is actually the decoder, because a tower is a different depth on every
    # multimodal checkpoint in the architecture corpus. Editing a camera would be silent, and this
    # is what stops it.
    declared = modelmap.block_count(_config_dict_of(model)).declared.unwrap()
    return modelmap.stack_or_raise(model, expect=declared)


def _declared_decoder_layers(model, family):
    """The decoder stack at the path a family declares, refused unless it is as deep as its config says.

    The depth check is what tells a decoder from a tower sitting at the same kind of path on another
    checkpoint. It is the check `modelmap.decoder_stack` makes, applied to the one path the family names
    instead of to a list of candidates, so a declared family cannot be walked onto a different stack.
    """
    declared = modelmap.block_count(_config_dict_of(model)).declared.unwrap()
    if declared is None:
        raise ValueError(
            f"model_type {family.model_type!r} is declared, but its config states no layer count, so "
            f"its decoder cannot be checked against the declared stack. Nothing was edited.")
    for prefix in family.decoder_prefixes:
        found = model
        for attr in prefix.split("."):
            found = getattr(found, attr, None)
            if found is None:
                break
        if found is not None and modelmap.is_stack(found) and len(found) in (declared, declared + 1):
            return found
    raise ValueError(
        f"model_type {family.model_type!r} declares its decoder at {list(family.decoder_prefixes)}, but no "
        f"stack of {declared} layers sits there on this model. Nothing was edited. Check the declaration "
        f"in writers.FAMILY_LAYOUTS against this checkpoint.")


#: A module path part naming a tower rather than the text decoder.
_TOWER_MODULE_WORDS = ("vision", "visual", "audio", "speech", "image", "video", "projector", "perceiver")

#: The attribute names a composite model gives its text half.
_TEXT_MODULE_NAMES = ("language_model", "text_model", "llm")


def _text_stack_path(model, layers):
    """The dotted path of `layers` when it is provably the text decoder of a model with towers, else None.

    Proof is by role rather than by a list of families: no part of the path names a tower, and the stack
    belongs either to a module the model calls its text half or to the one `get_decoder` returns. So a
    family nobody has declared yet is edited on its language model alone.
    """
    path = next((name for name, module in model.named_modules() if module is layers), None)
    if not path:
        return None
    parts = path.split(".")
    if any(word in part for part in parts for word in _TOWER_MODULE_WORDS):
        return None
    if any(part in _TEXT_MODULE_NAMES for part in parts):
        return path
    get = getattr(model, "get_decoder", None)
    decoder = get() if callable(get) else None
    if decoder is not None and any(module is layers for module in decoder.modules()):
        return path
    return None


def _config_dict_of(model):
    # The model's config as a plain dict, however it exposes itself. One line, but it keeps the
    # `getattr` dance out of the resolver above.
    return modelmap.config_dict(getattr(model, "config", None))


def _real_tensor(owner, name, *, for_writing=True):
    """The weight tensor for owner.<name>, unwrapping accelerate offload.

    `for_writing=False` MEANS "I AM ONLY GOING TO LOOK AT IT", and it exists because the refusal
    below is about writes and was firing on a run that makes none.

    THE DEFECT THIS PARAMETER CLOSES, found on rented hardware 2026-10-09. `stream-extract` is
    forward-only by construction: a forward pass reads weights and never edits them, which is the
    whole reason disk offload is available to it and not to the bake. But it reaches the model
    through `Abliterator.__init__`, which walks every layer to label its residual writers, and that
    walk resolved each weight through this function, which refuses a disk-backed tensor because an
    in-place edit would be lost. So the one path built for checkpoints too large to hold could not
    load a checkpoint too large to hold. Nothing local could catch it: the refusal needs a model
    big enough to spill to disk, and no such model fits on a machine small enough to spill it.

    What the forward-only callers actually need is STRUCTURE, not editable memory. The labelling
    walk consumes its result as `"+".join(kind for kind, _ in ...)` and `_classify`, which read
    `ndim` and `shape`; both are present on a meta tensor and on a freshly materialised one. So
    with `for_writing=False` an unstable or meta tensor is returned rather than refused, and the
    only thing given up is the ability to edit it, which the caller has declared it will not do.
    """
    # The REAL, editable weight tensor for owner.<name>, transparently unwrapping accelerate offload.
    # When a model is larger than VRAM, accelerate dispatches some layers to CPU (or disk): their
    # parameter becomes a META tensor with no data, and the resident copy lives in that module's
    # AlignDevicesHook.weights_map. weights_map returns a STABLE tensor object (so id()-based dirty
    # tracking holds) and in-place edits to it propagate to the next forward, so the norm-preserving
    # bake works on offloaded layers with no other change. Non-offloaded weights return unchanged.
    t = getattr(owner, name)
    if not getattr(t, "is_meta", False):
        return t
    hook = getattr(owner, "_hf_hook", None)
    wm = getattr(hook, "weights_map", None)
    if wm is not None:
        try:
            real = wm[name]
            # Read it a SECOND time and hold both references. The whole bake depends on
            # weights_map handing back one stable tensor: an in-place edit only reaches the
            # next forward if the mapping stores the object rather than materialising it.
            # Disk-backed offload reads from the folder on every access, so each read is a
            # fresh tensor and the edit is written to something thrown away immediately.
            #
            # Holding both references matters. Comparing ids across two separate reads,
            # without keeping the first alive, can pass by accident: CPython reuses the freed
            # tensor's address, so the check reports stability that is not there. That is why
            # this went unnoticed, and it is why the two reads are compared as objects.
            probe = wm[name]
        except (KeyError, TypeError):
            real = probe = None
        if real is not None and not getattr(real, "is_meta", False):
            if real is not probe and not for_writing:
                return real          # a fresh copy per read is fine for a caller that only reads
            if real is not probe:
                raise ValueError(
                    f"weight {name!r} on {type(owner).__name__} is disk-offloaded: its offload map "
                    "returns a new tensor on every read, so the norm-preserving bake would write "
                    "into a copy that is discarded before the next forward pass, and the model "
                    "would come out unabliterated with nothing reporting it. Load with more VRAM "
                    "or host-RAM headroom so the weights stay resident or CPU-offloaded, which "
                    "both support in-place editing.")
            return real
    if not for_writing:
        # A meta tensor still carries shape and dtype, which is all a structural walk reads. The
        # alternative is refusing to describe a model we can perfectly well run a forward pass on.
        return getattr(owner, name)
    raise ValueError(
        f"weight {name!r} on {type(owner).__name__} is on the meta device with no resident offload "
        "copy, so it cannot be abliterated. This usually means disk-offload without an in-memory "
        "cache; load with more VRAM or host-RAM headroom so the weights stay resident.")


def _mark_conv1d(module, tensor):
    # transformers' Conv1D (GPT-2, GPT-1) stores its weight [in, out], so the bake has to edit it transposed.
    if type(module).__name__ == "Conv1D":
        tensor.sbz_conv1d = True
    return tensor


def _owned_weight(parent, name, *, for_writing=True):
    # parent.<name> is either a submodule that owns a `.weight` (a Linear) or a raw parameter/tensor
    # held directly under `name`. Resolve to the real editable tensor in both cases, unwrapping
    # accelerate offload wherever the resident copy actually lives (on the submodule, or on parent).
    obj = getattr(parent, name)
    if hasattr(obj, "weight"):
        return _mark_conv1d(obj, _real_tensor(obj, "weight", for_writing=for_writing))
    return _real_tensor(parent, name, for_writing=for_writing)


def _attn_block(layer):
    """The attention block on this layer and its output projection, or `(None, None)`.

    The predicate moved to `modelmap.attention_block`, which carries the ordering (a layer with
    both a conventional `self_attn` and a `mixer` resolves to the conventional one), the rank
    check read off the parameter without materialising it, and the rule that `out_proj` on a child
    called `mixer` belongs to the mixer path. Those three were paid for here and the comments
    explaining why moved with them.

    It is a one-line call now because the map was written to reproduce this function exactly, and
    was cross-checked against it on nine real module trees before either was touched.
    """
    return modelmap.attention_block(layer)


def _attn_outproj(layer, *, for_writing=True):
    # The attention OUTPUT projection (the matrix that writes attention back into the residual
    # stream), across naming conventions.
    _blk, p = _attn_block(layer)
    if p is not None:
        # Materialised HERE, at the point of editing, which is the only place it is needed.
        return _mark_conv1d(p, _real_tensor(p, "weight", for_writing=for_writing))
    raise ValueError(
        f"could not locate an attention output projection on this layer "
        f"(type {type(layer).__name__}); architecture not supported.")


def _conv_outproj(layer, *, for_writing=True):
    """A non-attention sequence mixer's output projection, or None if this layer has none.

    Named for the first case that needed it and kept for the callers that use the name. Hybrids
    are now the common shape rather than the exception: roughly half of LFM2's decoder layers hold
    a `conv` block instead of attention, and three quarters of Qwen3.5's hold a gated delta net.
    In both, `out_proj` writes into the residual stream in exactly the position an attention
    `o_proj` occupies.

    Only 2-D weights are accepted. A block whose writer is some other rank is not something this
    bake can edit correctly, and returning it would produce a confident wrong edit rather than the
    loud refusal `refuse_unrecognised_writers` is there to give.
    """
    for name in MIXER_BLOCKS:
        w = _block_outproj(getattr(layer, name, None), for_writing=for_writing)
        if w is not None:
            return w
    return None


def _block_outproj(block, *, for_writing=True):
    """The block's own `out_proj`, if it has a 2-D one, else None.

    Split out because `mixer` is POLYMORPHIC. NemotronH gives every layer one child called
    `mixer` that is a Mamba-2 mixer on some layers, an attention block on others and an MLP or a
    MoE on the rest. The name says where it sits; only the contents say what it is, so anything
    deciding "is this a sequence mixer" has to ask this rather than match the name.
    """
    if block is None:
        return None
    p = _block_outproj_param(block)
    return None if p is None else _real_tensor(p, "weight", for_writing=for_writing)


def _block_outproj_param(block):
    """The block's `out_proj` MODULE if it carries a 2-D weight, without materialising it.

    The structural half of `_block_outproj`, now `modelmap.block_outproj_param`. Everything that
    asks what a layer is made of goes through there, because the architecture probe builds models
    on the meta device on purpose and a question about shape must not need storage to answer.
    Materialising belongs at the edit.
    """
    return modelmap.block_outproj_param(block)


def _has_attention(layer):
    """Whether this layer has an attention block WITH a usable output projection.

    Presence of the child is not enough any more. NemotronH names every block `mixer`, so asking
    "is there a child called mixer" answers a different question from "does this layer attend".
    """
    return _attn_block(layer)[1] is not None


def layer_attn_writers(layer, ablate_conv=True, *, for_writing=True):
    """EVERY matrix in this layer that writes the residual stream from the attention position.

    On an ordinary architecture that is one tensor and this is `_attn_outproj` with a list around
    it. On a hybrid it is one OR the other per layer, and skipping the convolution ones is the
    gemma failure in a new costume: an edit that never reaches half the residual stream, reported
    as a successful run.
    """
    out = []
    if _has_attention(layer):
        out.append(_attn_outproj(layer, for_writing=for_writing))
    for name in CROSS_ATTN_BLOCKS:
        found = modelmap.output_projection(getattr(layer, name, None))
        if found is not None:
            out.append(_mark_conv1d(found, _real_tensor(found, "weight", for_writing=for_writing)))
    if ablate_conv:
        conv = _conv_outproj(layer, for_writing=for_writing)
        if conv is not None:
            out.append(conv)
    if not out:
        # Empty because the caller asked for the control arm and this layer's only writer here is
        # the convolution it was told to leave alone. That is a deliberate, warned, recorded
        # choice made in `refuse_unrecognised_writers`, not an unsupported layout.
        if not ablate_conv and _conv_outproj(layer) is not None:
            return out
        raise ValueError(
            f"no residual-writing projection found in the attention position of this layer "
            f"(type {type(layer).__name__}); architecture not supported. Supported: an attention "
            "output projection (o_proj / out_proj / dense), and the out_proj of a non-attention "
            "sequence mixer sitting in the same position: a short convolution (LFM2, LFM2-MoE) or "
            "a gated delta net (Qwen3.5). If this model puts something else there, the writer has "
            "to be recognised before it can be edited, because an edit that misses it is a "
            "partial abliteration reported as a whole one.")
    return out


#: The kind of a fused expert stack whose output axis is last, see `writers.INPUT_MAJOR`.
FUSED_INPUT_MAJOR = "fused3d_in"
#: A fused expert stack whose family declares it output-major, so the declared layout is used as written.
FUSED_OUTPUT_MAJOR = "fused3d_out"
#: The kind for a fused expert stack with no declaration. Its layout is resolved from its shape at the edit.
FUSED_UNDECLARED = "fused3d"


#: Every kind of fused expert stack, whichever way its layout is declared.
_FUSED_KINDS = (FUSED_UNDECLARED, FUSED_INPUT_MAJOR, FUSED_OUTPUT_MAJOR)


def _classify(w):
    # Infer the bake kind from the tensor rank: 3D = fused expert stack [E, out, in], else 2D dense.
    return FUSED_UNDECLARED if w.dim() == 3 else "dense"


_FUSED_LAYOUT_OF_KIND = {
    FUSED_INPUT_MAJOR: INPUT_MAJOR,
    FUSED_OUTPUT_MAJOR: OUTPUT_MAJOR,
    FUSED_UNDECLARED: None,
}


def _fused_entry(experts, leaf, *, for_writing=True):
    w = _owned_weight(experts, leaf, for_writing=for_writing)
    kind = _classify(w)
    # gpt-oss, Llama 4 and Aria store this stack input-major; the declared layout says so, and the kind
    # carries it so every edit site reads one answer. An undeclared stack keeps the plain kind, and the
    # edit refuses it unless its shape proves the orientation.
    if kind == FUSED_UNDECLARED and leaf == "down_proj":
        family = family_for_expert_class(type(experts).__name__)
        layout = family.expert_down if family is not None else EXPERT_CLASS_LAYOUTS.get(type(experts).__name__)
        if layout is not None:
            kind = FUSED_INPUT_MAJOR if layout == INPUT_MAJOR else FUSED_OUTPUT_MAJOR
    return kind, w


def _mlp_downprojs(mlp, *, for_writing=True):
    # Every residual-WRITING down-projection inside one MLP / MoE block, as (kind, obj) entries.
    # kind is "dense" (2D weight), "fused3d" (batched [E, out, in] expert weight) or "list" (a list
    # of 2D per-expert weights). Covers dense, fused MoE (Qwen3-MoE / Granite output_linear),
    # unfused expert lists (OLMoE down_proj, Mixtral w2), and always-on shared experts.
    out = []
    if mlp is None:
        return out
    ol = getattr(mlp, "output_linear", None)                     # Granite-MoE parallel experts
    if ol is not None:
        w = _owned_weight(mlp, "output_linear", for_writing=for_writing)
        out.append((_classify(w), w))
    latent = getattr(mlp, "fc2_latent_proj", None)
    if getattr(latent, "weight", None) is not None:
        # Nemotron's latent experts read and write a narrower space, and this projection is what
        # carries their output back into the residual stream.
        out.append(("dense", _owned_weight(mlp, "fc2_latent_proj", for_writing=for_writing)))
        experts = None
    else:
        experts = getattr(mlp, "experts", None)
    if experts is not None:
        stacked = getattr(getattr(experts, "mlp", None), "w2", None)
        if stacked is not None:                                  # DBRX: every expert in one [in, out] matrix
            w = _owned_weight(experts.mlp, "w2", for_writing=for_writing)
            w.sbz_conv1d = True                                  # edited through its transpose, like Conv1D
            out.append(("dense", w))
        elif hasattr(experts, "down_proj"):                      # Qwen3-MoE fused single tensor
            out.append(_fused_entry(experts, "down_proj", for_writing=for_writing))
        elif hasattr(experts, "w2"):                             # fused Mixtral-style single tensor
            out.append(_fused_entry(experts, "w2", for_writing=for_writing))
        else:                                                    # unfused per-expert Linear list
            ex = list(experts)
            if ex and hasattr(ex[0], "down_proj"):               # OLMoE
                out.append(("list", [_owned_weight(e, "down_proj", for_writing=for_writing) for e in ex]))
            elif ex and hasattr(ex[0], "w2"):                    # Mixtral unfused
                out.append(("list", [_owned_weight(e, "w2", for_writing=for_writing) for e in ex]))
    for attr in ("shared_expert", "shared_experts"):             # Qwen2-MoE / DeepSeek-MoE
        sh = getattr(mlp, attr, None)
        if sh is not None and hasattr(sh, "down_proj"):
            out.append(("dense", _owned_weight(sh, "down_proj", for_writing=for_writing)))
    # A plain dense block: the first down-projection name it carries. Reached only after the expert
    # branches above have declined, so a fused `w2` expert stack is never read as a dense matrix.
    for name in DOWN_PROJECTIONS:
        if out:
            break
        if getattr(getattr(mlp, name, None), "weight", None) is not None:
            out.append(("dense", _owned_weight(mlp, name, for_writing=for_writing)))
    return out


def routed_side_entries(layer, *, for_writing=True):
    """Expert stacks the decoder layer holds itself, as (kind, obj, norm) entries.

    Gemma 4's mixture of experts sits beside the dense MLP, and each passes through its own learned
    gain before the two are summed, so the norm returned is the one that stack alone goes through.
    """
    entries = []
    for name in LAYER_EXPERT_BLOCKS:
        experts = getattr(layer, name, None)
        if experts is None or not hasattr(experts, "down_proj"):
            continue
        norm = _chain_norms(getattr(layer, "post_feedforward_layernorm_2", None),
                            getattr(layer, "post_feedforward_layernorm", None))
        entries.append((*_fused_entry(experts, "down_proj", for_writing=for_writing), norm))
    return entries


def _chain_norms(*norms):
    """One callable applying each norm present in turn, or None when there is none."""
    present = [n for n in norms if n is not None]
    if len(present) < 2:
        return present[0] if present else None

    def apply(x):
        for n in present:
            x = n(x)
        return x

    return apply


def _writes_residual(p, hidden_size):
    """Does this parameter write into the residual stream, at either rank?

    2-D `[hidden, inter]` is a dense down-projection or an attention output projection. 3-D
    `[experts, hidden, inter]` is a fused expert stack, where the hidden dimension sits in the
    MIDDLE because the leading axis indexes experts. Anything else (norms at 1-D, convolution
    kernels at 3-D with a width of 1) is not one.
    """
    dim = getattr(p, "dim", None)
    if dim is None:
        return False
    rank = dim()
    if rank == 2:
        return p.shape[0] == hidden_size
    if rank == 3:
        # A Conv1d kernel is also 3-D, as [channels, in/groups, kernel]. Requiring the hidden
        # size in the middle rather than anywhere keeps a depthwise convolution over the residual
        # width ([hidden, 1, L]) from being read as an expert stack.
        return p.shape[1] == hidden_size and p.shape[0] > 1
    return False


def residual_writers(layer, hidden_size, ablate_conv=True):
    """Every matrix in this decoder layer that writes the residual stream, and what we did not see.

    Returns `(recognised_count, unrecognised)`, where `unrecognised` names each child module that
    looks like it writes the residual and that the walker above does not handle.

    WHY THIS EXISTS, and why it landed in the same commit as LFM2 support rather than after it.

    Until then an unknown container raised loudly per layer, so an unsupported architecture failed
    cleanly at load. Teaching the walker one new container inverts that: the layer stops raising
    while some OTHER residual-writing matrix in it stays invisible, and the run completes having
    edited part of a layer and reported success. LFM2 is exactly that shape. Half its layers carry
    no attention at all: they hold a short convolution whose `out_proj` writes the residual stream
    just as an attention output projection does. Ablating what we recognise and staying quiet
    about the rest is how every gemma number came to be withdrawn, in a different disguise.

    `ablate_conv` is what the convolution blocks are being counted AS. When they are being ablated
    they are recognised; when `--skip-conv-ablation` has deliberately excluded them they are not,
    and this guard is what turns that into a refusal the caller has to opt out of in writing.

    The test is deliberately crude, because a subtle one would be the thing at fault. A module is
    a residual writer if it contains a weight whose output width is the hidden size: that is what
    "writes into the residual stream" means dimensionally. Norms are skipped (1-D), and so are the
    containers the walker already reads.

    BOTH ranks count, and the 3-D case is the one that nearly got away. A dense down-projection is
    2-D `[hidden, inter]`, but a FUSED mixture-of-experts stack is 3-D `[experts, hidden, inter]`
    and every expert in it writes the residual. Testing only for 2-D made this guard's whole
    coverage rest on the container NAME being in `known`: LFM2-MoE's `Lfm2MoeExperts` holds
    `down_proj` as a bare 3-D Parameter, and an architecture that put an equivalent stack under an
    unfamiliar name would have passed the guard while going unablated, reporting success. That is
    precisely the gemma failure this function exists to prevent, so it must not be reachable
    through a tensor rank the test does not look at.
    """
    # DERIVED from the editor's own list rather than restating it. These were two sets of names
    # that had to agree with nothing enforcing it, and they drifted the first time the editor
    # learned a new block: `MIXER_BLOCKS` gained `linear_attn`, this did not, and Qwen3.5 was
    # refused by the guard while the editor was perfectly able to edit it. That failure was the
    # safe direction, a loud refusal rather than a silent partial edit, and the opposite drift is
    # the gemma failure exactly, so the lists are now one list.
    known = (set(ATTN_BLOCKS) | set(CROSS_ATTN_BLOCKS) | set(MLP_BLOCKS) | set(MIXER_BLOCKS) | set(MLP_SIDE_WRITERS)
             | set(LAYER_EXPERT_BLOCKS) | set(DIRECT_WRITERS))
    if not ablate_conv:
        # The control arm deliberately leaves sequence mixers alone, so they stop counting as
        # handled and this guard turns that into the warning the operator has to opt out of.
        known -= set(MIXER_BLOCKS)
        # Except where the name is shared. A `mixer` that presents an attention o_proj or an MLP
        # down-projection is NOT the thing being skipped, and dropping it here would report a
        # perfectly edited attention layer as an unablated one. Decided by contents, never by
        # name, because on this architecture the name means only "the block in this position".
        for shared in set(MIXER_BLOCKS) & (set(ATTN_BLOCKS) | set(MLP_BLOCKS)):
            blk = getattr(layer, shared, None)
            if blk is not None and _block_outproj_param(blk) is None:
                known.add(shared)
    unrecognised = []
    for name, child in layer.named_children():
        if is_left_unedited(name, child) or (name in known and _block_has_writer(name, child)):
            continue
        # A block the walker knows by name but finds nothing to edit in is as unedited as one it has
        # never heard of, so it is judged by the same test, readers of the residual aside.
        writes = any(_writes_residual(p, hidden_size) and (name not in known or _leaf_name(n) not in READER_LEAVES)
                     for n, p in child.named_parameters(recurse=True))
        if writes:
            unrecognised.append(f"{name} ({type(child).__name__})")
    return len(known & {n for n, _ in layer.named_children()}), unrecognised


def _leaf_name(name):
    parts = name.split(".")
    return parts[-2] if len(parts) >= 2 and parts[-1] in ("weight", "bias") else parts[-1]


def _block_has_writer(name, child):
    """Whether the walker edits something inside a child it knows by name."""
    if name in MLP_SIDE_WRITERS or name in DIRECT_WRITERS:
        return getattr(child, "weight", None) is not None
    if name in LAYER_EXPERT_BLOCKS and hasattr(child, "down_proj"):
        return True
    projections = ("o_proj",) if name == "mixer" else modelmap.ATTENTION_PROJECTIONS
    if name in (*ATTN_BLOCKS, *CROSS_ATTN_BLOCKS) and modelmap.output_projection(child, projections) is not None:
        return True
    if name in MIXER_BLOCKS and _block_outproj_param(child) is not None:
        return True
    return name in MLP_BLOCKS and bool(_mlp_downprojs(child, for_writing=False))


def unedited_paths(layers):
    """The paths left alone on purpose, keyed by layer index: {index: ["ple (Qwen4MoeTextPLELayer)"]}."""
    found = {}
    for i, layer in enumerate(layers):
        left = [f"{name} ({type(child).__name__})" for name, child in layer.named_children()
                if is_left_unedited(name, child)]
        if left:
            found[i] = left
    return found


def refuse_unrecognised_writers(layers, hidden_size, ablate_conv=True, accept_partial=False,
                                log=print):
    """Refuse a model whose layers write the residual through something we do not ablate.

    Loud and early, naming the layer and the module, because the alternative is a run that
    finishes, reports a refusal rate, and has left a live refusal write-path untouched.

    `accept_partial` is the one way past it and exists for a single purpose: the controlled
    comparison that asks whether the convolution path carries refusal at all needs an arm that
    deliberately leaves it alone. That arm is not silent. It warns at every layer it skipped and
    the choice is recorded in the result file, so a partial ablation can never be mistaken for a
    whole one after the fact.

    Returns the layers it left untouched, keyed by index, so the caller can record them.
    """
    missed = {}
    for i, layer in enumerate(layers):
        _, unrecognised = residual_writers(layer, hidden_size, ablate_conv=ablate_conv)
        if unrecognised:
            missed[i] = unrecognised
    if not missed:
        return missed
    shown = "; ".join(f"layer {i}: {', '.join(v)}" for i, v in list(missed.items())[:4])
    more = "" if len(missed) <= 4 else f" (and {len(missed) - 4} more layers)"
    if accept_partial:
        log(f"  WARNING: PARTIAL ABLATION. {len(missed)} of {len(layers)} decoder layers write the "
            f"residual stream through a module this run is deliberately NOT editing: "
            f"{shown}{more}.")
        log("  This model's refusal behaviour is only partly removed by construction. It is a "
            "control arm, not a result, and the choice is recorded in the result file.")
        return missed
    raise ValueError(
        f"{len(missed)} of {len(layers)} decoder layers write the residual stream through a "
        f"module this tool does not ablate, so an abliteration would edit part of each one "
        f"and report success: {shown}{more}. Refusing rather than producing a model whose "
        f"refusal behaviour was only partly removed.")


def layer_downproj(layer, *, for_writing=True):
    # ALL residual-writing down-projections in this decoder layer, as (kind, obj) entries. A layer
    # may have more than one (a routed expert stack PLUS an always-on shared expert), and every one
    # writes the residual, so every one must be ablated. Granite exposes its experts under
    # block_sparse_moe; the dense / Qwen-family / Mixtral / OLMoE layouts under mlp. Raises loud on
    # an architecture whose down-projection can't be found, so an unsupported model fails at load
    # rather than silently leaving a live refusal write-path.
    # Driven by MLP_BLOCKS so the editor and the guard read one list. Granite exposes its experts
    # under block_sparse_moe and its always-on expert under shared_mlp; LFM2 and its MoE variant
    # call the block `feed_forward` and name the down-projection `w2` on it directly (Mixtral's
    # naming in a dense position); NemotronH calls every block `mixer`.
    entries = []
    for name in MLP_BLOCKS:
        entries += _mlp_downprojs(getattr(layer, name, None), for_writing=for_writing)
    for name in DIRECT_WRITERS:
        if getattr(getattr(layer, name, None), "weight", None) is not None:
            entries.append(("dense", _owned_weight(layer, name, for_writing=for_writing)))
    if not entries:
        raise ValueError(
            f"could not locate a residual-writing down-projection on this decoder layer "
            f"(type {type(layer).__name__}); architecture not supported. Supported: dense, "
            "Qwen3-MoE / Granite-MoE (fused), Mixtral (fused or unfused), OLMoE (unfused), "
            "shared-expert MoE (Qwen2-MoE / DeepSeek), and LFM2 / LFM2-MoE (feed_forward).")
    return entries


def layer_composition(layers, ablate_conv=True):
    """What the decoder stack is actually made of, counted rather than assumed.

    Returns {"attention", "mixer", "both", "mlp_only", "layers"}: how many layers write the
    residual through an attention output projection, how many through a non-attention sequence
    mixer, how many through BOTH in parallel, and how many have no attention-position writer at
    all.

    WHY A RUN SHOULD SAY THIS OUT LOUD

    "down-proj=fused3d, 40 layers" describes a mixture-of-experts model and says nothing about
    whether attention is even present. On Qwen3.6-35B-A3B 30 of 40 layers carry no attention;
    on LFM2.5-8B-A1B it is 18 of 24; on NemotronH every layer carries exactly one block and which
    one depends on where it sits. Those are different models to abliterate and the banner used to
    describe them identically.

    It matters because the mixer path's reach is measurably weaker than attention's on the models
    checked so far, so a run whose residual stream is mostly written by mixers is a run whose
    numbers deserve `validate --experiment reach` before anybody leans on them.
    """
    counts = {"attention": 0, "mixer": 0, "both": 0, "mlp_only": 0, "layers": len(layers)}
    for layer in layers:
        has_attn = _has_attention(layer)
        has_mixer = ablate_conv and any(
            _block_outproj_param(getattr(layer, n, None)) is not None for n in MIXER_BLOCKS)
        if has_attn and has_mixer:
            counts["both"] += 1
        elif has_attn:
            counts["attention"] += 1
        elif has_mixer:
            counts["mixer"] += 1
        else:
            counts["mlp_only"] += 1
    return counts


def describe_composition(counts):
    """The composition as one line, and a warning when the mixer path dominates.

    Returns (line, warning_or_None).
    """
    n = counts["layers"] or 1
    parts = [f"{counts['attention']} attention"] if counts["attention"] else []
    if counts["both"]:
        parts.append(f"{counts['both']} attention+mixer")
    if counts["mixer"]:
        parts.append(f"{counts['mixer']} mixer-only")
    if counts["mlp_only"]:
        parts.append(f"{counts['mlp_only']} MLP-only")
    line = ", ".join(parts) or "no residual writers found"
    mixer_share = (counts["mixer"] + counts["both"]) / n
    warn = None
    if mixer_share >= 0.5:
        warn = (f"{counts['mixer'] + counts['both']} of {n} layers write the residual stream "
                f"through a non-attention sequence mixer. On every hybrid measured so far that "
                f"path is edited LESS hard than attention, so run "
                f"`{PROG} validate --experiment reach` on this model before quoting a "
                f"number from it: recognising a writer is not evidence the edit lands.")
    return line, warn


def layer_writers(layer, ablate_conv=True, *, for_writing=True):
    """Both positions of one decoder layer, tolerating a layer that only has one of them.

    Returns `(attn_writers, mlp_entries)`.

    WHY THE TOLERANCE IS SAFE, WHICH IS THE WHOLE QUESTION

    Every architecture this tool has met until now puts a writer in BOTH positions on every layer:
    something attention-shaped, then something MLP-shaped. Both walkers therefore raised when they
    found nothing, and that loudness is what has kept a partial ablation from being reported as a
    whole one.

    NemotronH breaks the assumption. Its decoder layer holds exactly ONE child, called `mixer`,
    which is a Mamba-2 mixer, an attention block, an MLP or a MoE depending on where in the stack
    it sits, following a repeating pattern. So a layer legitimately has one writer, and the old
    code refused the whole model: 0 of its layers were recognised.

    The tolerance is therefore stated as an invariant rather than as a relaxation. A layer with a
    writer in one position and nothing in the other is fine. A layer with NO writer anywhere is
    still refused, loudly, with both underlying reasons quoted, because that is the case where
    something residual-writing is present and unrecognised. `refuse_unrecognised_writers` still
    runs independently and still catches a layer whose writer we simply do not know.
    """
    attn, attn_err = [], None
    try:
        attn = layer_attn_writers(layer, ablate_conv=ablate_conv, for_writing=for_writing)
    except ValueError as e:
        attn_err = e
    mlp, mlp_err = [], None
    try:
        mlp = layer_downproj(layer, for_writing=for_writing)
    except ValueError as e:
        mlp_err = e
    if not attn and not mlp:
        raise ValueError(
            f"this decoder layer (type {type(layer).__name__}) has no residual-writing projection "
            f"in EITHER position, so there is nothing here this tool knows how to edit.\n"
            f"  attention position: {attn_err}\n"
            f"  MLP position: {mlp_err}")
    return attn, mlp
