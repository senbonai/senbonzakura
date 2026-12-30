# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Which tensor names carry a residual write. One list, for everything that needs to know.

WHY THIS IS A MODULE RATHER THAN A FEW CONSTANTS IN `cli.py`, WHERE IT USED TO LIVE.

Three separate parts of this tool have to agree about which tensors get edited:

  * the editor, which walks live modules and edits them;
  * the snapshot estimator, which sizes the reversible search before a download;
  * the streaming path, which reads a checkpoint off disk and never builds a model at all.

The names were already shared between the first two, deliberately, and the comment that sat
beside them said why: an earlier version kept two hand-written copies of the architecture names
and they drifted, so the guard refused a Qwen3.5 the editor was perfectly able to edit. That is
the defect this file exists to keep closed.

The streaming path is what forced the move. `cli.py` imports torch, optuna and transformers at
module scope, and `streaming.py` deliberately imports none of them: it reads a file format, so it
runs on any machine and its tests need no GPU and no model. Importing the names from `cli.py`
would have dragged the whole abliteration stack into a module whose whole point is that it does
not need one, and copying them into `streaming.py` would have recreated the exact two-copies
failure the comment warns about. So the names move somewhere both can reach, and nothing here
imports anything heavier than the standard library.

`cli.py` re-exports every name below, so the editor's own references are unchanged.

WHAT THIS CAN AND CANNOT DECIDE. A name match is an ESTIMATE and says so at every call site. It
cannot apply the structural conditions the editor applies with the module in hand, such as
refusing an `out_proj` on a `mixer` that is really a Mamba-2 block. It is used to size a run and
to walk a checkpoint, never to decide a close case; the real check still runs with the weights
resident, in `refuse_unrecognised_writers`.
"""
from dataclasses import dataclass

from ._lazyre import LazyPattern

#: Child names that can hold an attention block. `mixer` is NemotronH, whose decoder layer holds
#: exactly ONE child called `mixer` that is an attention block, a Mamba-2 mixer, an MLP or a MoE
#: depending on the layer. It appears here AND in MIXER_BLOCKS AND in MLP_BLOCKS for that reason:
#: the name says where it sits, not what it is, so every position has to look at it and the
#: contents decide.
ATTN_BLOCKS = ("self_attn", "attention", "self_attention", "attn", "norm_attn_norm", "mixer")

#: Cross attention beside self attention, as in an encoder-decoder's text decoder (BART, Florence-2). Its
#: output projection writes the residual stream too.
CROSS_ATTN_BLOCKS = ("encoder_attn", "cross_attn", "crossattention")

#: Fused expert stacks held by the decoder layer itself, with no MLP block around them (Gemma 4 MoE).
LAYER_EXPERT_BLOCKS = ("experts",)

#: Down projections that sit on the decoder layer itself with no MLP block around them (OPT, XGLM, BART).
DIRECT_WRITERS = ("fc2",)

#: Blocks that can sit in the attention position and write the residual stream through their own
#: `out_proj`. The field has moved away from uniform attention stacks and this is the list that
#: moves with it: LFM2 puts a short convolution there, Qwen3.5 puts a gated delta net. In every
#: case the writer is a 2-D Linear whose OUTPUT dimension is hidden size, which is dimensionally
#: the same object as an attention `o_proj`, so the row-wise norm-preserving bake applies to it
#: unchanged and no per-vendor edit path is needed.
#:
#: Every one of these was verified by building the architecture on the meta device and reading
#: the shapes, never by reasoning about the mechanism:
#:
#:     LFM2.5-8B-A1B      conv.out_proj          [2048, 2048]
#:     Qwen3.6-35B-A3B    linear_attn.out_proj   [2048, 4096]
#:     Bamba              mamba.out_proj         [hidden, 2 x hidden]
#:     FalconH1           mamba.out_proj         [hidden, 16 x hidden]
#:     Jamba              mamba.out_proj         [hidden, 2 x hidden]
#:     GraniteMoeHybrid   mamba.out_proj         [hidden, 2 x hidden]
#:
#: The inner width differs and does not matter: the projection contracts over the output axis.
MIXER_BLOCKS = ("conv", "linear_attn", "mamba", "mixer", "mlstm_layer", "slstm_layer")

#: Blocks that hold the MLP-position residual writer. One list, read by the editor AND by the
#: guard, because two hand-kept copies of a set of names is exactly how the guard came to refuse
#: Qwen3.5 while the editor was perfectly able to edit it.
#:
#: `shared_mlp` is GraniteMoeHybrid's always-on expert, whose writer is `output_linear`. It sits
#: beside a routed `block_sparse_moe` and a `mamba` block in the same layer, so a layer there has
#: three residual writers rather than two.
MLP_BLOCKS = ("block_sparse_moe", "mlp", "feed_forward", "shared_mlp", "mixer", "ffn")

#: The names a dense down projection goes by, in the order the editor tries them on an MLP block.
DOWN_PROJECTIONS = ("down_proj", "w2", "c_proj", "dense_4h_to_h", "fc2", "fc_out", "proj_down")

#: Residual writers that sit BESIDE the MLP, directly on the decoder layer. Gemma 4's per-layer
#: embedding block adds `per_layer_projection(gate(h) * per_layer_input)` into the residual stream
#: after the MLP. It is a 2-D Linear whose output is the hidden size, so the row-wise bake applies to
#: it unchanged. Found 2026-11-04 by building the E4B-shaped model: the walker refused it, which was
#: the safe direction, and this names it so the editor and the guard both read it.
MLP_SIDE_WRITERS = ("per_layer_projection",)

#: Terminal projection names that carry a residual write. Every one is read from where the
#: editor reads it: `layer_attn_writers` tries `o_proj`, `out_proj` and `dense`;
#: `_block_outproj_param` takes `out_proj` on a mixer; `_mlp_downprojs` takes `down_proj`, `w2`
#: and `output_linear`, fused or per expert, and the other `DOWN_PROJECTIONS`.
WRITER_PROJECTIONS = (
    "o_proj", "out_proj", "dense", "o_b_proj", "output_linear", "fc2_latent_proj", *DOWN_PROJECTIONS)

#: Orientation of the fused `down_proj` per expert module class, for classes whose family has no declaration.
EXPERT_CLASS_LAYOUTS = {
    "AriaExperts": "input_major",
    "Llama4TextExperts": "input_major",
    "DeepseekV4Experts": "output_major",
    "DiffusionGemmaTextExperts": "output_major",
    "Gemma4TextExperts": "output_major",
    "NemotronHExperts": "output_major",
    "PhimoeExperts": "output_major",
}

#: Families that store a residual writer transposed, `[in, out]`: GPT-2's `Conv1D` and DBRX's fused experts.
TRANSPOSED_MODEL_TYPES = ("gpt2", "openai-gpt", "dbrx")


#: The two orientations a fused expert stack `down_proj` can be stored in.
#:
#: `output_major` is `[experts, hidden, intermediate]`: the Linear convention with the expert axis in
#: front, so the residual-writing (output) axis is axis 1. Every fused MoE in transformers that writes
#: the residual stream, Qwen3-MoE among them, is stored this way.
#:
#: `input_major` is `[experts, intermediate, hidden]`, used as `h @ W[e]`: the output axis is the LAST
#: one. gpt-oss declares it this way (`GptOssExperts`, `modeling_gpt_oss.py`, line 76, and used on
#: line 109 as `gated_output @ self.down_proj[expert_idx]`). Its config sets hidden and intermediate
#: to the same number, so a shape check cannot tell the two apart; the declaration has to.
OUTPUT_MAJOR = "output_major"
INPUT_MAJOR = "input_major"


@dataclass(frozen=True)
class FamilyLayout:
    """What the writers of one architecture look like, declared once for the streamed and resident paths.

    `model_type` is the `config.json` name both paths read. `expert_class` is the class the resident
    walker sees on a fused expert module, or None when the family has no fused expert module.
    `expert_down` is the orientation of the fused `down_proj`. `bias_writers` are the leaf projections
    whose BIAS also writes the residual stream and must be projected alongside the weight (see
    `bias_policy` below for why).

    `decoder_prefixes` are the dotted paths to the decoder's layer stack, for example
    `model.layers`. They are declared rather than inferred because a multimodal checkpoint carries a
    vision or audio tower whose layers are indexed exactly like the decoder's, and a reader that
    counted every indexed layer together would edit the tower as if it were decoder layer 0.

    `writer_slots_per_layer` is how many residual writers each decoder layer holds, counted as
    slots: one attention-position writer, one MLP-position writer, any side writer, and any bias
    writer. A fused expert stack is one slot whatever its expert count, so the count does not change
    with the number of experts a checkpoint was built with (see `writer_slot`).

    `dense_layers` and `dense_writer_slots` cover a family whose leading layers are dense and hold a
    different number of writers from the rest: the first `dense_layers` decoder layers hold
    `dense_writer_slots`, and every later layer holds `writer_slots_per_layer`. Both are zero or None
    for a family with one count throughout, which is every family declared before this field existed.

    `head_policy` says what the family does with a multi-token prediction block stored past its
    decoder's declared layer count. None means the family has not declared one, so a writer-looking
    tensor there is refused. "skip" means the block is carried into the output unchanged and never
    edited, and an edit that asks for it is refused.

    `config_slots` are text config keys that each add one slot to every layer when they are set, for a
    family whose writers depend on the checkpoint (Gemma 4's per-layer input and its expert block).
    """

    model_type: str
    expert_class: str | None
    decoder_prefixes: tuple
    writer_slots_per_layer: int
    expert_down: str = OUTPUT_MAJOR
    bias_writers: tuple = ()
    dense_layers: int = 0
    dense_writer_slots: int | None = None
    head_policy: str | None = None
    config_slots: tuple = ()

    def __post_init__(self):
        if isinstance(self.dense_layers, bool) or not isinstance(self.dense_layers, int) or self.dense_layers < 0:
            raise ValueError(
                f"{self.model_type}: dense_layers must be a count of zero or more, not {self.dense_layers!r}"
            )
        if self.dense_layers and self.dense_writer_slots is None:
            raise ValueError(
                f"{self.model_type}: dense_layers is {self.dense_layers} but dense_writer_slots is not set"
            )
        if not self.dense_layers and self.dense_writer_slots is not None:
            raise ValueError(f"{self.model_type}: dense_writer_slots is set but dense_layers is 0")
        if self.head_policy not in (None, "skip"):
            raise ValueError(f"{self.model_type}: head_policy must be None or 'skip', not {self.head_policy!r}")


def expected_writer_slots(family, layer, cfg=None):
    """How many residual writer slots decoder layer `layer` of `family` must hold, for this config."""
    inner = cfg.get("text_config") if isinstance(cfg, dict) else None
    text = inner if isinstance(inner, dict) else (cfg if isinstance(cfg, dict) else {})
    extra = sum(1 for key in family.config_slots if text.get(key))
    if layer < family.dense_layers:
        return family.dense_writer_slots + extra
    return family.writer_slots_per_layer + extra


#: Architectures whose residual writers are declared. A declaration is what both paths use to find a
#: decoder that sits beside a tower, and the slot count it states is checked against the planner. A
#: family with no entry and no tower in its config keeps the layer discovery it always had, which is
#: what a plain text-only model such as Llama needs. An entry is added only where a tower or a
#: non-default decoder path makes the declaration do work.
#:
#: Each count was measured by building the family on the CPU from its transformers config and reading
#: the names the planner selects (see `test_a_decoder_prefix_is_declared.py`), not by reasoning about
#: the architecture. None of them has been read from a published checkpoint. The pod run is the check
#: for the real key names, and Gemma 4 E4B matters most because its decoder sits under a multimodal
#: wrapper (`model.language_model.layers` is what the installed transformers class names its decoder,
#: and its config nests the decoder under `text_config`).
FAMILY_LAYOUTS = {
    "gpt_oss": FamilyLayout(
        model_type="gpt_oss",
        expert_class="GptOssExperts",
        decoder_prefixes=("model.layers",),
        # o_proj and the fused down_proj, plus the two biases this family declares as writers.
        writer_slots_per_layer=4,
        expert_down=INPUT_MAJOR,
        bias_writers=("o_proj", "down_proj"),
    ),
    "gemma4": FamilyLayout(
        model_type="gemma4",
        expert_class=None,
        decoder_prefixes=("model.language_model.layers",),
        # o_proj and the dense MLP down_proj, plus the per-layer projection and the expert stack
        # when the config turns them on.
        writer_slots_per_layer=2,
        config_slots=("hidden_size_per_layer_input", "enable_moe_block"),
    ),
    "qwen3": FamilyLayout(model_type="qwen3", expert_class=None,
                          decoder_prefixes=("model.layers",), writer_slots_per_layer=2),
    "qwen3_moe": FamilyLayout(model_type="qwen3_moe", expert_class=None,
                              decoder_prefixes=("model.layers",), writer_slots_per_layer=2),
    "mixtral": FamilyLayout(model_type="mixtral", expert_class=None,
                            decoder_prefixes=("model.layers",), writer_slots_per_layer=2),
    "granitemoe": FamilyLayout(model_type="granitemoe", expert_class=None,
                               decoder_prefixes=("model.layers",), writer_slots_per_layer=2),
    "lfm2": FamilyLayout(model_type="lfm2", expert_class=None,
                         decoder_prefixes=("model.layers",), writer_slots_per_layer=2),
    "lfm2_moe": FamilyLayout(model_type="lfm2_moe", expert_class=None,
                             decoder_prefixes=("model.layers",), writer_slots_per_layer=2),
    # Layer 0 is dense: o_proj and the dense mlp.down_proj. Every later layer is a mixture of experts:
    # o_proj, the fused experts down_proj (one slot whatever the expert count, see `writer_slot`), and
    # the always-on shared_experts.down_proj. Shared experts are not folded into the expert slot,
    # because `writer_slot` folds only `.experts.<n>.`. The MTP block at index num_hidden_layers is not
    # a decoder layer, so it is not counted, and `head_policy` says it is carried, never edited.
    "glm4_moe_lite": FamilyLayout(
        model_type="glm4_moe_lite",
        expert_class="Glm4MoeLiteExperts",
        decoder_prefixes=("model.layers",),
        writer_slots_per_layer=3,
        expert_down=OUTPUT_MAJOR,
        dense_layers=1,
        dense_writer_slots=2,
        head_policy="skip",
    ),
}


#: Config keys that name a non-text tower. A key counts as a tower when it ends in `_config`, holds an
#: object, and contains one of these words. `text_config` is not a tower: on a multimodal checkpoint it
#: holds the decoder's own settings, and reading it is how the decoder's depth is found.
TOWER_CONFIG_WORDS = ("vision", "audio", "speech", "visual", "image", "video", "projector", "perceiver")

#: A fused or per-expert stack's index, which a writer's identity does not depend on.
_EXPERT_INDEX = LazyPattern(r"\.experts\.\d+\.")


class UndeclaredExpertLayoutError(ValueError):
    """A fused expert down_proj whose residual axis cannot be read without a declaration."""


# The bare name predates the Error suffix; kept so existing imports keep working.
UndeclaredExpertLayout = UndeclaredExpertLayoutError


def model_type_of_config(cfg):
    """The `model_type` a config declares, top level first and then the nested text config, or None."""
    if not isinstance(cfg, dict):
        return None
    name = cfg.get("model_type")
    inner = cfg.get("text_config")
    if not isinstance(name, str) and isinstance(inner, dict):
        name = inner.get("model_type")
    return name if isinstance(name, str) else None


def config_towers(cfg):
    """The sorted keys of every non-text tower a config describes, such as `vision_config`.
    Empty for a text-only config.
    """
    if not isinstance(cfg, dict):
        return ()
    return tuple(sorted(
        key for key, value in cfg.items()
        if isinstance(value, dict) and key.endswith("_config") and any(w in key for w in TOWER_CONFIG_WORDS)))


def family_for_config(cfg):
    """The declared layout for a config's model_type, or None when the family has no declaration."""
    return family_for_model_type(model_type_of_config(cfg))


def undeclared_family_message(model_type, towers):
    """The refusal for a family with no declaration, in words a person can act on."""
    what = f"model_type {model_type!r}" if model_type else "a config with no model_type"
    tower = f", which also carries tower config(s) {', '.join(towers)}," if towers else ""
    return (f"{what}{tower} has no declared layout, so nothing can say which tensors are its "
            f"decoder's residual writers and which belong to a tower. Nothing was edited. Declare this "
            f"family in writers.FAMILY_LAYOUTS: a FamilyLayout with decoder_prefixes (the dotted path to "
            f"the decoder's layer stack, for example model.layers) and writer_slots_per_layer (how many "
            f"residual writers each decoder layer holds). Then re-run.")


def writer_slot(name):
    """The residual writer a tensor belongs to, with a fused or per-expert stack's expert index removed.

    `layers.0.mlp.experts.3.down_proj.weight` and `layers.0.mlp.experts.0.down_proj.weight` are one
    writer, the expert stack, so a family's declared slot count holds whatever its expert count.
    """
    return _EXPERT_INDEX.sub(".experts.", name)


def under_decoder(name, decoder_prefixes):
    """Whether a tensor name sits inside one of a family's declared decoder stacks."""
    return any(name.startswith(prefix + ".") for prefix in decoder_prefixes)


def stack_of(name):
    """The module a tensor sits in, up to but not including its first layer index, for naming in a report.

    `model.vision_tower.encoder.layers.0.mlp.down_proj.linear.weight` gives `model.vision_tower.encoder.layers`.
    """
    parts = name.split(".")
    for position, part in enumerate(parts):
        if part.isdigit() and position:
            return ".".join(parts[:position])
    return ".".join(parts[:-1]) or name


def resolve_expert_layout(declared, shape, hidden):
    """The orientation to edit a fused expert down_proj with, refusing when nothing says which axis is the residual one.

    A declared layout always wins. Without one, the shape decides only when it is unambiguous: an
    `[experts, hidden, x]` stack with `x != hidden` can only be output-major. Equal sizes, or a shape
    that is not the hidden size on the expected axis, prove nothing, and editing the guessed axis
    removes a direction from the wrong one with the run reporting success. So that case is refused,
    and the message says how to declare the layout.
    """
    if declared is not None:
        return declared
    if len(shape) == 3 and shape[1] == hidden and shape[2] != hidden:
        return OUTPUT_MAJOR
    raise UndeclaredExpertLayoutError(
        f"a fused expert down_proj of shape {tuple(shape)} has no declared layout, and its shape does not "
        f"say which axis writes the residual stream (the hidden size is {hidden}). Nothing was edited. "
        f"Declare this architecture in writers.FAMILY_LAYOUTS: a FamilyLayout with its model_type, the "
        f"class name of its expert module, and expert_down set to OUTPUT_MAJOR or INPUT_MAJOR. Then re-run.")


def family_for_model_type(model_type):
    """The declared layout for a `config.json` model_type, or None when the default applies."""
    return FAMILY_LAYOUTS.get(model_type) if model_type else None


def family_for_expert_class(class_name):
    """The declared layout for a resident expert module's class name, or None."""
    for family in FAMILY_LAYOUTS.values():
        if family.expert_class == class_name:
            return family
    return None


#: The fused expert leaves that write the residual stream. `down_proj` is the current name. `w2` is
#: Mixtral's name for the same down projection in its legacy single-tensor layout, which the resident
#: walker already reads (`cli._mlp_downprojs`). Before it was listed here the streamed path skipped a
#: fused `experts.w2` silently whenever no family declared the layer count, and was refused only by
#: the slot check when one did. `gate_up_proj` is read from the residual (its input axis is hidden), so
#: it is a reader, not a writer.
FUSED_EXPERT_WRITERS = ("down_proj", "w2")


def is_fused_expert_writer(name):
    """Whether a tensor name is a fused expert stack that writes the residual stream, by its name alone."""
    parts = name.split(".")
    return len(parts) >= 2 and parts[-2] == "experts" and parts[-1] in FUSED_EXPERT_WRITERS


def bias_policy(family):
    """Whether a writer's bias is projected together with its weight, and which leaves it covers.

    The default is no: every family the editor handled before this list existed left its biases
    alone, and changing that would change their output. gpt-oss declares its writers' biases, because
    `o_proj.bias` and `down_proj_bias` add a constant to the residual stream, and a constant along the
    refusal direction is part of what the edit exists to remove. Projected to match the weight:
    b' = b - (b . r) r, for each orthonormal direction r.
    """
    return tuple(family.bias_writers) if family is not None else ()


def _is_declared_bias_writer(parts, family):
    """The bias of a projection the family declares as a writer, which is a name and nothing else."""
    if parts[-1] == "bias" and len(parts) >= 2 and parts[-2] in family.bias_writers:
        return any(p in ATTN_BLOCKS or p in MLP_BLOCKS for p in parts)
    return (parts[-1] == "down_proj_bias" and len(parts) >= 2 and parts[-2] == "experts"
            and "down_proj" in family.bias_writers)


def _on_the_layer(parts, names):
    """Whether the module holding the leaf is one of `names`, sitting directly on an indexed layer."""
    return len(parts) >= 3 and parts[-2] in names and parts[-3].isdigit()


def is_writer_tensor(name, ablate_conv=True, family=None):
    """Does this tensor NAME look like a residual writer?

    NAMES, NOT ARCHITECTURE. The tempting way to size a run before a download is to compute it
    from `config.json`, and it gives the right answer: by hand it reproduces 20.13 GB for
    Qwen3-30B-A3B. It would also be a second, independent account of which tensors get edited,
    and this project has already shipped that failure once. Matching names against the SAME
    constants the editor walks keeps one list.
    """
    parts = name.split(".")
    if is_fused_expert_writer(name):
        return any(p in MLP_BLOCKS for p in parts) or _on_the_layer(parts, LAYER_EXPERT_BLOCKS)
    if family is not None and _is_declared_bias_writer(parts, family):
        return True
    if parts[-3:] == ["experts", "mlp", "w2"]:            # DBRX's fused experts, a bare 2-D parameter
        return True
    if parts[-1] != "weight":
        return False
    blocks = set(ATTN_BLOCKS) | set(CROSS_ATTN_BLOCKS) | set(MLP_BLOCKS) | set(MIXER_BLOCKS)
    if not ablate_conv:
        # `--skip-conv-ablation` is the control arm: `layer_attn_writers` leaves the convolution
        # alone, so the snapshot is smaller and an estimate that counted it would refuse a run
        # that fits. Only blocks that are mixer-ONLY are dropped: `mixer` itself appears in all
        # three lists, because on NemotronH one child name means four things, and a name alone
        # cannot say which. Counting those is the safe direction, since over-counting a shared
        # name risks a spurious refusal only on architectures that use it.
        blocks -= set(MIXER_BLOCKS) - set(ATTN_BLOCKS) - set(MLP_BLOCKS)
    if any(p in MLP_SIDE_WRITERS for p in parts):
        return True
    if _on_the_layer(parts, DIRECT_WRITERS):
        return True
    return any(p in blocks for p in parts) and any(p in WRITER_PROJECTIONS for p in parts)


#: The fused expert leaves the census looks for. Its own literal on purpose: if the planner's list ever
#: dropped a writer, a census that read the same list would drop it too and report nothing.
_CENSUS_FUSED_LEAVES = FUSED_EXPERT_WRITERS

#: The blocks that are sequence mixers and nothing else, which `--skip-conv-ablation` leaves alone.
_MIXER_ONLY = frozenset(MIXER_BLOCKS) - frozenset(ATTN_BLOCKS) - frozenset(MLP_BLOCKS)


def looks_like_a_writer(name, shape, hidden, *, family=None, ablate_conv=True):
    """Does a layer tensor LOOK like a residual writer by its leaf name and its shape, whatever the planner said?

    This is the census behind the bake's fail-loud accounting. `is_writer_tensor` decides what is
    edited; this decides what ought to be, from different evidence: the projection's leaf name and a
    shape with the hidden size on its residual axis. A tensor it flags that the planner did not pick
    is a writer the edit would have missed, and the bake refuses rather than report a partial edit.

    It is deliberately not the planner's own predicate, or it could never disagree with it. It keeps
    the same exclusion for mixer-only blocks under `--skip-conv-ablation`, because those are left
    alone on purpose and flagging them would refuse the control arm.
    """
    parts = name.split(".")
    if not ablate_conv and any(p in _MIXER_ONLY for p in parts) and not any(
            p in ATTN_BLOCKS or p in MLP_BLOCKS for p in parts):
        return False
    if parts[-1] == "weight" and len(parts) >= 2:
        if any(p in MLP_SIDE_WRITERS for p in parts):
            return len(shape) == 2 and shape[0] == hidden
        return parts[-2] in WRITER_PROJECTIONS and len(shape) == 2 and shape[0] == hidden
    if len(parts) >= 2 and parts[-2] == "experts" and parts[-1] in _CENSUS_FUSED_LEAVES:
        return len(shape) == 3 and hidden in shape[1:]
    if family is not None and _is_declared_bias_writer(parts, family):
        return len(shape) >= 1 and shape[-1] == hidden
    return False


#: The residual writer groups the coverage report names. Every writer the editor plans falls in exactly
#: one, and so does every writer-looking tensor the plan missed. `router` is reported but is not a residual
#: writer: its output is gate logits, so leaving it unedited is correct and is never a refusal.
GROUP_ATTENTION = "attention_out"
GROUP_MIXER = "mixer_out"
GROUP_DENSE = "dense_mlp"
GROUP_SHARED = "shared_expert"
GROUP_ROUTED = "routed_experts"
GROUP_SIDE = "side_writer"
GROUP_BIAS = "bias"
GROUP_OTHER = "other"
GROUP_ROUTER = "router"

#: The plain words a report or a refusal uses for each group. Plain sentences, no hyphens, because these
#: are shown to the person running the edit.
GROUP_LABELS = {
    GROUP_ATTENTION: "attention output",
    GROUP_MIXER: "sequence mixer output (convolution, linear attention or Mamba)",
    GROUP_DENSE: "dense MLP down projection",
    GROUP_SHARED: "shared expert down projection",
    GROUP_ROUTED: "routed expert stack",
    GROUP_SIDE: "per layer side projection",
    GROUP_BIAS: "writer bias",
    GROUP_OTHER: "unclassified writer",
    GROUP_ROUTER: "router",
}

#: The shared expert spellings: Qwen2-MoE and DeepSeek use `shared_expert(s)`, Granite uses `shared_mlp`.
SHARED_EXPERT_NAMES = ("shared_expert", "shared_experts", "shared_mlp")

#: Attention blocks by name. `mixer` is deliberately absent: on NemotronH it holds any block, so only its
#: `o_proj` says it is attention (see `classify_writer`).
_ATTENTION_NAMES = tuple(name for name in ATTN_BLOCKS if name != "mixer")

#: Leaf names that read the residual stream rather than write it. Used only by `residual_shaped`, the
#: name-independent check, so that a square query or key projection is not reported as an unplanned writer.
READER_LEAVES = frozenset({
    "q_proj", "k_proj", "v_proj", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj",
    "qkv_proj", "query_key_value", "c_attn", "in_proj", "in_proj_qkv", "in_proj_qkvz", "in_proj_ba",
    "x_proj", "dt_proj", "gate_proj", "up_proj", "gate_up_proj", "w1", "w3", "fc1", "c_fc",
    "input_linear", "gate", "router", "shared_expert_gate", "embed_tokens", "lm_head", "conv1d",
})

#: Coverage threshold: the share of a residual writer group's bytes that the plan edits must reach this.
#: A residual writer the plan does not edit is a partial abliteration reported as a whole one, so the
#: default is the whole group. Lowering it is a policy choice and needs a recorded decision first.
COVERAGE_THRESHOLD = 1.0


def _leaf(parts):
    """The projection name a tensor is named by, with its `.weight` or `.bias` suffix removed."""
    return parts[-2] if len(parts) >= 2 and parts[-1] in ("weight", "bias") else parts[-1]


def is_bias_name(name):
    """Whether a tensor is a bias by name: a `bias` leaf, or a `_bias` suffix such as `down_proj_bias`."""
    last = name.split(".")[-1]
    return last == "bias" or last.endswith("_bias")


def is_router(name):
    """Whether a tensor is a router gate: the `gate` or `router` projection inside an MLP block.

    The router maps the residual stream to expert logits, so it reads the residual and never writes it.
    """
    parts = name.split(".")
    return (len(parts) >= 2 and parts[-1] == "weight" and parts[-2] in ("gate", "router")
            and any(p in MLP_BLOCKS for p in parts))


def classify_writer(name, family=None):
    """The residual writer group a tensor name belongs to, by name alone.

    Pure labelling. It does not ask whether the planner selects the tensor: the coverage report needs the
    group of a tensor the planner missed, and that is exactly the case where `is_writer_tensor` says no.
    The order matters: a bias first, then the side writers, then the shared expert before the routed stack
    (a shared expert can sit under `mlp`), then attention, then the mixers, then the dense MLP. Unmatched
    names fall to `GROUP_OTHER`, which is still a residual group, so a writer nothing recognises is
    reported and still checked for coverage.
    """
    parts = name.split(".")
    if is_bias_name(name):
        return GROUP_BIAS
    if any(p in MLP_SIDE_WRITERS for p in parts):
        return GROUP_SIDE
    if any(p in SHARED_EXPERT_NAMES for p in parts):
        return GROUP_SHARED
    if "experts" in parts or "output_linear" in parts:
        return GROUP_ROUTED
    leaf = _leaf(parts)
    if leaf == "o_proj" or any(p in _ATTENTION_NAMES for p in parts):
        return GROUP_ATTENTION
    if leaf == "out_proj" or any(p in ("conv", "linear_attn", "mamba", "mlstm_layer", "slstm_layer") for p in parts):
        return GROUP_MIXER
    if leaf == "fc2" or any(p in ("mlp", "feed_forward", "block_sparse_moe", "mixer", "ffn") for p in parts):
        return GROUP_DENSE
    return GROUP_OTHER


def residual_shaped(name, shape, hidden, *, ablate_conv=True):
    """Whether a layer tensor has the hidden size on its residual axis under a leaf name that is no known reader.

    The name-independent half of the coverage check. A tensor that writes the residual stream has the hidden
    size on its output axis: axis 0 of a 2-D Linear, axis 1 of a fused 3-D expert stack (the same test the
    resident walker applies in `cli._writes_residual`). Known readers are excluded by leaf name, because a
    square query projection has that shape too and is not a writer. A tensor flagged here was not named by
    the planner or the census, so it is reported as a warning, not a refusal. Under `--skip-conv-ablation`
    the mixer-only blocks are excluded exactly as the census excludes them.
    """
    parts = name.split(".")
    if not ablate_conv and any(p in _MIXER_ONLY for p in parts) and not any(
            p in ATTN_BLOCKS or p in MLP_BLOCKS for p in parts):
        return False
    if _leaf(parts) in READER_LEAVES:
        return False
    if len(shape) == 2:
        return shape[0] == hidden
    if len(shape) == 3:
        return shape[1] == hidden and shape[0] > 1
    return False


#: Residual paths an edit leaves alone and says so, as child name to class name suffix. Qwen4's per layer
#: embedding (PLE) adds text through a depthwise convolution and an activation after its projections, so
#: no weight projection can clear a direction from what it writes.
UNEDITED_PATHS = {"ple": "PLELayer"}


def is_left_unedited(name, child):
    """Whether a decoder layer's child is a path the edit leaves alone on purpose, and reports."""
    suffix = UNEDITED_PATHS.get(name)
    return suffix is not None and type(child).__name__.endswith(suffix)


def unedited_note(layers):
    """The sentence a result carries about the paths left alone, or None when there are none."""
    if not layers:
        return None
    shown = ", ".join(str(i) for i in sorted(layers))
    return (f"The per layer embedding (PLE) path in layer(s) {shown} is not edited, so some refusal behaviour "
            f"may remain there.")
