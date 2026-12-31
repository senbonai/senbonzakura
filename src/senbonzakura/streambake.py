# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Apply a direction set to a checkpoint that does not fit in memory, one tensor at a time.

WHAT THIS IS FOR

`streaming.py` can read a shard's header, index which tensors make up each layer, read one tensor
by itself and rewrite a shard with some of its tensors replaced. Every one of those existed and
nothing called them. This is the thing that calls them: the edit half of an abliteration, done
without the model ever being resident.

Peak memory is **one tensor**, not one layer and not one model, because `streaming.rewrite_shard`
streams a shard through and hands over one tensor at a time. So a 200 GB checkpoint is edited in
the memory a single `o_proj` needs, and the limit becomes disk rather than RAM.

WHAT THIS IS NOT, AND THE HONEST SHAPE OF THE REMAINING GAP

**It does not extract directions and it cannot.** Extraction is a forward pass, and a forward pass
over a model that does not fit is the expensive half of the problem. So this takes a direction set
as INPUT, which splits the job along the line the hardware already draws:

    extract on a machine that can hold the model  ->  a few MB of directions  ->  bake anywhere

That split is worth more than it looks. A direction set for a 200 GB model is a handful of
megabytes, so the costly step can run on a rented card for an hour and the edit can run on a
laptop, offline, as many times as you like with different strengths.

**It does not search.** The search scores a baked candidate, which means a forward pass per trial,
which is the same wall. Search on a model that fits, and use this for the final edit.

THE DANGER, NAMED AT THE TOP BECAUSE IT DESTROYS DATA

`streaming.rewrite_shard` replaces the shard it is given, in place, by renaming over it. Pointed at
a Hugging Face cache it would silently consume the original checkpoint and leave an abliterated
model wearing the base model's name and path. Every caller of this module therefore works on its
own output directory, and `prepare_output` refuses the cases that would reach a source: an output
that is the source, an output inside the source, a source inside the output, and anything under a
recognised model cache. The guard is a refusal rather than a copy, because a warning about this
would be read after the fact.
"""

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import time

from . import resources, searchedit, streaming
from ._prog import PROG

#: Where the resumable progress lives, inside the output directory so it travels with the work.
PROGRESS_NAME = "senbonzakura-streambake-progress.json"

#: Bumped when the record's shape changes, so an old file is refused rather than misread.
PROGRESS_VERSION = 1

#: Path fragments that mean "this is a library's model cache, not your working copy". Writing into
#: one is the mistake this module most has to avoid, and the names are the ones that actually
#: appear: `huggingface_hub` builds `<cache>/models--org--name/snapshots/<rev>/`.
#: SPELT WITH FORWARD SLASHES AND MATCHED AGAINST A FORWARD-SLASHED PATH, which is a fix rather
#: than a style choice. These were compared against `str(path)`, and on Windows that is
#: `C:\...\huggingface\hub\offload`, so "huggingface/hub", ".cache/torch" and "modelscope/hub"
#: could not match anything on that platform. Three of the six guards were dead on Windows, and
#: it hid because the bare "models--" still caught the usual Hub layout. CI found it on
#: 2026-10-09: the test asserting a cache is refused did not raise there.
#:
#: `os.path.join("models--", "")` used to be here, which is the one marker somebody had made
#: separator-aware, and it is now spelt the same way as the rest.
CACHE_MARKERS = ("huggingface/hub", "huggingface_hub", "models--/", "models--", ".cache/torch", "modelscope/hub")


class StreamBakeError(Exception):
    """Anything that should stop the bake with a sentence a person can act on."""


# ── the output directory, and the guard that keeps a source checkpoint intact ────────


def _resolve(path):
    return pathlib.Path(path).expanduser().resolve()


def looks_like_a_cache(path):
    """Whether this path sits inside a library's model cache.

    A string match, deliberately, and it is checked against the RESOLVED path so a symlink into a
    cache is caught too. It cannot be exhaustive, which is why it is one of four guards rather
    than the only one.

    The comparison is on the forward-slashed form of the path, because the markers carry
    separators and `str()` on Windows does not use the ones they are written with. See
    CACHE_MARKERS for what that cost.
    """
    text = _resolve(path).as_posix()
    return any(marker in text for marker in CACHE_MARKERS if marker)


def check_output_is_safe(source, out):
    """Refuse every arrangement in which baking could reach the source checkpoint.

    Returns None or raises. Four cases, and each one has destroyed somebody's checkpoint in some
    project at some point:

    1. The output IS the source. The obvious one, and the only one most tools check.
    2. The output is inside the source, so the copy lands in the directory being read and the
       shard list grows while it is walked.
    3. The source is inside the output, so preparing the output can delete the source.
    4. The output is in a model cache. Nothing in a cache is a working copy, and a cache entry
       that has been abliterated in place is indistinguishable from the base model it claims to
       be, for every tool on the machine, forever.
    """
    src, dst = _resolve(source), _resolve(out)
    if src == dst:
        raise StreamBakeError(
            f"--out is the model directory itself ({dst}). The bake rewrites shards in place, so "
            f"this would consume the checkpoint it is reading and leave no base model behind. "
            f"Point --out at a new directory."
        )
    if dst.is_relative_to(src):
        raise StreamBakeError(
            f"--out ({dst}) is inside the model directory ({src}). The bake would be writing into "
            f"the tree it is reading. Point --out somewhere outside the model."
        )
    if src.is_relative_to(dst):
        raise StreamBakeError(
            f"the model directory ({src}) is inside --out ({dst}). Preparing the output would "
            f"operate on a tree containing the source. Point --out somewhere outside the model."
        )
    if looks_like_a_cache(dst):
        raise StreamBakeError(
            f"--out ({dst}) is inside a model cache. A cache entry edited in place is "
            f"indistinguishable from the base model it still claims to be, for every tool on this "
            f"machine. Point --out at a working directory of your own."
        )


#: The share of free space a bake plans into. The same 0.9 `resources` uses for every other pool,
#: so two preflights on one machine do not disagree about what "full" means.
OUTPUT_HEADROOM = resources.BUDGET_HEADROOM


def check_room_for_output(source, out, *, log=print):
    """Refuse a bake whose output would not fit in the free space of `out`, before anything is written.

    The output is a copy of every file in the checkpoint, and the shard being rewritten needs its
    temporary file beside it, so the room needed is the whole checkpoint plus the largest shard.
    Under hard links the copy is free, which makes this an overestimate there and exact across
    filesystems. Overestimating is the right way round: a bake refused for want of space that it
    did not need is an inconvenience, and one that starts and fails hours in is not.

    Measured through `resources.Pool`, which is the same arithmetic the streaming budget uses, so
    the refusal and the budget report agree on what "fits" means. Free space that cannot be read
    is reported as SKIPPED with a warning rather than passed, because a check that did not run
    must not look as if it had.
    """
    src, dst = _resolve(source), _resolve(out)
    sizes = [entry.stat().st_size for entry in src.iterdir() if entry.is_file()]
    total = sum(sizes)
    largest = max(
        (entry.stat().st_size for entry in src.iterdir() if entry.is_file() and entry.suffix == ".safetensors"),
        default=0,
    )
    free = resources.free_disk(dst)
    pool = resources.Pool(
        "free disk",
        [("the output checkpoint", total), ("one shard, while it is being rewritten", largest)],
        free,
        headroom=OUTPUT_HEADROOM,
    )
    if not pool.measured:
        log(
            f"  WARNING: could not read the free space at {dst}, so the room check was SKIPPED "
            f"rather than passed. The bake needs about {resources.fmt_bytes(pool.total)}."
        )
        return pool
    if not pool.fits:
        raise StreamBakeError(
            f"{dst} has {resources.fmt_bytes(free)} free, and this bake needs "
            f"{resources.fmt_bytes(total)} for the output and {resources.fmt_bytes(largest)} for the "
            f"shard it rewrites. A bake plans into {int(OUTPUT_HEADROOM * 100)}% of free space, so "
            f"this run is {resources.fmt_bytes(pool.shortfall)} short. Free some space or point "
            f"--out at a drive with room. Nothing was written."
        )
    log(f"  room for the output at {dst}: {resources.fmt_bytes(pool.total)} needed, {resources.fmt_bytes(free)} free")
    return pool


#: The suffix a side file is copied under until the copy is whole. A name ending in it is never a
#: finished file, so a kill during a copy leaves a file that the next run can find and remove.
PART_SUFFIX = ".part"
#: The record in an expanded copy. It describes that copy and is left out of an edited one.
EXPAND_MARKER = "senbonzakura-expand.json"


def _copy_through_part(src, target):
    """Copy `src` to `target` so that `target` only ever holds a complete copy.

    Written to `target.part`, flushed to disk, then renamed into place. The flush comes before the
    rename because a rename of an unflushed file survives a power cut as a file of the right name
    and the wrong length. The failure path removes the part file rather than leaving it, and the
    exception is re-raised, not swallowed.

    Opened read and write for the flush because a read-only handle cannot be flushed on Windows.
    """
    part = target.with_name(target.name + PART_SUFFIX)
    try:
        shutil.copy2(src, part)
        with open(part, "r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(part, target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def prepare_output(source, out, *, log=print):
    """A writable copy of the checkpoint at `out`, and the cheapest one that is still safe.

    HARD LINKS WHERE THE FILESYSTEM ALLOWS IT, AND THE REASON IS NOT ONLY SPEED. `rewrite_shard`
    writes a temporary file and RENAMES it over the shard. A rename replaces a directory entry; it
    does not write through to the inode. So a hard-linked copy costs no bytes and no time, and the
    source's inode is left untouched because the only thing that ever happens to the output path
    is that it stops pointing at it.

    That is a real property of `os.replace` rather than a hope, and
    `test_the_source_checkpoint_is_byte_identical_after_a_bake` is what holds it: if anything here
    ever opens an output shard for in-place writing, the hard link becomes a route into the source
    and that test is what notices.

    Falls back to a real copy across filesystems, where hard links cannot reach. A copy goes through
    a `.part` name and is renamed only when whole, so no half-written file ever keeps a final name.
    A `.part` left by an earlier interrupted run is removed before anything else happens.

    Refuses before creating anything when the room check fails, so a refused run leaves no folder.
    """
    src, dst = _resolve(source), _resolve(out)
    check_output_is_safe(src, dst)
    if not src.is_dir():
        raise StreamBakeError(f"the model directory {src} does not exist or is not a directory.")
    check_room_for_output(src, dst, log=log)
    dst.mkdir(parents=True, exist_ok=True)

    for stale in sorted(dst.glob(f"*{PART_SUFFIX}")):
        stale.unlink()
        log(f"  removed a partial file from an earlier run: {stale.name}")

    linked = copied = 0
    for entry in sorted(src.iterdir()):
        if entry.is_dir() or entry.name in (EXPAND_MARKER, "README.md", "abliteration.json"):
            continue
        target = dst / entry.name
        if target.exists():
            continue
        try:
            os.link(entry, target)
            linked += 1
        except OSError:
            # Cross-device, or a filesystem with no hard links. Both are ordinary.
            _copy_through_part(entry, target)
            copied += 1
    log(f"  output prepared at {dst}: {linked} file(s) hard-linked, {copied} copied")
    return dst


# ── what gets edited, and with which direction ───────────────────────────────────────

#: WHICH HEADS THIS REACHES, because it is not all of them. A prediction head is stored one of two
#: ways and only one of them is covered here. Thirteen models in the architecture corpus put the
#: head INSIDE the decoder stack, as one more index than the config declares: DeepSeek V3, V3.2 and
#: R1, GLM 4.5 through 5.2, Ling 2.6 and 3.0, Step 3.5 and Hy3. Those are the ones `index.head`
#: holds and the ones this policy decides about. Eleven more give the head its OWN stack, under
#: `model.mtp_layers` or a sibling stem, and those tensors land in `shared`: they are not edited
#: under either policy, and `edit` does not reach them. Extending to the own-stack convention is
#: real work and is recorded rather than half-done, because a flag that silently covered one
#: convention and not the other would make the two arms of the experiment incomparable across
#: models without anything saying so.
#:
#: What to do with a multi-token prediction head found inside the decoder stack. `skip` is the
#: default and it is the recorded position: the config's declared layer count excludes the head, so
#: excluding it from the edit is what the declaration means. `edit` exists because the head writes
#: to the residual stream like any other block and whether skipping it helps or hurts has never
#: been measured; the two are the arms of that experiment.
PREDICTION_HEAD_POLICIES = ("skip", "edit")


def plan_edits(index, *, ablate_conv=True, prediction_head="skip", family=None):
    """`{tensor name: layer index}` for every residual writer in the checkpoint.

    Built from `LayerIndex.writers`, which reads `writers.is_writer_tensor`, which is the same
    predicate the resident editor walks. A streaming bake with its own idea of which tensors write
    to the residual stream would be a third hand-kept copy of that list, and the second one had
    already drifted far enough to refuse models the editor handled perfectly well.
    """
    if prediction_head not in PREDICTION_HEAD_POLICIES:
        raise StreamBakeError(
            f"prediction_head is {prediction_head!r} and must be one of {list(PREDICTION_HEAD_POLICIES)}."
        )
    plan = {}
    for i in range(index.count):
        for name in index.writers(i, ablate_conv, family=family):
            plan[name] = i
    if family is not None and index.head:
        from .writers import is_writer_tensor

        # A DECLARED HEAD POLICY IS A CONTRACT, not a default. "skip" means the family's head is carried
        # and never edited, so asking for an edit of it is a contradiction and is refused. A family with
        # no policy whose head holds a writer-looking tensor is refused too: nothing says what that
        # head is for, and the edit would be a guess. Undeclared families keep their old behaviour.
        head_writers = sorted(n for n in index.head if is_writer_tensor(n, ablate_conv, family=family))
        if family.head_policy == "skip" and prediction_head == "edit":
            raise StreamBakeError(
                f"the family {family.model_type!r} declares its prediction head 'skip', so an edit of the head "
                f"is refused. Nothing was written. Run with the default prediction head policy.")
        if family.head_policy is None and head_writers:
            raise StreamBakeError(
                f"the family {family.model_type!r} has no declared head policy, and its prediction head holds "
                f"writer-looking tensors ({', '.join(head_writers[:3])}). Nothing was written. Declare the head "
                f"policy in writers.FAMILY_LAYOUTS before a bake can say what it did with them.")
    if prediction_head == "edit" and index.head:
        from .writers import is_writer_tensor

        # THE DEEPEST POSITION, and the choice is worth stating because there is no obviously
        # right answer. A prediction head reads the residual stream after the last decoder block,
        # so the position whose directions describe what it sees is the last one; the direction
        # set carries no entry of its own for a block the config does not count. Using the deepest
        # available set is the closest honest approximation and the arm that measures whether
        # editing the head helps at all is the same arm that would make a better choice possible.
        for name in index.head:
            if is_writer_tensor(name, ablate_conv):
                plan[name] = index.count - 1
    return plan


def _unedited_layers(index):
    """The layers holding a path the edit leaves alone on purpose (`writers.UNEDITED_PATHS`), by name."""
    from .writers import UNEDITED_PATHS

    return {i for i, names in enumerate(index.layers) if any(set(n.split(".")) & set(UNEDITED_PATHS) for n in names)}


def check_writer_slots(index, plan, family, config=None):
    """Refuse when the planner's full topology does not hold the slots the family declares, before anything is written.

    Each decoder layer must hold the slots the family declares for it (`expected_writer_slots`), so the
    total is the sum of those per-layer counts. A plan that disagrees means the planner and the
    declaration describe two different models, and a bake that ran would report a complete edit of a
    model the declaration does not say it is. Head writers are not decoder layers and are not counted.
    Returns the total.

    Pass the plan with convolutions counted (`ablate_conv=True`). `--skip-conv-ablation` leaves them out
    on purpose, as a control arm, and a declaration describes the architecture rather than the arm.
    """
    from .writers import expected_writer_slots, writer_slot

    slots = {i: set() for i in range(index.count)}
    for name, i in plan.items():
        if name in index.layers[i]:
            slots[i].add(writer_slot(name))
    expected = {i: expected_writer_slots(family, i, config) for i in range(index.count)}
    wrong = [(i, len(found), expected[i]) for i, found in sorted(slots.items()) if len(found) != expected[i]]
    total = sum(len(found) for found in slots.values())
    if wrong:
        shown = ", ".join(f"layer {i} holds {n} (declared {m})" for i, n, m in wrong[:4])
        more = f" (and {len(wrong) - 4} more layers)" if len(wrong) > 4 else ""
        raise StreamBakeError(
            f"the family {family.model_type!r} declares {_declared_slots_text(family)} per decoder layer, so "
            f"{index.count} layer(s) should hold {sum(expected.values())}, but the planner selected {total}: "
            f"{shown}{more}. Nothing was written. The declaration in writers.FAMILY_LAYOUTS and the planner "
            f"disagree, so one of them is wrong and needs fixing before a bake can say it edited every writer.")
    return total


def _declared_slots_text(family):
    """The slot count a declaration states, in words, for a refusal that quotes it."""
    if not family.dense_layers:
        return f"{family.writer_slots_per_layer} writer slot(s)"
    return (f"{family.dense_writer_slots} writer slot(s) in each of its first {family.dense_layers} layer(s) "
            f"and {family.writer_slots_per_layer} in each later layer")


#: The file a resident save writes a source's prediction-head tensors to, beside the model's own shards.
MTP_SHARD_NAME = "model-mtp.safetensors"


def _declared_prediction_blocks(cfg):
    """How many prediction blocks a config declares past its decoder, 0 when it declares none."""
    n = cfg.get("num_nextn_predict_layers")
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 0


def stage_prediction_head(source, out, *, log=print):
    """Write a source's prediction-head tensors, unchanged, to `out/MTP_SHARD_NAME`, before the source can go.

    A resident save goes through transformers, which does not load a prediction head, so the saved model
    would otherwise lose it. The copy is made here, while the source still exists, because the
    `--free-base-model` path deletes the source before the save runs. The file carries the final name
    in `out`, which transformers never writes, so staging is idempotent and needs no cleanup.

    Refuses when the source's config declares a prediction block that the source does not hold, because
    the saved model would then promise a block it lacks. Returns the number of tensors staged, which is 0
    when neither side holds a head. Policy A: the head is copied byte for byte and is never edited.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    from .writers import family_for_config

    source, out = pathlib.Path(source), pathlib.Path(out)
    cfg = streaming.top_config(source)
    family = family_for_config(cfg)
    index = streaming.index_layers(source, decoder_prefixes=None if family is None else family.decoder_prefixes)
    declared = _declared_prediction_blocks(cfg)
    if declared and not index.head:
        raise StreamBakeError(
            f"{source}: the config declares {declared} prediction block(s), but the source holds no prediction "
            f"head tensors. Nothing was carried. The saved model would promise a block it lacks.")
    if not index.head:
        return 0

    by_shard = {}
    for name, (shard, _tensor) in sorted(index.head.items()):
        by_shard.setdefault(shard, []).append(name)
    carried = {}
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(shard), framework="pt") as handle:
            for name in names:
                carried[name] = handle.get_tensor(name).contiguous()
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (MTP_SHARD_NAME + ".tmp")
    save_file(carried, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, out / MTP_SHARD_NAME)
    log(f"  staged {len(carried)} prediction-head tensor(s) unchanged for the saved model")
    return len(carried)


def index_prediction_head(out, *, log=print):
    """Name a staged prediction-head shard in the saved model's index, so every index reader finds it.

    Returns the number of tensors indexed, which is 0 when nothing was staged. The index is the one the
    save wrote, or a new one over the single `model.safetensors` when the save wrote no index.
    """
    from safetensors import safe_open

    out = pathlib.Path(out)
    shard = out / MTP_SHARD_NAME
    if not shard.exists():
        return 0
    with safe_open(str(shard), framework="pt") as handle:
        carried = list(handle.keys())
    index_path = out / "model.safetensors.index.json"
    if index_path.exists():
        doc = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        single = out / "model.safetensors"
        if not single.exists():
            raise StreamBakeError(f"{out}: no model.safetensors or index to name the prediction head in")
        with safe_open(str(single), framework="pt") as handle:
            keys = list(handle.keys())
        doc = {"metadata": {"total_size": os.path.getsize(single)},
               "weight_map": dict.fromkeys(keys, "model.safetensors")}
    doc["weight_map"].update(dict.fromkeys(carried, MTP_SHARD_NAME))
    doc.setdefault("metadata", {})["total_size"] = int(doc["metadata"].get("total_size", 0)) + os.path.getsize(shard)
    tmp_index = out / "model.safetensors.index.json.tmp"
    tmp_index.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    os.replace(tmp_index, index_path)
    return len(carried)


def carry_prediction_head(source, out, *, log=print):
    """Stage a source's prediction head into a saved model and index it. Returns the number of tensors carried."""
    staged = stage_prediction_head(source, out, log=log)
    indexed = index_prediction_head(out, log=log)
    if staged != indexed:
        raise StreamBakeError(f"{out}: staged {staged} prediction-head tensor(s) but indexed {indexed}")
    return indexed


def skipped_writers(index, *, ablate_conv=True, family=None):
    """Writer-shaped tensors outside every declared decoder stack, as sorted `(stack, tensor)` pairs.

    A vision or audio tower can hold residual-looking projections. They are not the decoder's, so they
    are never edited, and this names them so the report can say what was left alone and why.
    """
    from .writers import is_writer_tensor, stack_of

    return sorted((stack_of(name), name) for name in index.shared
                  if is_writer_tensor(name, ablate_conv, family=family))


def _skipped_record(skipped):
    """The skipped writers as plain records for the bake's return value, so a caller can report them."""
    return [{"stack": stack, "tensor": name} for stack, name in skipped]


def _report_skipped(skipped, family, log):
    """Say, in the bake's own log, which writers were deliberately skipped and which stack each sits in."""
    if not skipped:
        return
    stacks = {}
    for stack, name in skipped:
        stacks.setdefault(stack, []).append(name)
    log(f"  deliberately skipped {len(skipped)} residual writer(s) outside the declared decoder stack "
        f"{', '.join(family.decoder_prefixes)}. None of them is edited:")
    for stack, names in sorted(stacks.items()):
        log(f"    {stack}: {len(names)} tensor(s), e.g. {names[0]}")


def unreachable_layers(index, plan):
    """Layer indices with no editable tensor, which is a finding rather than an error.

    A layer holding no residual writer is normal for some architectures, a bare mixture-of-experts
    block or a recurrent one, and it is also exactly what a name predicate looks like when it has
    met an architecture it does not know. The bake cannot tell those apart, so it reports the
    count and lets a person decide, instead of either refusing a legitimate model or editing a
    third of the stack while announcing success.
    """
    reached = set(plan.values())
    return tuple(i for i in range(index.count) if i not in reached)


def _located(index):
    """Every indexed tensor's (shard, tensor), whether it sits in a layer, the prediction head, or the shared part."""
    found = {}
    for layer in index.layers:
        found.update(layer)
    found.update(index.head)
    found.update(index.shared)
    return found


def _shard_of(index):
    return {name: shard for name, (shard, _t) in _located(index).items()}


def unplanned_writers(index, plan, hidden, *, ablate_conv=True, family=None):
    """Every layer tensor that looks like a residual writer by name and shape and that the plan did not pick.

    The fail-loud accounting for the planner. An empty answer is the only one that lets a bake say it
    edited every writer. Found on 2026-11-04: gpt-oss's fused expert `down_proj` was never planned,
    the bake reported "2 tensors to edit" and "unreachable: []", and the run succeeded having edited
    only attention. This is what refuses that shape of result, whatever the planner's predicate says.
    """
    from .writers import looks_like_a_writer

    missed = []
    for i in range(index.count):
        for name, (_shard, tensor) in index.layers[i].items():
            if name in plan:
                continue
            if looks_like_a_writer(name, tensor.shape, hidden, family=family, ablate_conv=ablate_conv):
                missed.append((i, name))
    return missed


#: How many unclassified tensors a report names. The count is always exact. The list is capped, so a
#: checkpoint with a pathological name set cannot grow the report without bound.
UNCLASSIFIED_EXAMPLES = 8


def _empty_group():
    return {"present": 0, "edited": 0, "present_bytes": 0, "edited_bytes": 0}


def writer_coverage(index, plan, hidden, *, ablate_conv=True, family=None):
    """What the edit reached, group by group, against every residual writer the checkpoint holds.

    A layer tensor is PRESENT when the planner selected it or the census names it as a writer. Its group is
    its name's classification (`writers.classify_writer`). A tensor with the hidden size on its residual axis
    that neither names: it is counted as unclassified, the case a name predicate cannot see. Router gates
    are counted apart, because they read the residual and their output is gate logits. The head is not part
    of this report: its writers follow the head policy and are checked there.

    The index is streamed layer by layer and only per group counters are kept, so memory is bounded by the
    number of groups, not by the checkpoint.
    """
    from .writers import classify_writer, is_router, looks_like_a_writer, residual_shaped

    groups = {}
    routers = 0
    unclassified = 0
    examples = []
    for i in range(index.count):
        for name, (_shard, tensor) in index.layers[i].items():
            planned = name in plan
            if not planned and not looks_like_a_writer(
                    name, tensor.shape, hidden, family=family, ablate_conv=ablate_conv):
                if is_router(name):
                    routers += 1
                elif residual_shaped(name, tensor.shape, hidden, ablate_conv=ablate_conv):
                    unclassified += 1
                    if len(examples) < UNCLASSIFIED_EXAMPLES:
                        examples.append(f"layer {i} {name}")
                continue
            rec = groups.setdefault(classify_writer(name, family), _empty_group())
            rec["present"] += 1
            rec["present_bytes"] += tensor.nbytes
            if planned:
                rec["edited"] += 1
                rec["edited_bytes"] += tensor.nbytes
    return {
        "groups": {group: dict(groups[group]) for group in sorted(groups)},
        "routers": routers,
        "unclassified": unclassified,
        "unclassified_examples": examples,
    }


def check_coverage(coverage, threshold=None, *, declared=False):
    """Refuse before a byte is written when the edit leaves a residual writer it can see untouched.

    Three refusals. A group that is present and edited none of it. A group edited below the threshold. And,
    for a declared family only, any unclassified residual-shaped tensor: a family with a declared layout has
    something to check an unnamed writer against, so an unnamed one there is a gap rather than a judgement
    call. An undeclared family has nothing to check against, so its unclassified tensors are a warning in
    `_report_coverage`, not a refusal.

    The default threshold is `writers.COVERAGE_THRESHOLD`, the whole group. At that default the group checks
    agree with `unplanned_writers`, which names the tensors; the group form names the group a person can act
    on and is the one place a lower threshold would be set.
    """
    from .writers import COVERAGE_THRESHOLD, GROUP_LABELS

    threshold = COVERAGE_THRESHOLD if threshold is None else threshold
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
        raise ValueError(f"the coverage threshold must be a share above zero and at most one, not {threshold!r}")
    if declared and coverage["unclassified"]:
        shown = ", ".join(coverage["unclassified_examples"])
        more = "" if coverage["unclassified"] <= len(coverage["unclassified_examples"]) else (
            f" (and {coverage['unclassified'] - len(coverage['unclassified_examples'])} more)")
        raise StreamBakeError(
            f"{coverage['unclassified']} tensor(s) in this checkpoint have the hidden size on their residual axis "
            f"under a name that no writer group recognises, and the edit does not touch them: {shown}{more}. "
            f"Nothing was written. This family has a declared layout, so an unnamed residual writer here is a gap "
            f"in the editor, not a judgement call. Name the writer's group in writers.py before a bake can say it "
            f"edited every writer.")
    for group, rec in coverage["groups"].items():
        label = GROUP_LABELS[group]
        if rec["present"] and not rec["edited"]:
            raise StreamBakeError(
                f"this checkpoint holds {rec['present']} {label} tensor(s) ({rec['present_bytes'] / 1e9:.2f} GB) that "
                f"write the residual stream, and the edit touches none of them. Nothing was written. A removal that "
                f"leaves this group untouched reports success on a model whose refusal is still there. The tensors "
                f"need a place in writers.py before a bake can say it edited them.")
        if rec["present_bytes"] and rec["edited_bytes"] < threshold * rec["present_bytes"]:
            share = rec["edited_bytes"] / rec["present_bytes"]
            raise StreamBakeError(
                f"the edit reaches {share:.1%} of the {label} bytes ({rec['edited']} of {rec['present']} tensors), "
                f"which is below the required {threshold:.1%}. Nothing was written. Refusing rather than reporting "
                f"a partial removal as a whole one.")


def _report_coverage(coverage, log):
    """Say, in the bake's own log, what the edit reached in each residual writer group, and what it left alone."""
    from .writers import GROUP_LABELS

    if not coverage["groups"] and not coverage["routers"] and not coverage["unclassified"]:
        return
    log("  residual writers by group, edited of present:")
    for group, rec in coverage["groups"].items():
        log(f"    {GROUP_LABELS[group]}: {rec['edited']} of {rec['present']} tensor(s), "
            f"{rec['edited_bytes'] / 1e9:.2f} of {rec['present_bytes'] / 1e9:.2f} GB")
    if coverage["routers"]:
        log(f"    {GROUP_LABELS['router']}: {coverage['routers']} tensor(s), left alone by design because the router "
            f"outputs gate logits and never writes the residual stream")
    if coverage["unclassified"]:
        log(f"  WARNING: {coverage['unclassified']} tensor(s) have the hidden size on their residual axis under a "
            f"name no writer group recognises, and none of them is edited, e.g. "
            f"{', '.join(coverage['unclassified_examples'])}. Check one before trusting the result.")


def writer_layout(name, family, shape, hidden):
    """How one planned tensor is laid out, which decides which axis the edit writes on.

    Only a fused expert `down_proj` can be input-major, and the bias of a writer has no layout at all:
    it is a vector over the hidden axis. A fused expert `down_proj` with no declared family layout is
    resolved from its shape, and refused when the shape does not prove the orientation, so it is never
    guessed. Everything else is the default.
    """
    from .writers import OUTPUT_MAJOR, is_fused_expert_writer, resolve_expert_layout

    if is_fused_expert_writer(name):
        return resolve_expert_layout(family.expert_down if family is not None else None, shape, hidden)
    return OUTPUT_MAJOR


def apply_direction(raw, tensor, directions, *, strength, sparsity, rounds, restore_norms,
                    layout="output_major", bias=False):
    """One tensor's bytes in, the edited bytes out, same dtype and same length.

    The projection is the resident one, imported rather than reimplemented: this module exists to
    change WHERE the weights come from, never what the edit is. A second implementation of the
    orthogonalisation would be a second thing to keep correct, and the whole value of the
    comparison between a streamed bake and a resident one is that the arithmetic is shared.
    """
    import torch

    from .cli import orthogonalize_np_, orthogonalize_np_3d_, project_bias_

    dtype = streaming.torch_dtype(tensor.dtype)
    # `bytearray`, because `frombuffer` on immutable bytes yields a non-writable tensor and the
    # orthogonaliser writes in place. Same bytes, same single copy.
    flat = torch.frombuffer(bytearray(raw), dtype=dtype)
    W = flat.reshape(tensor.shape)
    # The resident editor reports its refusals by exiting. The streamed bake reports every refusal as
    # StreamBakeError, so one that reaches it from the shared projection is translated here, once.
    try:
        if bias:
            if W.ndim not in (1, 2):
                raise StreamBakeError(
                    f"{tensor.name!r} is a bias of shape {tensor.shape}, which is not a vector or a per-expert stack"
                )
            project_bias_(W, directions, strength)
        elif W.ndim == 2:
            orthogonalize_np_(W, directions, strength, sparsity, rounds, restore_norms=restore_norms)
        elif W.ndim == 3:
            orthogonalize_np_3d_(W, directions, strength, sparsity, rounds, restore_norms=restore_norms,
                                 layout=layout)
        else:
            raise StreamBakeError(
                f"{tensor.name!r} has shape {tensor.shape}, which is neither a 2-D residual writer nor "
                f"a 3-D stacked-expert one. The editor knows how to project those two and this is "
                f"refused rather than reshaped into something that would project cleanly and mean "
                f"nothing."
            )
    except SystemExit as e:
        raise StreamBakeError(f"{tensor.name!r}: {e.code}") from e
    # THROUGH `view(torch.uint8)` AND NOT `.numpy()`. numpy has no bfloat16, so `.numpy()` raises
    # `Got unsupported ScalarType BFloat16` on the dtype most published checkpoints are stored in:
    # the bake worked on float32 and float16 and could not write a bf16 shard at all. Found by a
    # parity test that covered the three dtypes a real checkpoint uses rather than the one the
    # fixture happened to be written in. Reinterpreting the bytes needs no dtype support, so this
    # path is also the one that keeps working when a checkpoint arrives in an 8-bit float.
    out = W.reshape(-1).contiguous().view(torch.uint8).numpy().tobytes()
    if len(out) != len(raw):
        raise StreamBakeError(
            f"{tensor.name!r} came back as {len(out)} bytes from {len(raw)}, so the edit changed "
            f"the dtype or the shape. The shard header is written back byte for byte and would "
            f"then describe a tensor that is not there."
        )
    return out


# ── resumability, keyed so a different edit cannot resume somebody else's ────────────


def directions_digest(directions, *, strength, sparsity, rounds, restore_norms, ablate_conv, prediction_head="skip",
                      recipe=None):
    """A digest of the whole edit, not just the directions.

    THE KEY INCLUDES THE PARAMETERS ON PURPOSE. The failure this prevents is the quiet one:
    resuming a half-finished bake with a different strength leaves a checkpoint whose early shards
    were edited at one strength and its late ones at another, and no field anywhere records that.
    It would load, run, and score, and every number taken from it would be about a model that
    nobody designed.
    """
    import numpy as np

    h = hashlib.sha256()
    arr = np.asarray(directions if not hasattr(directions, "numpy") else directions.numpy(), dtype=np.float32)
    h.update(b"senbonzakura-streambake\0")
    h.update(repr(arr.shape).encode())
    h.update(arr.tobytes())
    for name, value in (
        ("strength", strength),
        ("sparsity", sparsity),
        ("rounds", rounds),
        ("restore_norms", restore_norms),
        ("ablate_conv", ablate_conv),
        ("prediction_head", prediction_head),
    ):
        h.update(f"\0{name}={value!r}".encode())
    if recipe is not None:
        h.update(recipe.weights.tobytes())
        h.update(recipe.directions.tobytes())
    return h.hexdigest()[:32]


def read_progress(out):
    """The progress record, or an empty one. A record that cannot be read is refused, not ignored.

    An unreadable progress file is the one case where carrying on is worse than stopping: it means
    some shards may already carry the edit, and a bake that starts from zero would apply the
    projection to them a second time. Twice-projected weights are not a louder edit, they are a
    different and undocumented one.
    """
    path = pathlib.Path(out) / PROGRESS_NAME
    if not path.is_file():
        return {"version": PROGRESS_VERSION, "digest": None, "done": []}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise StreamBakeError(
            f"{path} exists and could not be read ({e}). Some shards in {out} may already carry "
            f"the edit, so starting again would project them twice. Delete the output directory "
            f"and re-run, or restore the file."
        ) from e
    if doc.get("version") != PROGRESS_VERSION:
        raise StreamBakeError(
            f"{path} was written by a different version of this tool (found "
            f"{doc.get('version')!r}, this is {PROGRESS_VERSION}). Refusing to guess which shards "
            f"it means. Delete the output directory and re-run."
        )
    doc.setdefault("done", [])
    return doc


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(FINGERPRINT_READ), b""):
            digest.update(chunk)
    return digest.hexdigest()


#: The read size for hashing a shard on resume.
FINGERPRINT_READ = 8 << 20


def _settle_pending(out, progress):
    """Resolve the shard the last run was renaming when it stopped, and say whether the record changed.

    The intent is written before each rename, and the rename is atomic, so the shard on disk is either the
    recorded edit or the original file, and no third state exists. A matching hash means the rename happened:
    the shard is recorded done now, and is not projected a second time. Any other hash means it did not
    happen: the shard is the original and is simply edited again. A missing shard is refused, because then
    nothing is known.
    """
    pending = progress.pop("pending", None)
    if pending is None:
        return False
    name = pending["shard"]
    path = pathlib.Path(out) / name
    if not path.is_file():
        raise StreamBakeError(
            f"{PROGRESS_NAME} records that {name} was being rewritten, and the file is not in {out}. Nothing is "
            f"known about its state, so nothing is resumed. Delete the output directory and re-run.")
    if _sha256_file(path) == pending["sha256"] and name not in progress["done"]:
        progress["done"].append(name)
    return True


def write_progress(out, doc):
    """Atomically, because an interrupted write here is the record that says what was done."""
    path = pathlib.Path(out) / PROGRESS_NAME
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def shards_to_do(index, progress, digest):
    """Which shards still need the edit, refusing a resume that is not the same edit."""
    recorded = progress.get("digest")
    if recorded is not None and recorded != digest:
        raise StreamBakeError(
            f"{PROGRESS_NAME} records a part-finished bake with edit digest {recorded} and this "
            f"run's edit is {digest}. Resuming would leave some shards edited one way and the "
            f"rest another, in one checkpoint, with nothing recording the difference. Delete the "
            f"output directory to start this edit from scratch."
        )
    done = set(progress.get("done", []))
    return [s for s in index.shards() if pathlib.Path(s).name not in done]


# ── the pre-flight, which runs before a single byte is written ───────────────────────


def _check_direction_shape(index, arr):
    """`(positions, K, hidden)` of a direction set that can cover this checkpoint's layers, refused otherwise."""
    if arr.ndim != 3:
        raise StreamBakeError(
            f"the direction set has shape {arr.shape}; it must be [positions, K, hidden]. One set "
            f"per residual-stream position, which is one more than the layer count."
        )
    positions, K, hidden = arr.shape
    if positions < index.count + 1:
        raise StreamBakeError(
            f"the direction set covers {positions} residual positions and this model has "
            f"{index.count} layers, which needs {index.count + 1}: position 0 is the embedding "
            f"output and layer i reads position i+1. A set this short would leave the deepest "
            f"layers unedited while the run reported success."
        )
    if K < 1:
        raise StreamBakeError("the direction set holds no directions, so there is nothing to ablate.")
    return positions, K, hidden


def preflight(index, directions, *, out, plan, log=print):
    """Everything that can be checked without editing. Raises on anything fatal.

    Baseline 2.1: a long job checks what it needs before it starts, not half way through. The
    expensive failure here is a bake that runs for an hour and then meets a layer with no
    direction, having already rewritten two thirds of the shards.
    """
    import numpy as np

    arr = np.asarray(directions, dtype=np.float32)
    positions, K, hidden = _check_direction_shape(index, arr)

    # A tuple, `(hidden, kv_heads, head_dim)`, each None where the config does not say. Read from
    # the same config section the layer count came from, which is why it is asked of `streaming`
    # rather than re-read here: a multimodal checkpoint nests the text model's hidden size and a
    # reader taking the depth from one section and the width from another looks consistent.
    declared, _kv, _head = streaming.geometry(index.root)
    if declared is not None and declared != hidden:
        raise StreamBakeError(
            f"the direction set is {hidden}-dimensional and this checkpoint declares a hidden size "
            f"of {declared}. These are directions for a different model, and projecting with them "
            f"would produce a checkpoint that loads and means nothing."
        )

    if not plan:
        raise StreamBakeError(
            f"no tensor in this checkpoint was recognised as a residual writer, so there is "
            f"nothing to edit. {index!r}. Either the architecture is one `writers.py` has not met, "
            f"or this is not a decoder checkpoint."
        )

    missing = unreachable_layers(index, plan)
    if missing:
        shown = list(missing[:8]) + (["..."] if len(missing) > 8 else [])
        log(
            f"  WARNING: {len(missing)} of {index.count} layers hold no recognised residual "
            f"writer and will not be edited: {shown}"
        )
        log(
            "           That is normal for some architectures and is also what an unrecognised "
            "one looks like. Check one of those layers before trusting the result."
        )

    widest_at, widest_bytes = index.widest()
    biggest = max((t.nbytes for layer in index.layers for _s, t in layer.values()), default=0)
    log(f"  {index.count} layers across {len(index.shards())} shard(s); {len(plan)} tensor(s) to edit")
    log(
        f"  widest layer is {widest_at} at {widest_bytes / 1e9:.2f} GB, and the largest single "
        f"tensor is {biggest / 1e6:.1f} MB, which is the peak memory this needs"
    )

    # A second guard, kept on purpose: `prepare_output` measured the checkpoint before the folder
    # existed, and this one sees the folder as it is now, which is the only check that catches a
    # resumed bake whose output drive has filled since. One shard is rewritten at a time, to a
    # temporary file beside it, so the headroom needed is the largest shard rather than the whole
    # checkpoint.
    free = shutil.disk_usage(out).free
    largest_shard = max((os.path.getsize(s) for s in index.shards()), default=0)
    if free < largest_shard * 1.1:
        raise StreamBakeError(
            f"{out} has {free / 1e9:.2f} GB free and the largest shard is "
            f"{largest_shard / 1e9:.2f} GB. Each shard is rewritten to a temporary file beside "
            f"itself before replacing it, so the bake needs that much headroom and would fail "
            f"part way through a shard."
        )
    log(f"  {free / 1e9:.2f} GB free, largest shard {largest_shard / 1e9:.2f} GB, so there is room")
    return {
        "positions": positions,
        "K": K,
        "hidden": hidden,
        "to_edit": len(plan),
        "layers": index.count,
        "unreachable": list(missing),
        "peak_tensor_bytes": biggest,
    }


def check_orthonormal(directions, layers, K):
    """Refuse a direction set whose used rows are not orthonormal, before any byte is written.

    THE BAKE IS A PROJECTION ONLY FOR AN ORTHONORMAL BASIS. The edit computes `R^T (R W)`, and that
    removes the span of R, and removes it exactly, only when the rows of R are orthonormal. A basis
    with a row of squared norm 9 is baked without error and is a different edit: the stronger row is
    removed three times over and the others are left alone. Nothing downstream can tell, because the
    run completes and reports success. This was reproduced on 2026-10-14 with the conformance
    fixture, which baked a layer whose Gram diagonal was `[9, 1]`.

    Checked on the rows the bake actually uses (the first K of each layer's set), against the same
    tolerance the reference applier enforces, so the two tools refuse the same files. Empty slots
    are skipped, as they are everywhere in this module.
    """
    import numpy as np

    from .cli import ORTHONORMAL_TOL

    arr = np.asarray(directions, dtype=np.float64)
    for layer in sorted(set(layers)):
        rows = arr[layer + 1, :K, :]
        live = rows[np.linalg.norm(rows, axis=-1) > DIRECTION_EPSILON]
        if live.shape[0] == 0:
            continue
        gram = live @ live.T
        deviation = float(np.abs(gram - np.eye(live.shape[0])).max())
        if deviation > ORTHONORMAL_TOL:
            raise StreamBakeError(
                f"the direction set for layer {layer} is not orthonormal: its {live.shape[0]} "
                f"non-empty row(s) have a worst Gram deviation of {deviation:.2e}, and the "
                f"tolerance is {ORTHONORMAL_TOL:.0e}. The edit removes the span of these rows only "
                f"when they are orthonormal, so baking would produce a different model and report "
                f"success. Re-extract the directions, or orthonormalise them, before baking."
            )


# ── the over editing guard ───────────────────────────────────────────────────────────

#: The directions file field holding each MoE layer's router picks on the refusal prompts.
ROUTER_PICKS_KEY = "router_picks"


def router_picks_provenance(picks):
    """The provenance field for a run's router picks, empty when none were recorded."""
    return {ROUTER_PICKS_KEY: json.dumps(picks, sort_keys=True)} if picks else {}


def _picks_from(meta):
    """`{layer index: FiringReport}` from a directions file's provenance, refused when it cannot be read."""
    if ROUTER_PICKS_KEY not in meta:
        return {}
    from . import expertrouter

    try:
        return {
            int(layer): expertrouter.FiringReport(
                experts=int(r["experts"]), k=int(r["k"]), tokens=int(r["tokens"]),
                counts=tuple(int(c) for c in r["counts"]))
            for layer, r in json.loads(meta[ROUTER_PICKS_KEY]).items()
        }
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        raise StreamBakeError(
            f"the router picks in this directions file cannot be read ({type(e).__name__}: {e}), so the over "
            f"editing guard cannot judge the edit. Nothing was written. Extract the directions again.") from e


def _expert_of(name):
    """For a tensor inside an expert stack: the expert number in its name, or None for a fused stack.

    Returns False for a tensor that is not an expert's weight.
    """
    parts = name.split(".")
    if "experts" not in parts:
        return False
    at = parts.index("experts")
    if parts[at + 1].isdigit():
        return int(parts[at + 1])
    return None if parts[at + 1:] in ([parts[-1]], [parts[-2], "weight"]) else False


def _edited_by(name, shard_tensor, new, report):
    """The experts one planned tensor's edit changes, from its bytes before and after."""
    import torch

    from . import moeguard

    shard, tensor = shard_tensor
    expert = _expert_of(name)
    dtype = streaming.torch_dtype(tensor.dtype)
    before, after = (torch.frombuffer(bytearray(raw), dtype=dtype).reshape(tensor.shape)
                     for raw in (streaming.read_tensor(shard, tensor), new))
    if expert is None:
        if before.ndim < 2 or before.shape[0] != report.experts:
            raise StreamBakeError(
                f"{name} has shape {tensor.shape}, and the directions file records {report.experts} experts for "
                f"this layer. These directions are for a different model. Nothing was written.")
        return moeguard.edited_experts(before, after)
    if expert >= report.experts:
        raise StreamBakeError(
            f"{name} belongs to expert {expert}, and the directions file records {report.experts} experts for "
            f"this layer. These directions are for a different model. Nothing was written.")
    return [expert] if moeguard.edited_experts(before.reshape(1, -1), after.reshape(1, -1)) else []


def tensor_edit(name, layer, *, directions, mode, K, strength, recipe):
    """`(directions, strength)` for one planned tensor, or None when the edit leaves it alone.

    With a recipe this is what the search applied. Without one it is one flat strength, on each layer's own
    set or on the shared set in `single` mode.
    """
    import numpy as np

    if recipe is not None:
        return recipe.edit_for(name, layer)
    return np.asarray(directions)[1 if mode == "single" else layer + 1, :K, :], strength


def over_edit_guard(
    source,
    directions,
    meta,
    *,
    K=None,
    strength=1.0,
    sparsity=0.0,
    rounds=0,
    restore_norms=True,
    ablate_conv=True,
    mode="per_layer",
    prediction_head="skip",
    recipe=None,
    log=print,
):
    """Judge the edit a bake would make, before anything is written. `source` is only read.

    Only check C can run here, on the router picks the directions file recorded: check A needs replies from
    the edited model, and nothing here runs it. An MoE layer with no recorded picks, or with expert weights
    that cannot be compared one expert at a time, is reported as not checked.
    """
    import numpy as np
    import torch

    from . import moeguard
    from .writers import bias_policy, family_for_config, is_router

    source = pathlib.Path(source)
    if not source.is_dir():
        return None
    picks = _picks_from(meta)
    family = family_for_config(streaming.top_config(source))
    index = streaming.index_layers(source, decoder_prefixes=None if family is None else family.decoder_prefixes)
    arr = np.asarray(directions, dtype=np.float32)
    _positions, have, hidden = _check_direction_shape(index, arr)
    K = have if K is None else min(int(K), have)
    plan = plan_edits(index, ablate_conv=ablate_conv, prediction_head=prediction_head, family=family)
    if recipe is not None:
        _check_recipe(recipe, index, hidden)
    biases = set(bias_policy(family))

    per_expert, unchecked = [], []
    for i in range(index.count):
        names = sorted(index.layers[i])
        stacks = [n for n in names if n in plan and _expert_of(n) is not False]
        if not stacks and not any(is_router(n) or _expert_of(n) is not False for n in names):
            continue
        if not stacks or i not in picks:
            unchecked.append(f"layer {i}")
            continue
        edited = set()
        for name in stacks:
            shard, tensor = index.layers[i][name]
            parts = name.split(".")
            found = tensor_edit(name, i, directions=arr, mode=mode, K=K, strength=strength, recipe=recipe)
            if found is None:
                continue
            new = apply_direction(
                streaming.read_tensor(shard, tensor), tensor, torch.from_numpy(np.ascontiguousarray(found[0])),
                strength=found[1], sparsity=sparsity, rounds=rounds, restore_norms=restore_norms,
                layout=writer_layout(name, family, tensor.shape, hidden),
                bias=name.endswith("_bias") or (parts[-1] == "bias" and parts[-2] in biases),
            )
            edited.update(_edited_by(name, (shard, tensor), new, picks[i]))
        per_expert.append((f"layer {i}", picks[i], sorted(edited)))
    try:
        verdict = moeguard.check_over_edit(None, per_expert, unchecked_layers=unchecked)
    except moeguard.OverEditError as stop:
        raise StreamBakeError(f"the over editing guard stopped this edit, so nothing was written. {stop}") from stop
    log(f"  over editing guard passed. {verdict['checks_sentence']}")
    return {**verdict, "per_expert": per_expert}


# ── the bake ─────────────────────────────────────────────────────────────────────────


def _refuse_undeclared_expert_layouts(index, plan, hidden, family):
    """Refuse before a byte is written when a planned expert stack's orientation is not declared or provable.

    Found 2026-11-04: a renamed gpt-oss with equal sizes planned its expert `down_proj` and edited it on
    the wrong axis, and the run reported success. Resolving every planned orientation here, from the
    headers, means the refusal is made once, before any shard is rewritten.
    """
    from .writers import UndeclaredExpertLayoutError, is_fused_expert_writer

    located = _located(index)
    for name in plan:
        if not is_fused_expert_writer(name):
            continue
        try:
            writer_layout(name, family, located[name][1].shape, hidden)
        except UndeclaredExpertLayoutError as e:
            raise StreamBakeError(f"{name}: {e}") from e


def _check_recipe(recipe, index, hidden):
    try:
        searchedit.check_recipe(recipe, layers=index.count, hidden=hidden)
    except ValueError as e:
        raise StreamBakeError(str(e)) from e


def _planned_by_shard(index, plan):
    """{shard file name: frozenset of planned tensor names in it}, for every shard, planned or not."""
    shard_of = _shard_of(index)
    grouped = {}
    for name in plan:
        grouped.setdefault(pathlib.Path(shard_of[name]).name, set()).add(name)
    return {shard: frozenset(names) for shard, names in grouped.items()}


def bake(
    out,
    directions,
    *,
    K=None,
    strength=1.0,
    sparsity=0.0,
    rounds=0,
    restore_norms=True,
    ablate_conv=True,
    mode="per_layer",
    prediction_head="skip",
    recipe=None,
    log=print,
):
    """Edit every residual writer in the checkpoint at `out`, shard by shard, resumably.

    `out` is a WORKING COPY. This never takes a source path, so there is no argument order in
    which it can be pointed at one; `prepare_output` is the only way to make the thing it edits.
    """
    import numpy as np

    from .writers import (
        TRANSPOSED_MODEL_TYPES,
        bias_policy,
        config_towers,
        family_for_config,
        model_type_of_config,
        undeclared_family_message,
        unedited_note,
    )

    arr = np.asarray(directions, dtype=np.float32)
    if arr.ndim != 3:
        raise StreamBakeError(
            f"the direction set has shape {tuple(arr.shape)}, and a bake needs [positions, K, hidden]: one "
            f"orthonormal set per residual position. Nothing was edited.")
    # A family with no declaration is refused only when its config shows a tower: nothing then says
    # which projections belong to the decoder. A text-only family keeps the layer discovery it always had,
    # and its layer count is still checked against the config by `index_layers`.
    config = streaming.top_config(out)
    family = family_for_config(config)
    if model_type_of_config(config) in TRANSPOSED_MODEL_TYPES:
        raise StreamBakeError(
            f"{out}: model_type {model_type_of_config(config)!r} stores some projections transposed, "
            f"and this streamed edit would read them the wrong way round. Nothing was edited. Run it without "
            f"streaming, which handles them.")
    towers = config_towers(config)
    if family is None and towers:
        raise StreamBakeError(
            f"{out}: " + undeclared_family_message(model_type_of_config(config), towers))
    index = streaming.index_layers(out, decoder_prefixes=None if family is None else family.decoder_prefixes)
    topology = plan_edits(index, ablate_conv=True, prediction_head=prediction_head, family=family)
    plan = topology if ablate_conv else plan_edits(
        index, ablate_conv=ablate_conv, prediction_head=prediction_head, family=family)
    hidden = arr.shape[2]
    _refuse_undeclared_expert_layouts(index, plan, hidden, family)
    missed = unplanned_writers(index, plan, hidden, ablate_conv=ablate_conv, family=family)
    if missed:
        shown = ", ".join(f"layer {i} {name}" for i, name in missed[:6])
        more = f" (and {len(missed) - 6} more)" if len(missed) > 6 else ""
        raise StreamBakeError(
            f"{len(missed)} residual writer(s) look like they write the residual stream but the editor "
            f"did not plan them, so the bake would report a complete edit that is not one: {shown}{more}. "
            f"Nothing was written. This is an editor gap, not a checkpoint problem: the writer needs a "
            f"place in writers.py, or it must be declared in FAMILY_LAYOUTS.")
    coverage = writer_coverage(index, plan, hidden, ablate_conv=ablate_conv, family=family)
    check_coverage(coverage, declared=family is not None)
    _report_coverage(coverage, log)
    skipped = []
    if family is not None:
        check_writer_slots(index, topology, family, config)
        skipped = skipped_writers(index, ablate_conv=ablate_conv, family=family)
        _report_skipped(skipped, family, log)
    left_alone = _unedited_layers(index)
    if left_alone:
        log(f"  WARNING: {unedited_note(left_alone)}")
    if index.head_indices:
        log(
            f"  this stack holds a prediction head at block(s) {list(index.head_indices)}, which the"
            f" config's layer count excludes; policy is {prediction_head!r}"
        )
    stats = preflight(index, arr, out=out, plan=plan, log=log)
    K = stats["K"] if K is None else min(int(K), stats["K"])
    if recipe is None:
        check_orthonormal(arr, plan.values(), K)
    else:
        _check_recipe(recipe, index, hidden)
        plan = {name: i for name, i in plan.items() if recipe.edit_for(name, i) is not None}
        if not plan:
            raise StreamBakeError("the search settings give every layer no strength, so there is nothing to edit.")

    # The policy is part of the key, like every other edit parameter: resuming a skip-the-head
    # bake with edit-the-head would leave one checkpoint holding both answers to the question the
    # flag exists to ask.
    digest = directions_digest(
        arr[:, :K, :],
        strength=strength,
        sparsity=sparsity,
        rounds=rounds,
        restore_norms=restore_norms,
        ablate_conv=ablate_conv,
        prediction_head=prediction_head,
        recipe=recipe,
    )
    progress = read_progress(out)
    planned_in = _planned_by_shard(index, plan)
    # COMPARED BEFORE IT IS OVERWRITTEN. The first version set `progress["digest"]` here and then
    # handed the same dict to `shards_to_do`, which compares the recorded digest against this
    # run's: it was comparing the new digest with itself, so the guard against resuming somebody
    # else's edit could never once fire. Caught by the test written for that exact case, which is
    # the only reason it was not shipped.
    todo = shards_to_do(index, progress, digest)
    if _settle_pending(out, progress):
        write_progress(out, progress)
        todo = shards_to_do(index, progress, digest)
    progress["digest"] = digest
    if not todo:
        # Nothing is rewritten, so the accounting is re-derived from the plan rather than taken on trust:
        # every shard in the record must be one of this checkpoint's, and the tensor count is what the
        # plan says those shards carry.
        names = {pathlib.Path(s).name for s in index.shards()}
        foreign = sorted(set(progress["done"]) - names)
        if foreign:
            raise streaming.ShardError(
                f"{PROGRESS_NAME} records {len(foreign)} shard(s) that are not in this checkpoint, e.g. "
                f"{foreign[:3]}. The record does not describe this folder, so nothing is reported as done. "
                f"Delete the output directory and re-run.")
        log("  every shard already carries this edit; nothing to do")
        return {"shards": 0, "tensors": sum(len(v) for v in planned_in.values()), "resumed": True,
                "skipped": _skipped_record(skipped), "coverage": coverage,
                "unedited_note": unedited_note(left_alone), **stats}

    already = len(index.shards()) - len(todo)
    if already:
        log(f"  resuming: {already} shard(s) already done under edit {digest}")

    import torch

    biases = set(bias_policy(family))

    total_tensors, started = 0, time.monotonic()
    for n, shard in enumerate(todo, start=1):
        shard_start = time.monotonic()

        def edit(tensor, raw):
            layer = plan.get(tensor.name)
            if layer is None:
                return None
            R, weight = tensor_edit(
                tensor.name, layer, directions=arr, mode=mode, K=K, strength=strength, recipe=recipe)
            R = torch.from_numpy(np.ascontiguousarray(R))
            is_bias = tensor.name.endswith("_bias") or (
                tensor.name.endswith(".bias") and tensor.name.split(".")[-2] in biases
            )
            return apply_direction(
                raw, tensor, R, strength=weight, sparsity=sparsity, rounds=rounds, restore_norms=restore_norms,
                layout=writer_layout(tensor.name, family, tensor.shape, hidden), bias=is_bias,
            )

        # The shard is recorded done only once its rewrite has proved it replaced exactly the planned
        # writers. A shard that failed that proof is still the original file, so the next run edits it
        # from the start rather than skipping it or applying the edit to it twice.
        def record_intent(sha256, name=pathlib.Path(shard).name):
            # Written before the rename, so a kill after the rename finds the hash of the file that
            # should now be on disk. The rename is atomic, so the shard is then exactly that file or
            # still the original, and `_settle_pending` can tell which from the hash alone.
            progress["pending"] = {"shard": name, "sha256": sha256}
            write_progress(out, progress)

        replaced = streaming.rewrite_shard(shard, edit, expect=planned_in.get(pathlib.Path(shard).name, frozenset()),
                                           before_commit=record_intent)
        total_tensors += replaced
        progress["done"].append(pathlib.Path(shard).name)
        progress.pop("pending", None)
        write_progress(out, progress)
        # A heartbeat per shard, which is the unit a person waits on. Baseline 2.1 asks for one
        # every 30 to 60 seconds and a shard is usually well inside that; a shard that is not is
        # exactly the case where the elapsed figure is what somebody wants.
        log(
            f"  [{n}/{len(todo)}] {pathlib.Path(shard).name}: {replaced} tensor(s) in "
            f"{time.monotonic() - shard_start:.1f}s"
        )

    log(f"  baked {total_tensors} tensor(s) across {len(todo)} shard(s) in {time.monotonic() - started:.1f}s")
    return {"shards": len(todo), "tensors": total_tensors, "resumed": bool(already), "digest": digest,
            "skipped": _skipped_record(skipped), "coverage": coverage, "unedited_note": unedited_note(left_alone),
            **stats}


# ── the directions file, which is what makes the split across machines possible ─────

#: The one tensor name inside a directions file. Named rather than inlined because the reader and
#: the writer both have to agree and they are not next to each other.
DIRECTIONS_KEY = "dirs_per_position"
# The single `__metadata__` entry every field is packed into. See `canonical_metadata`.
METADATA_KEY = "senbonzakura"


#: The norm below which a direction row is an unused slot rather than a direction. The same figure
#: as `cli.Abliterator.dirs_per_position` uses, and deliberately the same: two thresholds would be
#: two answers to "how many directions does this file hold".
DIRECTION_EPSILON = 1e-6


def real_counts(dirs_per_position):
    """How many directions each position ACTUALLY holds, which is not K.

    A direction set is allocated `[positions, K, hidden]` and zero-filled, and a position that
    found fewer than K directions leaves the rest of its rows at zero, which ablate nothing. So
    the array's second dimension is the cap that was asked for and not the number that was found,
    and the two are different on most runs: the shape says 3 where the run found 1.

    THIS EXISTS BECAUSE TWO LOG LINES READ THE SHAPE AND CALLED IT THE COUNT, 2026-10-13. Both
    said "N positions, K per position" straight off `.shape`, so a run that had already printed
    "no layer anywhere got more than one direction" closed by reporting three per position. A
    reader who saw only the last line, which is the line written to be read, was told the file
    held three times what it holds. Found by the streaming journey driving the released build.
    """
    import numpy as np

    arr = np.asarray(dirs_per_position, dtype=np.float32)
    if arr.ndim != 3:
        raise StreamBakeError(f"a direction set is [positions, K, hidden] and this is {arr.shape}.")
    norms = np.linalg.norm(arr, axis=-1)
    return [int(n) for n in (norms > DIRECTION_EPSILON).sum(axis=-1)]


def describe_directions(dirs_per_position):
    """One sentence saying what a direction set holds, honest about the padding.

    Used by every writer of a direction set so the sentence cannot drift between them.
    """
    import numpy as np

    counts = real_counts(dirs_per_position)
    if not counts:
        return "0 positions"
    cap = int(np.asarray(dirs_per_position).shape[1])
    total = sum(counts)
    lo, hi = min(counts), max(counts)
    span = str(lo) if lo == hi else f"{lo} to {hi}"
    if lo == cap:
        return f"{len(counts)} positions, {cap} each, {total} in all"
    return (
        f"{len(counts)} positions, {span} each, {total} in all; {cap} were allocated per "
        f"position and the rows that went unfilled are zero, which ablate nothing"
    )


def save_directions(path, dirs_per_position, *, model, mode, provenance=None, recipe=None):
    """Write a direction set, with enough provenance that a bake can refuse the wrong one.

    WHY THIS IS A FILE AT ALL. Extraction is a forward pass and a bake is not, so they have
    different hardware needs: the first wants a card that holds the model, the second wants disk.
    A direction set for a 200 GB checkpoint is a few megabytes, so this file is the seam that lets
    an hour of rented GPU produce something a laptop can then apply offline, repeatedly, at
    different strengths, with no further compute.

    safetensors rather than `.npy` or a pickle: the format is already a dependency, it carries a
    metadata dictionary for the provenance, and it cannot execute anything on load. A directions
    file is a thing people will send each other, and a pickle is a thing people should not send.

    FOR ANYBODY ELSE READING THIS FORMAT. The tensor is at `dirs_per_position` and is
    `[positions, K, hidden]`. The provenance is a single `__metadata__` entry named
    `senbonzakura`, holding JSON with its keys sorted:

        import json
        from safetensors import safe_open
        with safe_open(path, framework="np") as f:
            fields = json.loads(f.metadata()["senbonzakura"])

    One entry rather than one per field, because a safetensors metadata map of several entries is
    reordered on every write and this file's bytes have to be reproducible. See
    `canonical_metadata`. Files written before 2026-10-14 carry one entry per field instead, and
    `flatten_metadata` reads both.
    """
    import numpy as np
    import torch
    from safetensors.torch import save

    arr = np.asarray(dirs_per_position, dtype=np.float32)
    if arr.ndim != 3:
        raise StreamBakeError(f"a direction set is [positions, K, hidden] and this is {arr.shape}.")
    # `K` IS THE CAP AND `directions_found` IS THE COUNT, and both are written because a reader of
    # this file cannot otherwise tell them apart. `K` describes the array, so a bake can allocate
    # against it; `directions_found` describes the run, and on most runs it is smaller. Written
    # here rather than left to each caller's provenance dictionary, because a caller that forgets
    # it leaves a file whose only answer to "how many directions is this" is the padded one.
    counts = real_counts(arr)
    meta = {
        "model": str(model),
        "mode": str(mode),
        "positions": str(arr.shape[0]),
        "K": str(arr.shape[1]),
        "hidden": str(arr.shape[2]),
        "directions_found": str(sum(counts)),
        "directions_found_per_position": json.dumps(counts),
        "tool": "senbonzakura",
    }
    for key, value in (provenance or {}).items():
        # Every value stringified, because safetensors metadata is a map of string to string and
        # a non-string here fails at write time with a message about the format rather than the
        # field that caused it.
        meta[str(key)] = str(value)
    # THROUGH THE ATOMIC WRITER, like every other artefact this project writes. `save_file` wrote
    # straight to the destination, so a run stopped during the write left a safetensors file that
    # exists, is not empty and is not a direction set, and `stream-bake` would then be handed a
    # truncated one. It is a small file and the window is short; the window is also the exact
    # moment a person is most likely to press Ctrl+C, because it is the end of a long extraction.
    #
    # `save_file` takes a path rather than a handle, so the sibling `.part` is named through the
    # same writer and replaced over the target by it. Found while writing the Ctrl+C message on
    # 2026-10-13, which had claimed this was already true of every writer here.
    from . import crashsafe

    tensors = {DIRECTIONS_KEY: torch.from_numpy(np.ascontiguousarray(arr))}
    if recipe is not None:
        extra, fields = searchedit.recipe_contents(recipe)
        tensors.update(extra)
        meta.update(fields)
    with crashsafe.atomic_write(path, binary=True) as fh:
        fh.write(save(tensors, metadata=canonical_metadata(meta)))
    return path


def canonical_metadata(fields):
    """Collapse the provenance into ONE metadata entry, so the file's bytes are reproducible.

    TWO RUNS ON THE SAME INPUT HAVE TO PRODUCE THE SAME FILE, and until this existed they did
    not. Measured on 2026-10-14: five writes of identical tensors gave four different sha256
    values. The tensor entries were not the problem; safetensors sorts those and they were stable
    in every run. It is the `__metadata__` map, which the format serialises from a Rust HashMap
    whose iteration order is randomised, so `{a, b, c}` came back as `{b, a, c}` and then
    `{c, a, b}`. Randomised per CALL, measured: two writes in one interpreter disagree as readily
    as two in separate ones.

    It only bites with two or more entries, which is why it appeared the day the direction counts
    were added to this writer rather than when the writer was first written.

    A map of ONE entry has no ordering left to randomise, so everything goes into a single key as
    JSON with its own keys sorted. That restores byte-identical output without giving up any of
    the provenance, and it is the whole fix: no post-processing of the header, no rewriting of the
    file after the format has produced it.

    WHY THIS MATTERS BEYOND TIDINESS. Anything that binds itself to a direction set by that file's
    hash needs the bytes to be stable. While they moved per process, a record written on Monday could
    not be shown to describe the file it was written from, and the honest reading of a hash that changes on
    rebuild is that it verifies nothing.
    """
    return {METADATA_KEY: json.dumps(dict(fields), sort_keys=True, separators=(",", ":"))}


def flatten_metadata(meta):
    """The provenance as a flat mapping, whichever of the two layouts the file carries.

    Files written before 2026-10-14 hold one entry per field. Files written after hold a single
    canonical entry. Readers get the flat mapping either way, so nothing downstream has to know
    which it was handed, and a direction set a user extracted on an earlier version keeps working.
    """
    if METADATA_KEY not in meta:
        return dict(meta)
    merged = {k: v for k, v in meta.items() if k != METADATA_KEY}
    try:
        packed = json.loads(meta[METADATA_KEY])
    except (TypeError, ValueError) as e:
        raise StreamBakeError(
            f"the provenance in this directions file is not readable JSON ({e}), so the file "
            f"cannot say which model or mode it came from. Extract the directions again.") from e
    if not isinstance(packed, dict):
        raise StreamBakeError(
            "the provenance in this directions file is not a mapping, so the file cannot say "
            "which model or mode it came from. Extract the directions again.")
    merged.update({str(k): v for k, v in packed.items()})
    return merged


def load_directions(path):
    """`(array, metadata)` from a directions file, refusing anything that is not one."""
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="np") as f:
            keys = list(f.keys())
            arr = f.get_tensor(DIRECTIONS_KEY) if DIRECTIONS_KEY in keys else None
            raw_meta = f.metadata() or {}
    except Exception as e:
        raise StreamBakeError(f"{path} could not be read as a directions file: {e}") from e
    # Outside the try on purpose. This one already explains what is wrong with the provenance,
    # and inside the block above it would be caught and reworded into "could not be read as a
    # directions file", which is true of a corrupt header and misleading about a readable file
    # whose provenance will not parse.
    meta = flatten_metadata(raw_meta)
    if arr is None:
        raise StreamBakeError(
            f"{path} holds {keys} and not {DIRECTIONS_KEY!r}, so it is some other safetensors "
            f"file rather than a direction set."
        )
    if arr.ndim != 3:
        raise StreamBakeError(f"{path} holds a {arr.shape} tensor and a direction set is [positions, K, hidden].")
    return arr, meta


def build_parser():
    from . import argresolve

    p = argresolve.ParserThatNamesUnknownFlags(
        allow_abbrev=False,
        prog=f"{PROG} stream-bake",
        description="Apply a saved direction set to a checkpoint that does not fit in memory. "
        "Peak memory is one tensor, so the limit is disk rather than RAM.",
        epilog=f"""\
examples:
  {PROG} stream-bake --model ./Qwen3-235B --directions dirs.safetensors --out ./edited
      copy the checkpoint, then edit every residual writer in it, shard by shard

  {PROG} stream-bake --model ./M --directions d.safetensors --out ./edited --flat --strength 0.8
      one flat strength instead of a search's edit, which is a different edit

where the directions come from:
  A direction set is extracted by a forward pass, which needs a machine that can hold the
  model. `abliterate --save-directions` writes one, with the settings the search picked, and
  this command applies that same edit. The file is a few megabytes whatever the model's size.
  A file from `stream-extract` has no search behind it, and gets a flat edit.

what this does NOT do:
  It does not extract directions and it does not search. It measures refusals, drift and broken
  replies only when the model fits in memory and there is a track to measure on.

The model directory is never written to. The edit runs on a copy at --out, which is
hard-linked where the filesystem allows it and so usually costs no disk and no time.
A run interrupted at any point resumes from the shard it reached; re-running a finished
bake does nothing rather than projecting the weights a second time.
""",
        formatter_class=__import__("argparse").RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", required=True, help="the checkpoint to read. Never written to")
    p.add_argument("--directions", required=True, help="a directions file from `abliterate --save-directions`")
    p.add_argument("--out", required=True, help="where the edited copy goes. Refused if it could reach the model")
    # BOUNDED BELOW AT ZERO AND NOT ABOVE. A negative strength does not weaken the edit, it ADDS
    # the refusal direction back with the sign flipped, which is a different intervention that
    # would run silently and report as a bake. Above 1.0 is over-ablation, which is meaningful
    # and sometimes wanted, so it is left open.
    p.add_argument(
        "--flat",
        action="store_true",
        help="apply one flat edit from the flags below, not a search's edit. Needed for a directions "
        "file that carries no search settings, unless stream-extract made it",
    )
    p.add_argument("--track", default=None, help="the evaluation track the checks measure on, as abliterate takes it")
    p.add_argument("--device", default="cpu", help="where the checks load the model (default: cpu)")
    p.add_argument("--base-hub-id", dest="base_hub_id", default=None,
                   help="the base model's Hub name, for the record and the card (default: --model)")
    p.add_argument("--base-revision", dest="base_revision", default=None,
                   help="the commit of the base model, which a card cites")
    p.add_argument("--base-licence", dest="base_licence", default="", help="the base model's licence, for the card")
    p.add_argument("--base-licence-link", dest="base_licence_link", default=None, help="a link to that licence")
    p.add_argument(
        "--strength",
        type=argresolve.real_number("--strength", minimum=0.0),
        default=None,
        help="how much of the direction to remove (default: 1.0). Above 1.0 removes "
        "more than the component that is there, which is a real choice and not "
        "an error",
    )
    p.add_argument(
        "--sparsity",
        type=float,
        default=None,
        help="restrict the edit to the top-magnitude rows (default: 0.0, every row)",
    )
    p.add_argument(
        "--rounds",
        type=argresolve.whole_number("--rounds", minimum=0),
        default=None,
        help="refinement rounds after the norm restore (default: 0)",
    )
    p.add_argument(
        "--max-directions",
        dest="K",
        type=argresolve.whole_number("--max-directions", minimum=1),
        default=None,
        help="use only the first K directions of the set (default: all of them)",
    )
    p.add_argument(
        "--mode",
        choices=("per_layer", "single"),
        default=None,
        help="per_layer uses each layer's own set; single shares one across the stack. "
        "Default: whatever the directions file records",
    )
    p.add_argument(
        "--no-restore-norms",
        dest="restore_norms",
        action="store_false",
        help="the naive formulation: remove the direction and let row lengths fall "
        "where they may. This is the control, not the recommended path",
    )
    p.add_argument(
        "--prediction-head",
        dest="prediction_head",
        default="skip",
        choices=PREDICTION_HEAD_POLICIES,
        help="what to do with a multi-token prediction head stored inside the decoder "
        "stack (default: skip). The config's declared layer count excludes it, so "
        "skipping is what that declaration means; `edit` is the other arm of a "
        "question nobody has measured",
    )
    p.add_argument(
        "--no-ablate-conv", dest="ablate_conv", action="store_false", help="leave convolutional residual writers alone"
    )
    return p


def _expanded_if_packed(model):
    """`model` as it is, or the bfloat16 copy of it when its weights are MLX or ModelOpt packed."""
    from . import expand
    from .quantcommon import QuantFormatError

    try:
        found = expand.quant_block(expand.read_config(pathlib.Path(model)))
    except QuantFormatError:
        return model
    if found is None:
        return model
    from .autoexpand import ExpandRefusedError, expand_on_load

    try:
        return expand_on_load(model, log=lambda m: print(m, flush=True))["folder"]
    except ExpandRefusedError as e:
        raise StreamBakeError(str(e)) from e


#: The flags that describe a flat edit, and the value each has when it was not given.
FLAT_FLAGS = {"strength": None, "sparsity": None, "rounds": None, "K": None, "mode": None,
              "restore_norms": True, "ablate_conv": True, "prediction_head": "skip"}

FLAG_NAMES = {"strength": "--strength", "sparsity": "--sparsity", "rounds": "--rounds", "K": "--max-directions",
              "mode": "--mode", "restore_norms": "--no-restore-norms", "ablate_conv": "--no-ablate-conv",
              "prediction_head": "--prediction-head"}


def choose_edit(a, meta):
    """`(recipe, edit)`: the search's edit, or a flat one that the run says out loud."""
    from .streamextract import PROVENANCE_SOURCE

    try:
        recipe = None if a.flat else searchedit.load_recipe(a.directions, meta)
    except ValueError as e:
        raise StreamBakeError(str(e)) from e
    given = [FLAG_NAMES[key] for key, unset in FLAT_FLAGS.items() if getattr(a, key) != unset]
    if recipe is not None:
        if given:
            raise StreamBakeError(
                f"{', '.join(given)} would change the edit the search picked, which this directions file "
                f"carries. Drop the flag to apply the search's edit, or add --flat for a flat edit instead.")
        s = recipe.settings
        print(f"  applying the edit the search picked: {s.get('num_directions')} direction(s), "
              f"mode {s.get('dir_mode')}, attention {s.get('o_profile')}, MLP {s.get('d_profile')}, "
              f"direction index {s.get('direction_index')}")
        return recipe, {
            "K": None, "strength": 1.0, "sparsity": s["sparsity"], "rounds": s["ablation_rounds"],
            "restore_norms": s["norm_restore"], "ablate_conv": s["ablate_conv"], "mode": s["dir_mode"],
            "prediction_head": "skip"}
    no_search = meta.get("source") == PROVENANCE_SOURCE
    if not no_search and not a.flat:
        raise StreamBakeError(
            f"{a.directions} carries no search settings, so the edit a search picked cannot be applied and "
            f"nothing was written. Run `{PROG} abliterate --save-directions` again to get a file that does, "
            f"or add --flat to apply one strength to every layer, which no search has measured.")
    edit = {
        "K": a.K, "strength": 1.0 if a.strength is None else a.strength, "sparsity": a.sparsity or 0.0,
        "rounds": a.rounds or 0, "restore_norms": a.restore_norms, "ablate_conv": a.ablate_conv,
        "mode": a.mode or meta.get("mode") or "per_layer", "prediction_head": a.prediction_head}
    print(f"  NO SEARCH RAN{' for these directions' if no_search else ' for this edit'}: applying a flat "
          f"strength of {edit['strength']} to every layer. Nothing has measured whether it works on this model.")
    return None, edit


def _finished(out):
    """Whether `out` already holds a bake, so running again resumes it in place."""
    return (pathlib.Path(out) / PROGRESS_NAME).is_file()


def _refuse_an_occupied_output(out):
    """A checked bake is moved into place at the end, so `--out` has to be new, empty or a finished bake."""
    out = pathlib.Path(out)
    if out.is_dir() and any(out.iterdir()) and not _finished(out):
        raise StreamBakeError(f"--out ({out}) already holds files. Point --out at a new or empty directory.")


def _measurer(a, source, recipe):
    """`(measurer, why_not)`: what runs the search's checks on this model, or why they cannot run."""
    fits, why = searchedit.fits_in_memory(source, a.device)
    if not fits:
        return None, why
    from . import cli

    wanted = argparse.Namespace(track=a.track or "auto")
    track = cli.resolve_track(wanted, log=print)
    if not track:
        return None, "there is no evaluation track to measure on; pass --track"
    return searchedit.Measure(track, {} if recipe is None else recipe.settings, device=a.device), None


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        arr, meta = load_directions(a.directions)
        recorded = meta.get("model")
        if recorded and str(recorded) != str(a.model):
            # SAID, NOT REFUSED. The paths legitimately differ between the machine that extracted
            # and the one that bakes, which is the whole point of the file. The hidden-size check
            # in the pre-flight is the one that can actually prove a mismatch.
            print(
                f"  NOTE: these directions were extracted from {recorded!r} and --model is "
                f"{a.model!r}. That is expected when the two steps ran on different machines, "
                f"and the pre-flight still checks the geometry."
            )
        recipe, edit = choose_edit(a, meta)
        source = _expanded_if_packed(a.model)
        guard = over_edit_guard(source, arr, meta, recipe=recipe, **edit)
        check_output_is_safe(source, a.out)

        measure, why_not = (None, None) if not pathlib.Path(source).is_dir() else _measurer(a, source, recipe)
        if measure is not None:
            _refuse_an_occupied_output(a.out)
            measure.original(source)
        target = a.out if measure is None or _finished(a.out) else f"{pathlib.Path(a.out)}.unchecked"
        out = prepare_output(source, target)
        stats = bake(out, arr, recipe=recipe, **edit)

        figures = None
        not_run = [] if why_not is None else [f"refusal, drift and broken rate: {why_not}"]
        if why_not:
            print(f"  refusal, drift and broken rate were NOT measured, because {why_not}.")
        if measure is not None:
            figures = measure.edited(out)
            from . import moeguard

            try:
                guard = moeguard.check_over_edit(
                    figures["post_bake_broken"], guard["per_expert"], unchecked_layers=guard["unchecked_layers"])
            except moeguard.OverEditError as stop:
                if target != a.out:
                    searchedit.discard(out)
                raise StreamBakeError(
                    f"the over editing guard stopped this edit, so nothing was written. {stop}") from stop
            print(f"  over editing guard passed. {guard['checks_sentence']}")

        _write_beside_the_weights(a, out, source, recipe, edit, figures, guard, not_run, stats)
        if target != a.out:
            os.replace(out, _resolve(a.out))
    except (StreamBakeError, streaming.ShardError) as e:
        raise SystemExit(f"stream-bake: {e}") from e
    print(f"  edited {stats['tensors']} tensor(s) in {a.out}")
    return 0


def _write_beside_the_weights(a, out, source, recipe, edit, figures, guard, not_run, stats):
    """The record, the marker and the card, so the folder says what was done to it."""
    from . import marker
    from ._version import __version__
    from .writers import family_for_config

    family = family_for_config(streaming.top_config(out))
    index = streaming.index_layers(out, decoder_prefixes=None if family is None else family.decoder_prefixes)
    every = plan_edits(index, ablate_conv=True, prediction_head="skip", family=family)
    taken = plan_edits(index, ablate_conv=edit["ablate_conv"], prediction_head="skip", family=family)
    partial = sorted({every[n] for n in every if n not in taken})
    unedited = _unedited_layers(index)
    searchedit.write_record(
        out, recipe=recipe, flat=None if recipe is not None else edit, figures=figures, guard=guard,
        not_measured=not_run,
        edit={"model": a.base_hub_id or a.model, "model_revision": a.base_revision,
              "tensors_edited": stats["tensors"], "partially_ablated_layers": partial,
              "unedited_note": stats["unedited_note"]})
    if (pathlib.Path(out) / "config.json").is_file():
        marker.stamp(str(out), marker.fields(version=__version__, partial_layers=partial,
                                             unedited_path_layers=unedited),
                     required=bool(partial or unedited))
    searchedit.write_card(str(out), a.base_licence, a.base_licence_link)


# AT THE END OF THE FILE, for the reason recorded at the bottom of `capability.py`: running a
# module as a script executes this before anything defined below it, so a block placed higher up
# makes `python -m senbonzakura.streambake` fail on names that do not exist yet while the console
# script works. `tests/test_main_block_is_last.py` holds the shape.
if __name__ == "__main__":  # pragma: no cover
    from .entry import module_entry

    module_entry(main)
