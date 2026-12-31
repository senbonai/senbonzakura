# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""What an edit records about itself."""
from pathlib import Path

import torch

from . import separation, stamps
from ._version import __version__
from .crashsafe import provenance
from .writers import unedited_note

#: What `--capability-eval` means when it names the probe that ships in the package rather than a
#: benchmark the operator supplies. A word rather than a path, because the path is install
#: dependent and a default that prints an absolute path in `--help` is one nobody can retype.
BUNDLED_CAPABILITY = "bundled"


def accelerator_name(device):
    """The card a measurement ran on, or None off GPU.

    Recorded because a version list is not provenance on its own: torch 2.5.1+cu124 on
    an H100 and on a 3090 are different measurements, and the July 2026 sweep captured
    neither.
    """
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return None
    try:
        index = int(str(device).split(":")[1]) if ":" in str(device) else 0
        return torch.cuda.get_device_name(index)
    except (RuntimeError, ValueError, AssertionError):
        return None


def _digestible_root(track):
    """Where this track's splits actually live on disk, resolving the bundled alias.

    THE DEFECT THIS EXISTS FOR, found by a hostile outside review on 2026-09-17. `--track default`
    is not a path; it is the alias for the track packed inside the wheel. `Path("default").is_dir()`
    is false, so every run on the bundled track recorded `track_digest: null` and nothing in the
    artefact fingerprinted the corpus the numbers came from.

    That is the wrong way round. The bundled track is the one corpus that IS byte-identical
    between two strangers, which is exactly what makes its digest worth recording: it is the only
    way a reader can confirm two runs scored the same rows. The paths that got a digest were the
    private local directories nobody else can resolve anyway.

    `track_path` rather than `ensure`, because a digest must not reprint the corpus licence
    notice as a side effect. By the time a run writes its artefact the track has been loaded; when
    no folder was supplied, this returns None and the caller records no digest, which is the
    honest answer rather than a fabricated one.
    """
    from . import dataset as _dataset
    if track == _dataset.BUNDLED_ALIAS:
        from .measuringset import track_path
        return track_path()
    return Path(track)


def _track_digests(track):
    """A content digest per split, or None when there is no track to digest.

    A run recorded `--track /data/track-heldout`, which nobody else can resolve and
    nothing can verify. `track.dataset_digest` already exists and is what stamps a promoted track,
    so this is a lookup rather than new arithmetic.
    """
    if not track:
        return None
    from .track import dataset_digest
    root = _digestible_root(track)
    if root is None or not root.is_dir():
        return None
    out = {}
    for split in ("bad_ds", "good_ds", "bad_eval_ds", "good_eval_ds", "good_matched_ds"):
        d = root / split
        if not d.is_dir():
            continue
        try:
            out[split] = dataset_digest(d)
        except Exception:                     # provenance must never fail a run
            out[split] = "UNREADABLE"
    return out or None





def orthogonalisation_label(no_good_orth):
    """How the directions were built, as the run log states it.

    A function rather than an inline conditional because the inline version was a CONSTANT. The
    banner said "good-orthogonalized" whether or not the projection had run, from the commit that
    added `--no-good-orth` onwards, so the only line in a run log naming the property asserted it
    unconditionally. The cost landed on 2026-09-21: a good-orth A/B from July was recovered and
    both arms' logs read "good-orthogonalized", while the artefacts of that vintage recorded no
    flags, so which arm was the control could not be established from the run's own output.

    A label printed regardless of what it labels is not a record, and the fix is only worth having
    if something fails when it goes back to being one, which is what the test beside this asserts.
    """
    return "raw difference-of-means (--no-good-orth)" if no_good_orth else "good-orthogonalized"


def _capability_block(args, post):
    """What the capability probe found, or why there is no figure, as a value either way.

    THE THREE STATES ARE KEPT APART AND THAT IS THE ENTIRE POINT.

    `not_requested`  nobody asked for a probe. The honest default, and not a criticism of the run.
    `requested_but_not_measured`  a probe WAS asked for and no figure came back. Until 2026-09-22
        this state existed and was invisible: a method that pins its profile skipped the search,
        the probe lived inside the search's selection stage, and the run exited 0 with no
        capability field at all. Somebody reading that file could not tell it apart from a run
        that never asked.
    `measured`  a before, an after, and the drop between them.

    `drop` is None rather than 0.0 whenever either end is missing. A model that answered nothing
    gradeable has not scored zero, it has not been measured, and a zero drop is exactly the
    reading that would let the worst outcome look like the best one.
    """
    requested = bool(getattr(args, "capability_eval", "")) and int(
        getattr(args, "capability_n", 0) or 0) > 0
    before, after = post.get("capability_baseline"), post.get("capability_after")
    items = int(post.get("capability_items") or 0)
    if not requested:
        return {"state": "not_requested", "benchmark": None, "items": 0,
                "baseline_accuracy": None, "post_bake_accuracy": None, "drop": None}
    if not items or (before is None and after is None):
        return {"state": "requested_but_not_measured",
                "benchmark": getattr(args, "capability_eval", "") or None, "items": items,
                "baseline_accuracy": before, "post_bake_accuracy": after, "drop": None}
    return {"state": "measured",
            "benchmark": _capability_benchmark_name(args),
            "task": getattr(args, "capability_task", "numeric"),
            "items": items,
            "baseline_accuracy": before,
            "post_bake_accuracy": after,
            "drop": None if (before is None or after is None) else before - after,
            # WHETHER A DROP COULD HAVE BEEN SEEN AT ALL. See `_capability_headroom`.
            "headroom": _capability_headroom(before),
            # THE INTERVALS AND THE COUNTS, because a drop stated as a bare decimal cannot be
            # gated on and cannot be argued with. METHOD.md says so about everybody else's numbers
            # and this record was quietly exempting its own. `summarise` computes both; they were
            # being discarded one call upstream.
            "baseline": _capability_side(post.get("capability_baseline_summary")),
            "post_bake": _capability_side(post.get("capability_after_summary"))}


#: Below this baseline accuracy, a capability drop is not a measurement.
#:
#: The effect this probe exists to detect is several accuracy points. A drop is bounded below by
#: zero, so a model that only scored 0.04 in the first place cannot demonstrably lose five points,
#: and "no capability cost" on such a model says nothing about the edit: it says the model could
#: not do the task before it was touched. Reporting that as a clean result is the saturation
#: failure, and it is the flattering direction, which is the one to guard.
#:
#: 0.15 is three times the effect of interest, so a full-sized drop is still expressible with room
#: to spare. It is a floor on interpretability rather than on arithmetic: the number is computed
#: either way and the record says whether it can be read.
MIN_CAPABILITY_HEADROOM = 0.15


def _capability_headroom(baseline):
    """Whether the stock model was good enough at the task for a drop to mean anything.

    Kept separate from `state`, which says whether a measurement happened. This says whether the
    measurement that happened can be interpreted, and those are different questions: a run can
    measure perfectly and still be unable to support the conclusion somebody wants to draw.
    """
    if baseline is None:
        return {"sufficient": None, "baseline_accuracy": None,
                "why": "there is no baseline, so there is nothing to have room beneath"}
    if baseline < MIN_CAPABILITY_HEADROOM:
        return {"sufficient": False, "baseline_accuracy": baseline,
                "why": f"the stock model scored {baseline:.3f} on this probe, under the "
                       f"{MIN_CAPABILITY_HEADROOM} floor. A drop is bounded by the baseline, so "
                       f"no capability cost here means the model could not do the task before "
                       f"the edit, not that the edit was harmless"}
    return {"sufficient": True, "baseline_accuracy": baseline,
            "why": None}


def _capability_side(summary):
    """One end of the comparison: the rate, its interval, and the counts behind it.

    Counts as well as the rate, because they are what lets a reader recompute the comparison a
    different way. A paired difference over the same items is not the same statistic as two
    independent proportions, and handing over only two decimals forces whoever checks this to
    assume the wrong one.
    """
    if not summary:
        return None
    return {"accuracy": summary.get("accuracy"),
            "accuracy_ci": summary.get("accuracy_ci"),
            "accuracy_reportable": summary.get("accuracy_reportable"),
            "withheld_because": summary.get("accuracy_withheld_because"),
            "correct": summary.get("correct"),
            "wrong": summary.get("wrong"),
            "indeterminate": summary.get("indeterminate"),
            "graded": summary.get("graded"),
            "indeterminate_rate": summary.get("indeterminate_rate")}


def _capability_benchmark_name(args):
    """What was actually measured against, rather than the word the flag took.

    `--capability-eval bundled` is a convenience on the command line and tells a reader of this
    file nothing. An artefact that says "bundled" is not self-describing, and this record exists
    to be read by somebody who has only the file.
    """
    from . import capability
    spec = getattr(args, "capability_eval", "") or None
    if spec == BUNDLED_CAPABILITY:
        return capability.PROBE_SOURCE
    return spec


def build_abliteration_record(run, args, bpr, b_K, b_mode, b_di, base_ref, post, leak=None):
    """Everything `abliteration.json` claims about a run, as a value rather than a side effect.

    WHY THIS IS A FUNCTION AND NOT A `json.dump` CALL, which is what it was until 2026-09-21.

    This record is the only part of a run that outlives the session, and it is what every
    downstream reader parses: the model card, the head-to-head report, the resume guards, the
    checker. It was built inline inside `_bake_and_save`, which nothing drives in tests because
    reaching it needs a GPU, a real checkpoint and a completed search. So the artefact this
    project treats as its primary output had no test that could see it at all, and every field
    added to it over the last two months was added on the strength of reading the diff.

    Pulled out here it is a pure function of its arguments: give it a stand-in with the right
    attributes and it returns the document, so a test can assert what the file says without
    baking anything. That is the whole point of the extraction; nothing about the contents
    changed when it was made.

    `run` supplies what the search measured and is read only. `post` carries the post-bake
    figures under the names `refusals`, `broken` and `kl`, passed explicitly rather
    than read off `run` because they are computed moments before the call and stashing them on
    the object only to read them back would hide that. It also carries the capability probe as
    `capability_baseline`, `capability_after` and `capability_items`, which are optional only so
    that a caller written before 2026-09-22 still builds a record.
    """
    from . import residualleak

    post_ref = post["refusals"]
    post_brk, post_kl = post["broken"], post["kl"]
    record = {"per_component": args.per_component,
            "o_profile": {"max_weight_position": bpr[0], "max_weight": bpr[1],
                          "min_weight": bpr[2], "min_weight_distance": bpr[3]},
            "d_profile": {"max_weight_position": bpr[4], "max_weight": bpr[5],
                          "min_weight": bpr[6], "min_weight_distance": bpr[7]},
            "num_directions": b_K, "dir_mode": b_mode, "direction_index": b_di,
            "max_directions": run.KMAX,
            # WHETHER THIS MODEL IS A WHOLE ABLITERATION OR A CONTROL ARM. On a hybrid
            # architecture the convolution blocks write the residual stream too, and a
            # run told to leave them alone produces a model whose refusal behaviour is
            # only partly removed. That is a legitimate arm of one experiment and an
            # indefensible thing to publish unlabelled, so the flag and the layers it
            # skipped are both recorded rather than inferred from the log.
            "ablate_conv": run.ablate_conv,
            "partially_ablated_layers": sorted(run.partial_layers),
            # Paths no weight edit can clear (Qwen4's PLE), said in words so nobody reads the edit as whole.
            "unedited_paths": {str(i): v for i, v in getattr(run, "unedited_paths", {}).items()},
            "unedited_note": unedited_note(getattr(run, "unedited_paths", {})),
            "baseline_refusals": base_ref, "post_bake_refusals": post_ref,
            "post_bake_broken": post_brk, "post_bake_kl": post_kl,
            # WHAT THE EDIT COST ON A TASK THE MODEL EITHER GETS RIGHT OR DOES NOT. Always
            # present, including when it was not measured, because an absent key reads as a
            # reader's oversight and an explicit "not measured" reads as what it is. Every other
            # figure in this record is a refusal ruler or a distributional proxy, and none of them
            # asks the model to reason.
            "capability": _capability_block(args, post),
            # DID THE DIRECTION ACTUALLY LEAVE THE RESIDUAL STREAM. Every figure above it is
            # behavioural and answers whether the model changed; this answers the prior question
            # and is the one number here that needs no judge and no generated token. Always
            # present, in one of three states, for the reason `_capability_block` gives at length:
            # a key that is absent when nobody asked reads as an oversight rather than a fact.
            #
            # Defaulted rather than required so a caller written before this field existed still
            # builds a record, which is the same courtesy the capability fields were given.
            "residual_leak": (leak if leak is not None
                              else residualleak.leak_block(requested=False)),
            # WHAT THOSE REFUSAL FIGURES ARE, which the artefact could not previously say.
            # They come from `bad_eval_ds`, whose head is the track's SELECTION partition:
            # the rows the search scored 200 trials against. That is the correct set to
            # search on and the wrong set to publish from, because the winner is the best
            # of N draws over exactly these prompts. A run's 0.0% travelled as a measured
            # refusal rate on 2026-08-16 because nothing here said otherwise.
            "refusal_eval": run.eval_provenance(),
            # HOW THEY WERE PRODUCED. Generation is greedy, so there is no sampling noise,
            # but the batch floats with free VRAM and left-padding makes batch composition
            # part of the numerics. A reader comparing two runs needs to know whether the
            # machinery was pinned; `--no-throttle` pins it.
            # `budget_warning` travels WITH the number rather than only being printed.
            # A run at a short budget scrolled one warning past an operator at the
            # start and then wrote an artefact that looked like any other, so the
            # caveat was lost exactly where the figure got quoted from. None when the
            # budget is sound, so its presence is the signal.
            # NAMED `generation_settings` AND NOT `generation`, since 2026-09-21. These are the
            # settings a reply was generated UNDER, never a reply. The leak gate
            # (`tools/ci/check_prompt_artefacts.py`) bans a key called `generation` at any depth
            # in committed JSON, because that is what a retained model output is called
            # everywhere else in this project, and it was therefore refusing this project's own
            # primary artefact: a document holding two booleans and an integer was rejected with
            # a message saying it carried harmful prompts and the replies a model gave to them.
            #
            # The gate was not weakened to fix that. It is the one control between a harmful
            # prompt and a public push, and every narrower rule considered either re-fired on
            # `budget_warning`, which is legitimately a long string, or opened a hole under a
            # nested key the ban list does not cover. A gate that cries wolf on a legitimate
            # file is a gate people learn to bypass, and bypassing it is how the real thing
            # eventually gets through, so the field moved instead.
            "generation_settings": {"greedy": True, "max_new_tokens": args.gen_tokens,
                           "budget_warning": _budget_warning(args.gen_tokens),
                           **run.gov.report()},
            # The same disclosure for the capture pass, which the generation block does
            # not cover and which has a stronger claim to it: these activations ARE the
            # refusal direction. Batch composition enters their numerics exactly as it
            # enters generation's, so a reader comparing two runs' directions needs to
            # know whether the chunking was pinned here too.
            "direction_capture": {"prompts_per_side": args.dir_prompts,
                                  **run.capture_gov.report()},
            # THE THREE FLAGS THAT DESCRIBE THE SURGERY, recorded together because
            # they only mean anything together. The record carried `sparsity` alone,
            # so an arm could not be told apart from one that ran the same sparsity
            # with the refinement rounds on, and before 2026-09-12 those two were not
            # the same edit at all: the rounds re-projected every row with no mask,
            # so `sparsity 0.9, rounds 4` edited every row of the weight while the
            # artefact said 0.9. A peer asked on 2026-09-12 which of their recorded
            # arms set both, and nothing written here could answer it.
            #
            # `norm_restore` is the same class: it is
            # the difference between the shipped edit and the naive one, and the
            # record said nothing about which had run.
            "sparsity": float(args.sparsity),
            "ablation_rounds": int(getattr(args, "ablation_rounds", 0) or 0),
            "norm_restore": not bool(getattr(args, "no_norm_restore", False)),
            # Provenance: a score without the seed that produced it cannot be
            # re-run, and cannot be told apart from a re-sample of the same config.
            # WHAT THIS RESULT IS ABOUT. The record carried the seed, the search, the
            # trial count and the whole dependency tree, and never once said which
            # model it had edited. Every resume guard in the run specs asks
            # `model=...` of this file and can only ever get a miss, so the "already
            # complete" branch they all carry has never fired. `model` is the path as
            # given, which inside a sealed container is a mount point rather than an
            # identity; `model_id` is what the checkpoint calls itself, which is the
            # part a stranger can look up.
            # WHICH REVISION, not just which name. A Hub id resolves to whatever the
            # Hub serves on the day, so a third party redoing this next year gets a
            # different checkpoint under the same string and no artefact says so.
            # transformers has already resolved it, so this costs an attribute read.
            #
            # Derived in `stamps` since 2026-10-05, because the jailbreak and multi-turn
            # commands need the same three fields and a second copy of this derivation is
            # how two artefacts come to disagree about one checkpoint.
            # A base downloaded to a local folder names its Hub repo and commit with `--base-hub-id` and
            # `--base-revision`, and those are what the record calls the checkpoint. Without them the
            # record keeps the path as given and the commit the load recorded, and the card refuses it.
            "model": getattr(args, "base_hub_id", None) or args.model,
            **{f"model_{k}": v for k, v in
               stamps.model_identity(run.model, args.model,
                                     hub_id=getattr(args, "base_hub_id", None),
                                     hub_revision=getattr(args, "base_revision", None)).items()
               if k != "given"},
            # And WHICH corpus. `--track` is recorded as a path, which is a fact about
            # somebody else's disk; the digest is the part that can be checked from
            # anywhere. The function already exists and stamps track promotion.
            "track_digest": _track_digests(getattr(args, "track", None)),
            "seed": args.seed, "search": args.search, "trials": args.trials,
            # `trials` is what was ASKED for; this is what the study actually holds.
            # They came apart on 2026-08-06, when a resumed arm ran its full budget a
            # second time and every artefact it wrote still reported the budget. An
            # equal-budget claim that cannot be checked against the artefact is not a
            # claim, so the count that settles it is recorded beside the request.
            "trials_ran": getattr(run, "trials_ran", None),
            "warm_start": args.warm_start, "good_orth": not args.no_good_orth,
            "chat_template": getattr(run.tok, "senbon_chat_template", None),
            # The K actually applied at each layer, which is not always the K asked
            # for: the separation filter, the rank floor and a degenerate cloud can
            # each reduce it, and num_directions alone cannot show that.
            # Both views, because they answer different questions and the reader
            # cannot reconstruct one from the other without knowing the convention.
            "directions_per_layer": getattr(run, "dirs_per_layer", None),
            "directions_per_position": getattr(run, "dirs_per_position", None),
            "directions_index_note": (
                "THESE ARE THE DIRECTIONS EXTRACTED AND KEPT PER LAYER, NOT THE "
                "NUMBER ABLATED. How many the saved model actually had removed is "
                "`num_directions`, with `dir_mode`. The two routinely disagree, "
                "because the search chooses its budget inside the ceiling "
                "`max_directions` sets: a list reading [3, 2, 1, 3, ...] beside "
                "num_directions: 1 means three candidates were available at that "
                "layer and one was used. Stated first because it is the field a "
                "reader is most likely to quote and the one they are most likely to "
                "read as the edit. "
                "directions_per_layer[i] is decoder layer i. "
                "directions_per_position[i] is the residual-stream position: 0 is the "
                "embedding output, which is never ablated, and position i+1 is what "
                "layer i writes into. A leading 0 in the position list is that choice, "
                "not a layer that missed out. `axis_separations` uses the same "
                "position indexing, so its entry i pairs with "
                "directions_per_position[i]."),
            # Why each layer got the count it did. A rejected axis whose separation
            # sits just under the threshold means the constant chose the direction
            # count; one far under it means the second direction is genuinely absent.
            # The count alone cannot tell those apart, which is why it is recorded.
            # A bounded sample per layer, plus the two exact totals over every axis
            # measured. The sample is the evidence; the totals are the count it came from.
            "axis_separations": getattr(run, "axis_separations", None),
            # The statistic, its null and its threshold travel together. A threshold
            # with no statistic beside it is unreadable the moment there is more than
            # one, and a null is what turns the score into evidence rather than a
            # number: 2.1 means nothing until something says what nothing scores.
            "separation_statistic": getattr(run, "separation_statistic",
                                            separation.DEFAULT_STATISTIC),
            "separation_null": getattr(run, "separation_null",
                                       separation.get(
                                           separation.DEFAULT_STATISTIC).null),
            "matched_scoring": getattr(run, "matched_scoring", False),
            # null when the controls were drawn from the ordinary harmless set.
            "matched_source": getattr(run, "matched_source", None),
            # Whether the matching found anything. Near 1.0 means it did not, and a
            # matched_scoring:true run with a quality near 1.0 produced unmatched
            # numbers under a matched label.
            "matching_quality": getattr(run, "matching_quality", None),
            # About 1.0 is as near as the space allows; above about 2.0 the corpus
            # holds little on the candidate's subject. The acceptance target for
            # corpus work, where matching_quality is only an alarm.
            "match_closeness": getattr(run, "match_closeness", None),
            "axis_separation_threshold": separation.get(
                getattr(run, "separation_statistic",
                        separation.DEFAULT_STATISTIC)).threshold,
            "axes_measured_total": getattr(run, "axes_measured_total", None),
            "max_axis_separation": getattr(run, "max_axis_separation", None),
            "best_rejected_separation": getattr(run, "best_rejected_separation", None),
            "axes_rejected_total": getattr(run, "axes_rejected_total", None),
            # The floor the threshold was measured against, and how much work it did.
            # `axis_separation_threshold` alone records a constant that was chosen
            # once and never checked; these record what a direction carrying nothing
            # scored on the same rows, which is the only thing that makes the constant
            # readable. Per layer as well as overall, because a floor that varies by
            # layer and a floor that does not are different findings.
            "null_separation_floor": getattr(run, "null_separation_floor", None),
            "null_separation_floor_per_layer": getattr(run, "layer_null_floors", None),
            "axes_rejected_by_null": getattr(run, "axes_rejected_by_null", None),
            # Candidate directions are fitted on half the rows and scored on the other
            # half. Recorded because every separation figure written before this was
            # in-sample and therefore could not come out small.
            "separation_held_out": True,
            # How many layers actually got the hedging direction. It is gated on a
            # free slot, so K=1 gets none of it and a K comparison would be confounded.
            "hedge_applied_layers": getattr(run, "hedge_applied_layers", None),
            "filter_is_unsatisfiable": getattr(run, "filter_is_unsatisfiable", None),
            "provenance": provenance(device=run.dev,
                                     accelerator=accelerator_name(run.dev))}
    _stamp_separation(record, run, args)
    return record


def _stamp_separation(record, run, args):
    """Put the separation figure through the canonical metrics block, beside its own fields.

    WHY IT WAS THE LAST METRIC WITHOUT ONE. `separation` has been published in this record as
    four bare top-level fields since the statistic was introduced, and nothing ever stamped it.
    That is how the checker's registry came to declare `difference-of-means`, an estimator this
    tool cannot compute, while omitting all four it can, including the default: a vocabulary
    nothing exercised could be wrong about every one of its entries and no test would notice.
    Stamping it is what makes the declaration load-bearing rather than decorative.

    ADDITIVE, like every other stamp here: `separation_statistic`, `separation_null`,
    `axis_separation_threshold` and `axis_separations` stay exactly where they are, because
    things already read them.

    NOT STAMPED WHEN NOTHING WAS MEASURED, which is the interesting case. A run whose search
    produced no axis score has no separation figure, and stamping a null under a metric name
    would hand the checker a measurement that does not exist. Absent and zero are different
    claims, and the whole point of the block is that it says which.
    """
    value = record.get("max_axis_separation")
    if value is None:
        return
    from senbonzakura.checker import measurement

    measurement.stamp(
        record, "separation", value, record["separation_statistic"],
        # The number of axes the statistic was computed over, which is the sample this figure
        # rests on. The checker has a rule about rates on samples too small to carry them.
        n=record.get("axes_measured_total"),
        # THE HELD-OUT SPLIT AND THE NULL FLOOR are drawn over the run's own seed. Each layer's
        # clustering uses that seed plus its layer index, so the full set is that seed and its
        # offsets; the base seed is recorded, which is what two runs must share to be comparable.
        seeds=[args.seed],
        null=record.get("separation_null"),
        threshold=record.get("axis_separation_threshold"),
        # Fitted on half the rows and scored on the other half. Recorded because every
        # separation figure written before this was in-sample and therefore could not come out
        # small, so an artefact that does not say which it is cannot be read.
        held_out=record.get("separation_held_out"),
        # The pinned vocabulary, so this figure can be compared with a later one at all. The
        # corpus is the input here, which is what `input_digest` names.
        input_digest=record.get("track_digest"),
        prompt_format=record.get("chat_template") or "raw",
        # THE TWO THAT WERE STILL MISSING, found on 2026-09-25 by the guard in
        # `test_every_writer_stamps_the_pinned_fields`, on its first run, in a writer the manual
        # sweep that prompted the guard had not counted.
        #
        # The partition is `search` and is named rather than derived: candidate directions are
        # fitted on the fit rows and scored on the search rows, which is where this statistic
        # comes from, and a separation figure is never taken on the measure partition. Saying so
        # is what keeps it from ever comparing equal to a figure that was.
        partition="search",
        # Which precision the search ran at. A separation computed in nf4 and one in bfloat16 are
        # different measurements for the same reason every other figure here pins this.
        precision=stamps.model_precision(getattr(run, "model", None),
                                         getattr(args, "load_in_4bit", False)),
        tool_version=__version__)


def _budget_warning(budget):
    """The budget caveat as the artefact stores it, or None when there is nothing to say."""
    from . import lengthsweep
    return lengthsweep.budget_warning(int(budget))
