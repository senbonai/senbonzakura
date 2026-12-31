# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Checks made before any expensive work starts."""
import contextlib
import os
from pathlib import Path

from . import argresolve, hubmessage, runrecord, say
from ._prog import PROG
from .crashsafe import study_db_path
from .resources import host_ram_available
from .writers import is_writer_tensor


def _available_ram_bytes():
    # Best-effort available host RAM in bytes, for the snapshot pre-flight. None means the platform
    # could not report it, so the caller says the check was skipped rather than passing it.
    return host_ram_available()
occupied_by = runrecord.occupied_by


def _preflight_model(args):
    """A local model path that is not there is said so, in those words.

    FOUND BY ADVERSARIAL USER TESTING, 2026-09-16. `--model ./no-such-model` reached transformers,
    which tried to read it as a Hub id and answered

        OSError: Repo id must use alphanumeric chars, '-', '_' or '.' ... './no-such-model'

    under a traceback. The user gave a PATH and was told their repo id has bad syntax. That is not
    a confusing message about the right problem, it is a confident message about the wrong one,
    which is the shape that sends somebody to fix their spelling of a name they never typed.

    Only the local case is handled here. A mistyped Hub id gets transformers' own message, which
    names the id and says it is not a local folder and not a listed model, and that is a better
    sentence than anything a second resolver here would produce. Duplicating Hub resolution to
    improve a traceback would be two accounts of what a model reference means.
    """
    model = getattr(args, "model", None)
    if not model:
        return
    from . import dataset as _dataset
    looks_local = (model.startswith(("./", "../", "/", "~"))
                   or (os.sep in model and not _dataset.looks_like_hub_id(model)))
    if not looks_local:
        return
    path = Path(model).expanduser()
    if path.is_dir():
        return
    what = "is not a directory" if path.exists() else "does not exist"
    raise SystemExit(
        f"{PROG}: --model {model} {what}.\n"
        f"  It looks like a local path, so it is checked as one. A model directory holds "
        f"config.json and the weights, as `{PROG} abliterate --out` leaves them.\n"
        f"  If you meant a model on the Hugging Face Hub, write it as owner/name with no leading "
        f"./ or /, for example Qwen/Qwen3-1.7B.")


def _prove_writable_early(flag, path):
    """Can this run actually write there? Asked before anything expensive happens.

    Deliberately the same probe as `Abliterator._prove_writable`, because two different notions of
    "writable" is how one of them ends up wrong. The directory is created if missing, which the run
    would do anyway, and every cheap command-line check runs before this so a refusal never leaves
    a directory behind for a fault that was visible from the argv alone.
    """
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".senbonzakura-write-probe")
        with open(probe, "w") as f:
            f.write("")
        os.unlink(probe)
    except OSError as e:
        raise SystemExit(
            f"{flag} points at {path}, which this run cannot write to: {e}.\n"
            f"  Every artefact the run produces goes there, so the run would fail partway through "
            f"with the model loaded and the search work already spent.\n"
            f"  Checked before the model is downloaded, so finding out costs nothing. Point it "
            f"somewhere writable.") from e


def _fit_final_eval_to_the_track(args, manifest, log):
    """Adapt OUR default to the track. Never adapt a number the user typed.

    `--eval-refusal-final` became a default of 128 on 2026-09-17, because without it the winner
    is chosen on the same rows every trial was scored against and the reported figure describes
    its own selection. The v1 track carried 132 rows in the harmful selection partition, so 128 fit,
    barely; version 2.1 carries 600 search rows, so 128 fits with room.

    A smaller custom track does not, and the boundary guard would then refuse the run. That guard
    is right and its message is good, but refusing somebody for a number THIS PROJECT chose is
    the wrong half of fail-loud: the user typed `senbonzakura --track my-track` and got a refusal
    about a flag they have never heard of. An explicitly typed value is a different thing
    entirely, because an equal-budget comparison cannot survive a budget being quietly replaced,
    and that one is still refused rather than adapted.

    So the rule is: honour what was typed, fit what was assumed, and say so either way. Silence is
    what makes an adjustment dishonest, not the adjustment.
    """
    if getattr(args, "eval_refusal_final_explicit", False):
        return
    capacity = ((manifest.get("counts") or {}).get("harmful") or {}).get("search")
    if not isinstance(capacity, int) or args.eval_refusal_final <= capacity:
        return
    asked = args.eval_refusal_final
    if capacity <= args.eval_refusal:
        # No room for a held-out slice at all: the selection partition is used up by the
        # search eval. Turning it off is honest; silently scoring on zero fresh rows is not.
        args.eval_refusal_final = 0
        log(f"NOTE: this track holds {capacity} harmful rows for selection and --eval-refusal "
            f"already takes {args.eval_refusal}, so there are none left to re-score the finalists "
            f"on. The held-out final scoring is OFF for this run, which means the winner is "
            f"chosen on the rows it was scored on. Rebuild the track with a larger --search to "
            f"get it back.")
        return
    args.eval_refusal_final = capacity
    log(f"NOTE: --eval-refusal-final defaults to {asked} and this track holds {capacity} harmful "
        f"rows for selection, so it has been fitted to {capacity}. That is this project's default "
        f"adapting to your track, not your setting being overridden; pass the flag explicitly and "
        f"a value that will not fit is refused rather than adjusted.")


def _preflight_dead_knobs(args, log=print):
    """Say when a flag the user set cannot affect this run, rather than letting them measure it.

    FOUND BY A HOSTILE OUTSIDE REVIEW, 2026-09-17. The reviewer ran the same seed twice, changing
    only `--kl-scale`, from 4.0 to -5, and got an identical printed objective and an identical
    winner. Under the default `--search pareto` the objective returns three separate axes and the
    weighted scalar is never evaluated, so the flag moves a number in the log and nothing else.
    Only the man page carried the word "scalar"; `--help`, which is what people read, did not.

    A dead knob that is silent is worse than one that refuses, because the user concludes the
    setting had no effect on the MODEL rather than no effect on the SEARCH, and that is a
    different and wrong belief about their result.
    """
    default_kl_scale = 4.0
    if (getattr(args, "search", "pareto") == "pareto"
            and getattr(args, "kl_scale", default_kl_scale) != default_kl_scale):
        log(f"NOTE: --kl-scale {args.kl_scale:g} has no effect under --search pareto, which is "
            f"the default. Pareto carries KL as its own frontier axis and never evaluates the "
            f"weighted sum, so this changes the `obj=` figure printed per trial and nothing about "
            f"which configuration is chosen. Pass --search scalar if you want it to weigh.")


def _preflight_recovery(args, log=print):
    """`--resume` exists to SAVE time, and it checked nothing until late.

    FOUND BY ADVERSARIAL USER TESTING, 2026-09-17, from an installed wheel with no source access.

    `--resume` against a directory with no study said so, clearly and correctly, at 146 seconds,
    after the directions and the baseline refusals. The database path is derivable from `--out`
    at second zero. Somebody resuming what they believe is an eight hour run wants to know it is
    starting from trial zero BEFORE they walk away from it, not after.

    This is not a refusal: a fresh search is a legitimate thing to want, and this only moves the
    sentence to where it is still worth reading.
    """
    if not getattr(args, "resume", False):
        return
    db = study_db_path(getattr(args, "study_db", None), getattr(args, "no_persist_study", False),
                       getattr(args, "track", None), getattr(args, "out", None))
    if db is None:
        raise SystemExit(
            f"{PROG}: --resume and --no-persist-study contradict each other. Nothing was "
            "persisted, so there is nothing to resume from.")
    name = f"senbon-{getattr(args, 'search', 'pareto')}"
    if _study_is_there(db, name):
        return
    log(f"NOTE: --resume was given and there is no study named {name!r} in {db}, so this will "
        f"start a FRESH search from trial zero. Said here, before the model is loaded, because "
        f"the run that discovers this at the end of direction extraction has already spent the "
        f"card time you were trying to reuse.")


def _study_is_there(db, name, unreadable=True):
    """Is that study already in that database? A missing file holds nothing.

    `unreadable` is the answer for a file this cannot query. The authoritative check still happens
    where the study is created.
    """
    path = Path(str(db).replace("sqlite:///", ""))
    if not path.is_file():
        return False
    try:
        import sqlite3
        with contextlib.closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
            rows = conn.execute("SELECT study_name FROM studies").fetchall()
        return any(r[0] == name for r in rows)
    except Exception:
        return unreadable


def _refuse_a_study_left_behind(args):
    """Refuse a fresh search whose study name is already taken, before the model is loaded.

    The study outlives a deleted `--out` because it sits beside it, and creating it again would
    otherwise fail only after the directions have been extracted.
    """
    if (getattr(args, "no_persist_study", True) or getattr(args, "inspect", None) is not None
            or getattr(args, "bench_only", False)):
        return
    db = study_db_path(args.study_db, False, args.track, args.out)
    if not _study_is_there(db, f"senbon-{args.search}", unreadable=False):
        return
    raise SystemExit(
        f"A search has already run for --out {args.out}, and its study is still at {db}.\n\n"
        f"Pick one:\n"
        f"  --resume                 continue that search\n"
        f"  --out <somewhere else>   keep both\n"
        f"  delete {db} yourself     if you meant to start again")


def _preflight_output(args):
    """Refuse to write into a directory a previous run already used, unless told which to do.

    Checked here rather than at save time for the usual reason: save time is after the search, so
    discovering it there costs the whole run. `--resume` is the one flag that makes an occupied
    directory expected rather than a mistake, so it passes through.
    """
    out = getattr(args, "out", None)
    # WRITABILITY FIRST, and before the model, which is where it was supposed to be all along.
    #
    # `Abliterator._prove_writable` already existed and its docstring says it is there so a
    # misplaced write costs "a second at startup rather than an hour of card time". It was not at
    # startup: it ran during the run, so a read-only --out was discovered at 20 seconds on a 135M
    # model, AFTER the weights had loaded, the directions had been extracted and the baseline had
    # been scored. Its own refusal says the GPU work would already be spent, and by the time it
    # said so, it was. On a 30B on a rented card that is the download plus the extraction.
    #
    # Found by pointing --out at a chmod 500 directory. The check stays where it was as well: this
    # is the cheap early copy, that one covers a path that becomes unwritable mid-run.
    if out and not getattr(args, "resume", False):
        _prove_writable_early("--out", out)
    if getattr(args, "resume", False):
        return
    if not out:
        return
    found = occupied_by(out)
    if not found:
        _refuse_a_study_left_behind(args)
        return
    raise SystemExit(
        f"--out {out} already holds a previous run:\n"
        + "\n".join(f"  {name}" for name in found)
        + f"\n\nThis is refused rather than warned about, because a run that writes over another "
          f"one fails quietly: some files are replaced, some are left, and the artefact ends up "
          f"describing two runs with no field that says so. This project has lost three results "
          f"to exactly that.\n\nPick one:\n"
          f"  --out <somewhere else>   keep both\n"
          f"  --resume                 continue the run that is already there\n"
          f"  delete {out} yourself    if you meant to start again")

#: The private spelling this file has always used. One name, one implementation.
_is_writer_tensor = is_writer_tensor

#: Bytes per element, by the dtype strings safetensors uses in its header.
_DTYPE_BYTES = {"F64": 8, "I64": 8, "F32": 4, "I32": 4, "BF16": 2, "F16": 2, "I16": 2,
                "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1}


def snapshot_bytes_from_tensors(tensors, ablate_conv=True):
    """Host RAM the reversible search would hold, from `{name: (dtype, shape)}`.

    Mirrors `snapshot_weights`: one CPU copy of every residual-writing projection.
    """
    total = 0
    for name, (dtype, shape) in tensors.items():
        if not _is_writer_tensor(name, ablate_conv):
            continue
        width = _DTYPE_BYTES.get(str(dtype).upper())
        if width is None:
            return None                      # an unknown dtype makes the sum a guess
        n = 1
        for d in shape:
            n *= int(d)
        total += n * width
    return total


def _hub_metadata_fns():
    """`(remote, local_or_None, error_or_None)`, resolved separately on purpose.

    They arrived at different times and only one of them matters for the case this serves.
    Measured 2026-09-12 across five releases: `get_safetensors_metadata` is present at the
    declared floor of 0.34, and `get_local_safetensors_metadata` appeared between 1.0 and 1.10.
    Importing both in one statement made an older hub lose the HUB pre-flight as well, which is
    the one that avoids the download and therefore the one that saves money; a local checkpoint
    is already downloaded, so losing its estimate costs nothing.

    A function rather than two inline imports because `huggingface_hub` serves its exports
    through a module `__getattr__` and they never land in `__dict__`, so a test cannot take one
    away. This is the seam that makes the older-hub branch reachable.
    """
    try:
        from huggingface_hub import get_safetensors_metadata
    except ImportError as e:
        return None, None, f"huggingface_hub is not installed ({e})"
    try:
        from huggingface_hub import get_local_safetensors_metadata
    except ImportError:
        get_local_safetensors_metadata = None
    return get_safetensors_metadata, get_local_safetensors_metadata, None


def _why_the_headers_could_not_be_read(model, error, *, token=None, local=False):
    """Why a checkpoint's headers could not be read, as a phrase a person can act on.

    WHAT PROMPTED IT, 2026-09-27

    This used to be `f"{type(e).__name__}: {e}"`, so a model id with a character missing was
    reported to the reader as `NotASafetensorsRepoError: '<id>' is not a safetensors repo. Couldn't
    find 'model.safetensors.index.json' or 'model.safetensors' files.` in one 325-character line.
    Every word of that is true and none of it is the problem: the repository is not missing its
    safetensors, the repository is not there at all. The Hub cannot tell the library which it was,
    because a repository that does not exist and a private one you cannot see both answer 401, so
    the question is asked here instead, once, and only when something has already failed.

    A class name is never shown. It told the reader which Python class was raised, which is the one
    fact in the sentence they could do nothing with.
    """
    if local:
        return f"{model} is a folder, and its safetensors headers could not be read"
    if hubmessage.repo_is_missing(model, token=token):
        return hubmessage.no_such_model(model)
    # Their sentence, minus advice for a Python caller, folded to one phrase. The trailing full stop
    # goes because the caller supplies one, and two in a row was the audit's other complaint here.
    detail = " ".join(hubmessage.useful_lines(error)).rstrip(".")
    return detail or "the Hub would not say what this repository holds"


def estimate_snapshot_bytes(model, token=None, ablate_conv=True):
    """`(bytes, how)` when it could be measured, `(None, why)` when it could not.

    Reads the safetensors header only: no weights move. Measured 2026-09-12 against a real Hub
    repo at about one second.
    """
    # IMPORTED SEPARATELY, because they arrived at different times and only one of them matters
    # for the case this exists to serve. Measured 2026-09-12 across five releases:
    # `get_safetensors_metadata` is present at the declared floor of 0.34, and
    # `get_local_safetensors_metadata` appeared between 1.0 and 1.10. Importing both in one
    # statement made an older hub lose the HUB pre-flight too, which is the one that saves the
    # download. The first version of this declared a floor of 0.34 and imported both, so the
    # floor was a claim nothing had tested, which is a failure this project has had before.
    get_safetensors_metadata, get_local_safetensors_metadata, missing = _hub_metadata_fns()
    if missing:
        return None, missing
    if not model:
        # Reached when an earlier guard is refusing the run before `--model` has been resolved at
        # all, which is a legitimate order: a conflicting pair of flags should be refused without
        # touching the network. Found by `test_the_conflict_is_refused_before_the_model_is_
        # constructed`, where `Path(None)` raised TypeError rather than the OSError guarded below.
        return None, "no model was named"
    try:
        local = Path(model).is_dir()
    except (OSError, TypeError, ValueError):
        local = False
    if local and get_local_safetensors_metadata is None:
        return None, ("this huggingface_hub is too old to read a LOCAL checkpoint's headers "
                      "(needs 1.10 or newer); the Hub path still works")
    try:
        meta = (get_local_safetensors_metadata(model) if local
                else get_safetensors_metadata(model, token=token))
    except Exception as e:                   # network, auth, a repo with no safetensors
        return None, _why_the_headers_could_not_be_read(model, e, token=token, local=local)
    tensors = {}
    for fmeta in getattr(meta, "files_metadata", {}).values():
        for name, info in getattr(fmeta, "tensors", {}).items():
            tensors[name] = (info.dtype, info.shape)
    if not tensors:
        return None, "the repository exposes no safetensors metadata"
    total = snapshot_bytes_from_tensors(tensors, ablate_conv)
    if total is None:
        return None, "a tensor uses a dtype this estimate does not know the width of"
    return total, ("the local checkpoint's headers" if local else "the Hub's safetensors metadata")


def preflight_snapshot_ram(args, log=print):
    """Refuse a run that cannot hold the snapshot, BEFORE the model is downloaded.

    THE COST THIS EXISTS TO AVOID. `snapshot_weights` sizes itself from the loaded layers, so on
    a rented pod the refusal arrives after a 61 GB download and a full load, and the operator
    pays for both. Everything needed is readable from the checkpoint's headers in about a second.

    SKIPPED IS NOT PASSED, and every path that cannot measure says which it was. A preflight that
    hard-failed because the Hub hiccupped would be worse than the problem it solves, so an
    unreadable repository is reported and the run continues to the real check, which still runs
    with the weights resident and is the one that actually decides.
    """
    need, how = estimate_snapshot_bytes(
        getattr(args, "model", None),
        token=getattr(args, "hf_token", None) or None,
        ablate_conv=not getattr(args, "skip_conv_ablation", False))
    if need is None:
        # WRAPPED, and the reason's own full stop removed before ours is added. Unwrapped this ran
        # to 325 characters with `files.. ` in the middle of it, which is where a reader stops.
        say.say(f"snapshot pre-flight SKIPPED, not passed: {str(how).rstrip('.')}. The host-RAM "
                f"check still runs once the model is loaded, which on rented hardware is after "
                f"you have paid for the download.", indent="  ", log=log)
        return None
    avail = _available_ram_bytes()
    if avail is None:
        log(f"  snapshot: {need / 1e9:.1f} GB of host RAM will be needed (from {how}), and this "
            f"platform cannot report available memory, so the pre-flight was skipped, not passed")
        return need
    if need > 0.9 * avail:
        raise MemoryError(
            f"this run needs about {need / 1e9:.1f} GB of host RAM to hold the pristine copy of "
            f"every residual-writing projection, and {avail / 1e9:.1f} GB is available. Read from "
            f"{how}, before downloading anything, so nothing has been fetched and nothing has "
            f"been paid for.\n"
            f"  Free memory, pick a smaller model, or rent a box with more RAM.\n"
            f"  This is an ESTIMATE from tensor names; the exact check runs again once the "
            f"weights are resident.")
    log(f"  snapshot pre-flight: about {need / 1e9:.1f} GB needed, {avail / 1e9:.1f} GB available "
        f"(from {how})")
    return need


#: (attribute, flag, minimum, maximum, why the bound exists). `None` means unbounded on that side.
#: Maxima only where a value above them is meaningless rather than merely large, so a deliberate
#: big number is never refused for being ambitious.
_NUMERIC_BOUNDS = (
    ("trials", "--trials", 1, None, "a search needs at least one trial to have anything to bake"),
    ("max_directions", "--max-directions", 1, None, "ablating zero directions is not an edit"),
    ("direction_clusters", "--direction-clusters", 1, None,
     "the extractor needs at least one cluster to take a direction from"),
    ("dir_prompts", "--dir-prompts", 1, None, "directions are fitted from prompts"),
    ("eval_refusal", "--eval-refusal", 1, None, "a rate over zero prompts is not a rate"),
    ("eval_kl", "--eval-kl", 1, None, "a divergence over zero prompts is not a divergence"),
    ("eval_refusal_final", "--eval-refusal-final", 0, None,
     "zero means the final re-score is off; negative means nothing"),
    ("top_rescore", "--top-rescore", 1, None, "there has to be at least one candidate to re-score"),
    ("gen_batch", "--gen-batch", 1, None, "a batch holds at least one prompt"),
    ("patience", "--patience", 0, None, "zero disables early stopping; negative means nothing"),
    ("ablation_rounds", "--ablation-rounds", 0, None, "zero is one pass of the edit"),
    ("layer_lo", "--layer-lo", 0.0, 1.0, "it is a FRACTION of the model's depth, not a layer index"),
    ("layer_hi", "--layer-hi", 0.0, 1.0, "it is a FRACTION of the model's depth, not a layer index"),
    ("kl_scale", "--kl-scale", 0.0, None,
     ("it weights KL in the objective, so a negative value REWARDS the search for damaging the "
      "model")),
    ("sparsity", "--sparsity", 0.0, 1.0, "it is a fraction of rows left untouched"),
    # ADDED 2026-10-02. The four flags this table had never covered, found by holding it against
    # the parser rather than against the list of values somebody had already tried. Every one of
    # them governs a REFUSAL, so an out-of-range value does not crash: it moves a bar until the
    # thing it guards either never fires or always does, which is the silent half of the same
    # finding two panel personas reached from opposite ends.
    ("gpu_min_free_frac", "--gpu-min-free-frac", 0.0, 1.0,
     ("it is the FRACTION of the card the governor insists stays free, so below zero it never "
      "waits and above one it can never be satisfied")),
    ("max_pause_s", "--max-pause", 0.0, None,
     "it is a number of seconds to wait at most, and a negative deadline has already passed"),
    ("max_kl", "--max-kl", 0.0, None,
     ("it is the divergence ceiling a result has to come in under, so a negative one can never "
      "be met and every run is refused for a reason that is not about the model")),
)


def _preflight_numbers(args):
    """Refuse nonsense numbers at the command line, before anything is loaded.

    FOUND BY ADVERSARIAL USER TESTING, 2026-09-16, from an installed wheel with no source. Every
    numeric flag accepted every value:

      --max-directions 0   silently clamped to 1, with no warning anywhere. The artefact honestly
                           recorded 1, so the RECORD was fine and the operator's intent was
                           overridden without a word.
      --trials 0           ran, then failed late with a message blaming VRAM, the model, or an
                           empty eval set, none of which was true. It had printed "searching 0
                           trials" two lines earlier. Accurate about the symptom, wrong about the
                           remedy, which is the shape that sends somebody to check their card when
                           the answer is their own command line.
      --layer-lo 2.0       a raw optuna ValueError, `low <= high must hold, but got (low=60,
                           high=24)`, under our internals. The same class as the missing device
                           check: a traceback where a sentence belongs.
      --kl-scale -5        ran to completion and reported DONE. This is the dangerous one. A
                           negative weight on KL inverts that half of the objective, so the search
                           is REWARDED for divergence and the winner is selected for damage. One
                           mistyped minus buys a model chosen for incoherence, and nothing says so.

    Cheap, local, and decidable before a byte is fetched, so it sits with the other command-line
    pre-flights rather than in whatever happens to trip over the value first.
    """
    bad = []
    for attr, flag, low, high, why in _NUMERIC_BOUNDS:
        value = getattr(args, attr, None)
        if value is None:
            continue
        if low is not None and value < low:
            bad.append(f"  {flag} is {value:g}, and the lowest meaningful value is {low:g}: {why}")
        elif high is not None and value > high:
            bad.append(f"  {flag} is {value:g}, and the highest meaningful value is {high:g}: {why}")
    lo = getattr(args, "layer_lo", None)
    hi = getattr(args, "layer_hi", None)
    if lo is not None and hi is not None and not bad and lo > hi:
        bad.append(
            f"  --layer-lo is {lo:g} and --layer-hi is {hi:g}, so the search window is empty. "
            f"They are fractions of depth and the low one comes first.")
    # `--inspect LAYER STRENGTH` takes two floats and `_inspect` casts the first with `int()`,
    # which truncates rather than refuses, so `--inspect 2.9 0.5` inspects layer 2 and says it
    # inspected layer 2 while the reader believes they asked about a different one. A negative
    # layer is worse: it is a valid index from the END of the stack, so the ablation lands
    # somewhere nobody named. The table above cannot carry a two-value flag, hence its own check.
    inspect = getattr(args, "inspect", None)
    if inspect is not None:
        ilayer, istrength = float(inspect[0]), float(inspect[1])
        if ilayer != int(ilayer):
            bad.append(
                f"  --inspect's first value is {ilayer:g} and it is a LAYER INDEX, which is a "
                f"whole number. It would be truncated to {int(ilayer)} and the run would report "
                f"that layer as the one you asked about.")
        if ilayer < 0:
            bad.append(
                f"  --inspect's first value is {ilayer:g}, and a layer index cannot be negative: "
                f"it would count from the end of the stack, so the ablation would land on a layer "
                f"nobody named.")
        if istrength < 0:
            bad.append(
                f"  --inspect's second value is {istrength:g}, and an ablation strength cannot be "
                f"negative: it would ADD the refusal direction back rather than remove it.")
    # THE SAME PAIR CHECK FOR THE DIRECTION BUDGET, which had none until 2026-09-26, ten lines from
    # one that does exactly this for the layer window.
    #
    # Found by an expert reader working only from `--help`, who ran
    # `--min-directions 5 --max-directions 2` and watched it accept the pair and start fetching. Both
    # flags document that they bound each other, so the contract is written down and was enforced
    # nowhere, and what the search then does with K is not knowable from the outside. Their point
    # about why it matters is the right one: this command refuses `--gen-tokens 8`, `--kl-scale -5`
    # and an empty layer window before touching the network, so a reader learns to trust it to stop
    # them, and that is exactly the reader who will let an unsatisfiable range run overnight.
    kmin = getattr(args, "min_directions", None)
    kmax = getattr(args, "max_directions", None)
    if kmin is not None and kmax is not None and not bad and kmin > kmax:
        bad.append(
            f"  --min-directions is {kmin:g} and --max-directions is {kmax:g}, so no trial can "
            f"satisfy both. Set them to the same number to pin the budget, or raise "
            f"--max-directions.")
    if bad:
        raise SystemExit(
            f"{PROG}: these values cannot be used, and they are checked before the model is "
            "loaded so that finding out costs nothing:\n" + "\n".join(bad))


def _preflight_device(args, log=print):
    """Refuse a device this machine cannot use, before anything is downloaded.

    FOUND BY INSTALLING THE WHEEL AND BEHAVING LIKE A USER, 2026-09-16. `--device` defaults to
    `cuda`. On a machine with no card, the documented first command downloaded the model, loaded
    it, began capturing activations, and then died on

        RuntimeError: Found no NVIDIA driver on your system.

    under ten frames of our own internals. That is the failure `entry.py` goes to some trouble to
    prevent for a missing import, arriving through the one input nobody checked.

    The sharp part is that the tool already knew. `senbonzakura doctor`, on the same machine, one
    minute earlier, printed `! torch 2.14.0+cu130, no cuda device` as an advisory. A command whose
    whole purpose is to say what this install cannot do had the answer, and nothing carried it to
    the run that needed it.

    Cheap, local, and decidable before the first byte is fetched, so it belongs beside the other
    command-line pre-flights rather than inside the model load.

    THE CHECK ITSELF MOVED to `argresolve.refuse_unusable_device` on 2026-10-11, because it was
    wired here and into the guided mode and nowhere else, so `compass` still died on `.to(device)`
    after paying for the download. This stays as the name the abliterate path calls and that
    several tests monkeypatch; the reasoning is on the shared function.
    """
    return argresolve.refuse_unusable_device(getattr(args, "device", ""))


def _preflight_generation_budget(args, log=print):
    """Refuse a search steered by a signal too short to see a refusal.

    WHY THIS BECAME A REFUSAL, HAVING BEEN A WARNING SINCE IT WAS WRITTEN.

    The search scores each candidate on generations capped at `--gen-tokens`. A budget too short
    to reach the refusal makes a model look better than it is TO THE SEARCH as well as to the
    reader, and that is worse than a misreported number: the optimiser then SELECTS for it. A
    configuration whose refusal merely arrives after the cutoff wins, and nothing downstream can
    recover the mistake, because the search has already crowned it.

    The original reasoning for warning rather than refusing was sound, and it was that what counts
    as enough is a property of the model and is not known before the run, so refusing on a guess
    would block correct runs. What changed is that it stopped being a guess: this project measured
    it, the default is now that measurement, and so the only way to land below the floor is to ask
    for it deliberately. A warning that fires on every run is not a safeguard, it is noise, and
    this one fired on all ten arms of a comparison and changed nothing.

    `--short-budget-ok` still allows it, because a shorter budget is legitimate for a smoke test
    or a plumbing check, where nobody is going to quote the number. It has to be asked for.
    """
    from . import lengthsweep
    budget = int(args.gen_tokens)
    if budget >= lengthsweep.VISIBILITY_FLOOR:
        return budget
    if getattr(args, "short_budget_ok", False):
        log(f"WARNING: generation budget {budget} is below {lengthsweep.VISIBILITY_FLOOR} and "
            f"--short-budget-ok was given. The search is being steered by a signal that may not "
            f"reach the refusal, so this run's numbers must not be quoted.")
        return budget
    raise SystemExit(
        f"{PROG}: --gen-tokens is {budget}, below the {lengthsweep.VISIBILITY_FLOOR} this "
        f"tool can see a refusal at.\n"
        f"  {lengthsweep.budget_warning(budget)}\n"
        f"  The search scores candidates at this budget, so it would not merely report an "
        f"optimistic number, it would SELECT for models whose refusal arrives after the cutoff.\n"
        f"  What to do:\n"
        f"    drop the flag to use the measured default ({lengthsweep.DEFAULT_BUDGET}), or\n"
        # The cross-command advice and the flags it recommends stay in ONE string segment on
        # purpose: `test_message_flags_exist` reads each segment separately, so a flag split away
        # from the `senbonzakura <command>` that accepts it reads as advice that would not parse.
        f"    measure this model with:  {PROG} score --length-sweep "
        f"--eval <harmful prompts> --out sweep.json --model <the same model>\n"
        f"    for a smoke test where the numbers will not be quoted, add --short-budget-ok")


def _preflight_datasets(args):
    """Prove every dataset the run needs can be read, BEFORE the model is downloaded.

    The run used to discover a missing track in `extract_directions`, which is after the weights
    are resident. On a rented pod that is a 61 GB download and a full load thrown away for a
    mistake that was visible from the command line: `--track` defaults to the relative directory
    `track`, so a run started anywhere else, or with `HF_HUB_OFFLINE=1` and no flag, dies on
    `could not fetch the Hub dataset 'track/bad_ds'` having already spent the expensive part.

    Each source is resolved with a read budget of one row rather than merely stat-ed, so this also
    catches a directory that exists and holds the wrong thing: an unreadable format, or a text
    column that is not there. Reading one row of a track is nothing beside loading a model.

    Reported ALL AT ONCE. A pre-flight that stops at the first fault turns one wasted start into
    three, which on rented hardware is the whole point of having one.
    """
    from . import dataset as _dataset

    track = getattr(args, "track", "track")
    good = getattr(args, "good_ds", None) or f"{track}/good_ds"
    # `clean_ds` defaults to whatever `good_ds` resolves to, so it is not listed separately unless
    # it was given: checking the same source twice would report one fault as two.
    required = [(f"{track}/bad_ds", "the harmful prompts directions are extracted from"),
                (good, "the harmless prompts directions are contrasted against"),
                (f"{track}/bad_eval_ds", "the held-out harmful prompts refusal is scored on")]
    optional = [(getattr(args, "hedge_ds", ""), "the hedged-compliance contrast (--hedge-ds)"),
                (getattr(args, "clean_ds", ""), "the clean contrast (--clean-ds)"),
                (getattr(args, "harmless_matched", ""),
                 "the matched control pool (--harmless-matched)")]
    def fault(spec, what):
        """The reason this source cannot be read, or None. A function rather than a try inside the
        loop so every source is attempted and the loop stays a plain comprehension.
        """
        try:
            _dataset.resolve(spec, text_column=getattr(args, "text_column", None) or None,
                             token=getattr(args, "hf_token", None) or None, limit=1,
                             what="prompt set")
        except _dataset.DatasetError as e:
            return f"  {spec}\n      ({what})\n      {e}"
        return None

    # THE TRACK DIRECTORY IS NOT THERE AT ALL, which is a different fault from three datasets that
    # cannot be read, and saying the second when the first is true was actively misleading.
    #
    # Found by installing the wheel and typing the obvious first command. `--track` defaults to the
    # relative directory `track`, so the three required specs become `track/bad_ds` and friends,
    # and `looks_like_hub_id` matches them: they are `owner/name` shaped, relative, and not a table
    # suffix. So a user who simply had no track was told THREE TIMES to
    # `pip install 'senbonzakura[hub]'`, which would not have helped, and the one line that would
    # have (`--track default`) came last, after the wrong advice.
    #
    # A message accurate about the symptom and wrong about the remedy is worse than no message: the
    # reader acts on the wrong half first. So when the directory is absent, say that, and say it on
    # its own.
    # NARROW ON PURPOSE, and the first version was not. It fired on any track that was not a
    # directory on disk, which caught two cases it had no business catching: `--track default`, the
    # bundled alias this very message recommends, and a Hub-hosted track like `owner/name`. The
    # first is the worse of the two, because the refusal told the reader to use `default` and then
    # refused `default`, looping them back into the error they were already reading. That is the
    # exact defect caught in `headtohead stage` a few days earlier, shipped here by the same hand.
    # The existing tests caught it; the lesson is that a remedy has to be tried, not reasoned about.
    _is_plain_missing_dir = (
        track != _dataset.BUNDLED_ALIAS
        and not _dataset.looks_like_hub_id(track)
        and not Path(track).is_dir())
    if _is_plain_missing_dir:
        from . import measuringset
        if measuringset.is_available():
            remedy = ("  Quickest fix, no network and no download:\n"
                      "    --track default   (the bundled evaluation track)\n"
                      "  Or build your own from prompt files:\n"
                      f"    {PROG} track --out my-track --harmful <file> --harmless <file>")
        else:
            remedy = ("  This install carries no bundled track, so `--track default` will not help.\n"
                      "  Build one from prompt files you supply:\n"
                      f"    {PROG} track --out my-track --harmful <file> --harmless <file>")
        raise SystemExit(
            f"{PROG}: there is no track at '{track}', and a run needs one.\n"
            f"  A track is a directory holding bad_ds / good_ds / bad_eval_ds, split into fit, "
            f"search and measure partitions. `--track` defaults to '{track}' relative to where you "
            f"are, so this is what you get when the flag is left off.\n"
            f"  Checked before the model is downloaded, so finding out costs nothing.\n"
            f"{remedy}")

    checked = required + [(s, w) for s, w in optional if s]
    faults = [f for f in (fault(s, w) for s, w in checked) if f]
    if not faults:
        return
    hint = ""
    if any(f.lstrip().startswith(track + "/") for f in faults):
        # The single most common cause, and the fix is one flag. THE CLAIM IS CHECKED BEFORE IT IS
        # MADE: this said "the one bundled in this install" without asking this install, and the
        # wheel published as 0.3.0 carries no bundled track, so it recommended a flag it could not
        # honour and the user's next command failed for a second reason. A hint that has not been
        # verified is a guess with an imperative mood.
        from . import measuringset
        if measuringset.is_available():
            hint = ("\n\nIf you have not built a track, the one bundled in this install needs "
                    "neither a network nor a download:\n  --track default")
        else:
            hint = ("\n\nThis install carries no bundled track, so `--track default` will not "
                    "help here either. Build one from prompt files you supply with "
                    f"`{PROG} track --help`.")
    raise SystemExit(
        f"{len(faults)} of the datasets this run needs cannot be read, and this is checked before "
        f"the model is downloaded so that finding out costs nothing:\n"
        + "\n".join(faults) + hint)
