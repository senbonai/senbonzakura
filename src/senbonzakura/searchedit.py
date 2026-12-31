# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The edit a search picked, as a directions file carries it, and what `stream-bake` does with it afterwards.

A search's edit is a different strength for every layer, separate for attention and the MLP, with the
directions folded through any learned gain that sits after a write. Recording the result of that
arithmetic, one direction set per layer and writer position, lets a bake without the model apply the same
edit rather than a second derivation of it.
"""

import json
import os
import shutil
from dataclasses import dataclass

import numpy as np

from .writers import MLP_SIDE_WRITERS, classify_writer, is_bias_name

SETTINGS_KEY = "edit_settings"
WEIGHTS_TENSOR = "edit_weights"
DIRECTIONS_TENSOR = "edit_directions"

#: The writer positions, in the order of the second axis of `Recipe.directions`.
ATTENTION, MLP, SIDE, ROUTED = range(4)


@dataclass(frozen=True)
class Recipe:
    """A search's winning edit: `settings` as recorded, `weights` [layers, 2] for attention and the rest,
    and `directions` [layers, 4, K, hidden], one set per writer position.
    """

    settings: dict
    weights: np.ndarray
    directions: np.ndarray

    def edit_for(self, name, layer):
        """`(directions, strength)` for one tensor of `layer`, or None when the search left it alone."""
        position = writer_position(name)
        strength = float(self.weights[layer, 0 if position == ATTENTION else 1])
        if strength <= 0.0:
            return None
        return self.directions[layer, position], strength


def writer_position(name):
    """Which of the four writer positions a residual writer's tensor name sits in."""
    parts = name.split(".")
    if is_bias_name(name):
        return ATTENTION if "self_attn" in parts else MLP
    if any(part in MLP_SIDE_WRITERS for part in parts):
        return SIDE
    if "experts" in parts and parts[parts.index("experts") - 1].isdigit():
        return ROUTED
    return ATTENTION if classify_writer(name) in ("attention_out", "mixer_out") else MLP


def check_recipe(recipe, *, layers, hidden):
    """Refuse a recipe that does not describe a checkpoint of this depth and width."""
    weights, directions = recipe.weights, recipe.directions
    if weights.shape != (layers, 2) or directions.ndim != 4 or directions.shape[:2] != (layers, 4) \
            or directions.shape[3] != hidden:
        raise ValueError(
            f"the search settings in this directions file have weights {weights.shape} and directions "
            f"{directions.shape}, and this checkpoint has {layers} layers of hidden size {hidden}. They are "
            f"for a different model. Nothing was written.")
    if not (np.isfinite(weights).all() and np.isfinite(directions).all()):
        raise ValueError("the search settings in this directions file hold NaN or infinity. Nothing was written.")


def recipe_contents(recipe):
    """`(tensors, metadata)` to store a recipe beside the directions."""
    import torch

    return ({WEIGHTS_TENSOR: torch.from_numpy(np.ascontiguousarray(recipe.weights, dtype=np.float64)),
             DIRECTIONS_TENSOR: torch.from_numpy(np.ascontiguousarray(recipe.directions, dtype=np.float32))},
            {SETTINGS_KEY: json.dumps(recipe.settings, sort_keys=True)})


def load_recipe(path, meta):
    """The recipe in a directions file, or None when it holds none. A half written one is refused."""
    from safetensors import safe_open

    with safe_open(str(path), framework="np") as f:
        held = set(f.keys()) & {WEIGHTS_TENSOR, DIRECTIONS_TENSOR}
        if not held and SETTINGS_KEY not in meta:
            return None
        try:
            settings = json.loads(meta[SETTINGS_KEY])
            weights = f.get_tensor(WEIGHTS_TENSOR)
            directions = f.get_tensor(DIRECTIONS_TENSOR)
        except Exception as e:
            raise ValueError(
                f"{path} holds only part of the search settings ({type(e).__name__}: {e}), so the search's "
                f"edit cannot be applied. Nothing was written. Run the search again.") from e
    if not isinstance(settings, dict):
        raise ValueError(  # noqa: TRY004  (a bad file, which the caller handles as one)
            f"{path}: the search settings are not a mapping. Nothing was written.")
    return Recipe(settings, weights, directions)


# ── the checks that need the model ───────────────────────────────────────────────────


def fits_in_memory(model_dir, device, *, available=None):
    """`(fits, sentence)`: whether the checkpoint can be loaded to measure it."""
    from .streamextract import checkpoint_bytes

    size = checkpoint_bytes(model_dir)
    if available is None:
        available = _available_bytes(device)
    if size is None or available is None:
        return False, "the size of the model or of the free memory could not be read"
    if size * 1.2 > available:
        return False, f"the model is {size / 1e9:.1f} GB and only {available / 1e9:.1f} GB of memory is free"
    return True, f"the model is {size / 1e9:.1f} GB and {available / 1e9:.1f} GB of memory is free"


def _available_bytes(device):
    import torch

    from .cli import _available_ram_bytes

    if str(device).startswith("cuda"):
        return torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else None
    return _available_ram_bytes()


class Measure:
    """The search's own post edit measurements: refusals, drift from the original, and broken replies."""

    def __init__(self, track, settings, *, device, log=print):
        from . import cli

        self.cli = cli
        self.device = device
        self.log = log
        self.args = measuring_args(track, settings, device)
        self.bad_eval = self.kl_eval = self.orig_lp = None
        self.baseline = None

    def _abliterator(self, model_dir):
        model, tok = self.cli.load_model_and_tokenizer(str(model_dir), device=self.device, log=self.log)
        return self.cli.Abliterator(self.args, self.log, model=model, tok=tok, forward_only=True)

    def original(self, model_dir):
        run = self._abliterator(model_dir)
        track, args = self.args.track, self.args
        good = args.good_ds or f"{track}/good_ds"
        self.bad_eval = run.load(f"{track}/bad_eval_ds", args.eval_refusal)
        self.kl_eval = self.cli.kl_eval_slice(
            run.load(good, args.dir_prompts + args.eval_kl), args.dir_prompts, args.eval_kl)
        self.orig_lp = run.first_token_logprobs(self.kl_eval)
        self.baseline = run.refusal_rate(self.bad_eval)
        self.log(f"BASELINE refusals: {self.baseline * 100:.1f}% on {len(self.bad_eval)} prompts")

    def edited(self, model_dir):
        run = self._abliterator(model_dir)
        run.orig_lp = self.orig_lp
        figures = {
            "baseline_refusals": self.baseline,
            "post_bake_refusals": run.refusal_rate(self.bad_eval),
            "post_bake_kl": run.kl_vs_orig(self.kl_eval),
            "post_bake_broken": self.cli.broken_rate(run.gen_batch(self.kl_eval[:min(16, len(self.kl_eval))])),
        }
        self.log(f"POST-BAKE: refusals={figures['post_bake_refusals'] * 100:.1f}% "
                 f"broken={figures['post_bake_broken'] * 100:.0f}% KL={figures['post_bake_kl']:.4f}")
        return figures


#: The search's own measuring settings, carried in the recipe so the figures are comparable with its figures.
MEASURING_SETTINGS = ("dir_prompts", "eval_refusal", "eval_kl", "gen_tokens", "seed", "good_ds")


def measuring_args(track, settings, device):
    """An `abliterate` namespace set to measure on `track` the way the search did."""
    from .streamextract import _args_for_extraction

    overrides = {key: settings[key] for key in MEASURING_SETTINGS if settings.get(key) is not None}
    return _args_for_extraction({**overrides, "track": track, "device": device, "trials": 0})


# ── what is written beside the edited weights ────────────────────────────────────────


def write_record(out, *, recipe, flat, figures, guard, not_measured, edit):
    """`abliteration.json` for a streamed edit."""
    from . import __version__
    from .crashsafe import atomic_write

    settings = {} if recipe is None else recipe.settings
    record = {
        "method": "stream-bake",
        "tool_version": __version__,
        "search": "none" if recipe is None else "replayed",
        "flat_edit": flat,
        **{key: settings.get(key) for key in (
            "o_profile", "d_profile", "num_directions", "dir_mode", "direction_index", "sparsity",
            "ablation_rounds", "norm_restore", "ablate_conv", "seed", "per_component")},
        "baseline_refusals": None, "post_bake_refusals": None, "post_bake_broken": None, "post_bake_kl": None,
        **(figures or {}),
        "checks_not_run": not_measured,
        "over_edit_guard": None if guard is None else guard["checks_sentence"],
        **edit,
    }
    with atomic_write(os.path.join(out, "abliteration.json")) as f:
        json.dump(record, f, indent=2, sort_keys=True)


def write_card(out, licence, licence_link, *, log=print):
    """The model card for the edited copy, which needs the base model's licence to be stated.

    The publishing card is written when the folder holds the results it needs. A folder that does not gets
    the report card, which says what was and was not measured.
    """
    if not licence:
        log("  no model card written: pass --base-licence to get one beside the weights. "
            "The base model's own card is not copied, because this is no longer that model.")
        return
    from . import hubcard

    try:
        written, _scrubbed = hubcard.write_folder(out, licence, licence_link)
    except Exception as e:  # a card is not worth a finished edit, and the reason is printed
        log(f"  the publishing card was not written ({type(e).__name__}: {e}).")
        _write_report_card(out, licence, licence_link, log=log)
        return
    for path in written:
        log(f"  wrote {path}")


def _write_report_card(out, licence, licence_link, *, log):
    from . import modelcard
    from .crashsafe import atomic_write

    complaint = modelcard.licence_complaint(licence)
    if complaint:
        log(f"  warning: model card NOT written. {complaint}")
        return
    path = os.path.join(out, "README.md")
    try:
        record = modelcard.load(os.path.join(out, "abliteration.json"))
        lines = modelcard.build(record, licence=licence, licence_link=licence_link)
        with atomic_write(path) as f:
            f.write("\n".join(lines) + "\n")
    except (Exception, SystemExit) as e:  # as above; the report refuses an unreadable record by exiting
        log(f"  warning: model card NOT written ({type(e).__name__}: {e}). The weights and "
            f"abliteration.json are unaffected.")
        return
    log(f"  wrote {path}")


def discard(folder):
    """Remove a staging folder this run made, after the guard stopped its edit."""
    shutil.rmtree(folder)
