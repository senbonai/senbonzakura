# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`--profile-space broad`: the bounds, the warm start, the suggestion and the round trip.

The broad space stores each edge strength as a fraction of its peak, so the one thing that must
never go wrong is the trip back to the absolute strength the bake takes: a trial chosen on one
profile and baked on another would publish a model nobody measured.
"""
import types

import optuna
import pytest

from senbonzakura import cli
from senbonzakura.parser import build_parser


def _ab(NL=28, profile_space="broad", mlp_off=False, per_component=True):
    args = types.SimpleNamespace(profile_space=profile_space, mlp_off=mlp_off,
                                 per_component=per_component)
    ab = types.SimpleNamespace(args=args, NL=NL, lo=int(NL * 0.3), hi=int(NL * 0.8))
    ab._suggest_broad = lambda t: cli.Abliterator._suggest_broad(ab, t)
    return ab


def test_bounds_for_a_28_layer_stack():
    b = cli.broad_bounds(28)
    assert b["peak"] == (16, 27)
    assert b["distance"] == (1, 16)
    assert b["max_weight"] == (0.8, 1.5)
    assert b["mlp_max_weight"] == (-0.25, 1.5)
    assert b["direction_index"] == pytest.approx((10.8, 24.3))


def test_bounds_stay_ordered_on_a_one_layer_stack():
    b = cli.broad_bounds(1)
    assert b["peak"] == (0, 1)
    assert b["distance"][0] < b["distance"][1]
    assert b["direction_index"][0] < b["direction_index"][1]


@pytest.mark.parametrize("NL", [1, 2, 16, 28, 80])
def test_warm_start_is_inside_the_space(NL):
    b = cli.broad_bounds(NL)
    seed = cli.broad_warm_start(NL)
    for side in ("o", "d"):
        assert b["peak"][0] <= seed[f"{side}_max_weight_position"] <= b["peak"][1]
        assert b["distance"][0] <= seed[f"{side}_min_weight_distance"] <= b["distance"][1]
        assert 0.0 <= seed[f"{side}_min_weight_frac"] <= 1.0
    assert b["max_weight"][0] <= seed["o_max_weight"] <= b["max_weight"][1]
    assert b["mlp_max_weight"][0] <= seed["d_max_weight"] <= b["mlp_max_weight"][1]


def test_warm_start_without_the_mlp_names_no_mlp_parameter():
    seed = cli.broad_warm_start(28, mlp_off=True)
    assert not any(k.startswith("d_") for k in seed)


def test_profiles_from_broad_params_are_absolute():
    p = {"o_max_weight_position": 20, "o_max_weight": 1.2, "o_min_weight_frac": 0.5,
         "o_min_weight_distance": 10, "d_max_weight_position": 18, "d_max_weight": 0.8,
         "d_min_weight_frac": 0.25, "d_min_weight_distance": 3}
    assert cli._profiles_from_params(p) == pytest.approx((20, 1.2, 0.6, 10, 18, 0.8, 0.2, 3))


def test_a_negative_mlp_peak_leaves_the_mlp_untouched_in_the_broad_space():
    p = {"o_max_weight_position": 20, "o_max_weight": 1.2, "o_min_weight_frac": 0.5,
         "o_min_weight_distance": 10, "d_max_weight_position": 18, "d_max_weight": -0.1,
         "d_min_weight_frac": 0.9, "d_min_weight_distance": 3}
    prof = cli._profiles_from_params(p)
    assert prof[5] == 0.0 and prof[6] == 0.0


def test_profiles_from_broad_params_with_the_mlp_off():
    p = {"o_max_weight_position": 20, "o_max_weight": 1.0, "o_min_weight_frac": 1.0,
         "o_min_weight_distance": 12}
    assert cli._profiles_from_params(p) == pytest.approx((20, 1.0, 1.0, 12, 20, 0.0, 0.0, 12))


def test_window_params_still_reconstruct_unchanged():
    p = {"o_max_weight_position": 9, "o_max_weight": 0.7, "o_min_weight": 0.1,
         "o_min_weight_distance": 4, "d_max_weight_position": 11, "d_max_weight": 0.5,
         "d_min_weight": 0.05, "d_min_weight_distance": 3}
    assert cli._profiles_from_params(p) == pytest.approx((9, 0.7, 0.1, 4, 11, 0.5, 0.05, 3))


def test_suggest_broad_matches_the_round_trip():
    params = {"o_max_weight_position": 22, "o_max_weight": 1.4, "o_min_weight_frac": 0.8,
              "o_min_weight_distance": 15, "d_max_weight_position": 17, "d_max_weight": 0.9,
              "d_min_weight_frac": 0.5, "d_min_weight_distance": 2}
    ab = _ab()
    got = cli.Abliterator._suggest_profiles(ab, optuna.trial.FixedTrial(params))
    assert got == pytest.approx(cli._profiles_from_params(params))


def test_suggest_broad_with_the_mlp_off_suggests_no_mlp_dimension():
    params = {"o_max_weight_position": 22, "o_max_weight": 1.4, "o_min_weight_frac": 0.8,
              "o_min_weight_distance": 15}
    got = cli.Abliterator._suggest_profiles(_ab(mlp_off=True), optuna.trial.FixedTrial(params))
    assert got == pytest.approx((22, 1.4, 1.12, 15, 22, 0.0, 0.0, 15))


def test_the_sampler_stays_inside_the_broad_bounds():
    ab = _ab(NL=16)
    b = cli.broad_bounds(16)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(40):
        t = study.ask()
        oP, owmax, owmin, oD, dP, dwmax, dwmin, dD = cli.Abliterator._suggest_profiles(ab, t)
        assert b["peak"][0] <= oP <= b["peak"][1] and b["peak"][0] <= dP <= b["peak"][1]
        assert 0.0 <= owmin <= owmax <= 1.5 and 0.0 <= dwmin <= dwmax <= 1.5
        assert b["distance"][0] <= oD <= b["distance"][1]
        study.tell(t, 0.0)


def test_direction_index_range_follows_the_space():
    assert cli.Abliterator.direction_index_range(_ab(NL=28)) == pytest.approx((10.8, 24.3))
    window = _ab(NL=28, profile_space="window")
    assert cli.Abliterator.direction_index_range(window) == (8, 22)


def test_broad_with_uniform_is_refused_before_the_search():
    with pytest.raises(SystemExit, match="--uniform"):
        cli.refuse_broad_uniform(types.SimpleNamespace(profile_space="broad", per_component=False))


@pytest.mark.parametrize(("space", "per_component"), [("broad", True), ("window", False), ("window", True)])
def test_every_other_combination_passes(space, per_component):
    cli.refuse_broad_uniform(types.SimpleNamespace(profile_space=space, per_component=per_component))


def test_a_namespace_without_the_flag_is_the_window_space():
    cli.refuse_broad_uniform(types.SimpleNamespace(per_component=False))


def test_the_parser_defaults_to_window_and_takes_broad():
    ap = build_parser()
    assert ap.parse_args(["--model", "m"]).profile_space == "window"
    assert ap.parse_args(["--model", "m", "--profile-space", "broad"]).profile_space == "broad"
    with pytest.raises(SystemExit):
        ap.parse_args(["--model", "m", "--profile-space", "everywhere"])


def _kageyoshi(argv, shared_profile=False):
    import torch
    args = build_parser().parse_args(["--model", "m", *argv])
    explicit = set(cli._kageyoshi_explicit(argv))
    if shared_profile:
        # A caller whose per-component choice the preset honours and who chose one shared profile.
        args.per_component = False
        explicit.add("per_component")
    lines = []
    cli._apply_kageyoshi(args, torch.nn.Linear(4, 4), "dense", None, 28, lines.append,
                         explicit=explicit)
    return args, lines


def test_kageyoshi_searches_the_broad_space_by_default():
    args, _ = _kageyoshi([])
    assert args.profile_space == "broad"


def test_kageyoshi_keeps_a_typed_window_space():
    args, lines = _kageyoshi(["--profile-space", "window"])
    assert args.profile_space == "window"
    assert any("keeping your --profile-space=window" in line for line in lines)


def test_kageyoshi_keeps_the_window_space_for_one_shared_profile():
    args, _ = _kageyoshi([], shared_profile=True)
    assert args.profile_space == "window"


def test_kageyoshi_refuses_a_typed_broad_space_with_one_shared_profile():
    with pytest.raises(SystemExit, match="cannot be combined"):
        _kageyoshi(["--profile-space", "broad"], shared_profile=True)



def test_kageyoshi_searches_with_one_weighted_objective_by_default():
    args, _ = _kageyoshi([])
    assert args.search == "scalar"


def test_kageyoshi_keeps_a_typed_pareto_search():
    args, lines = _kageyoshi(["--search", "pareto"])
    assert args.search == "pareto"
    assert any("keeping your --search=pareto" in line for line in lines)


def test_a_plain_run_keeps_the_window_space_and_the_front():
    args = build_parser().parse_args(["--model", "m"])
    assert (args.profile_space, args.search) == ("window", "pareto")
