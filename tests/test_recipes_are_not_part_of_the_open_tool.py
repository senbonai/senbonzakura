# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Recipe files and named recipes are not part of the open tool, and a run says so plainly.

The edit itself is unchanged. What went is the file that described an edit so that somebody else
could redo it, the named recipes that fixed an edit's settings, and the flags that re-baked a saved
winner. A person who types one of those flags gets argparse's plain "unrecognized arguments" line
and exit status 2, not a traceback.
"""

import importlib
import pathlib

import pytest

from senbonzakura import streambake
from senbonzakura.parser import build_parser
from tests.streambake_fixture import make_checkpoint, make_directions

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["recipe", "recipe_pack", "methods"])
def test_the_recipe_modules_are_gone(name):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"senbonzakura.{name}")


def test_the_recipes_folder_is_gone():
    assert not (REPO / "recipes").exists()


@pytest.mark.parametrize("flag", ["--method", "--bake-config"])
def test_a_removed_flag_is_refused_plainly(flag, capsys):
    with pytest.raises(SystemExit) as stopped:
        build_parser().parse_args(["--model", "x", flag, "anything"])
    assert stopped.value.code == 2
    assert flag in capsys.readouterr().err


def test_stream_bake_has_no_flag_to_skip_a_recipe_residual(capsys):
    with pytest.raises(SystemExit) as stopped:
        streambake.build_parser().parse_args(
            ["--model", "m", "--directions", "d", "--out", "o", "--skip-residual"])
    assert stopped.value.code == 2
    assert "--skip-residual" in capsys.readouterr().err


def test_a_stream_bake_edits_the_model_and_writes_no_recipe(tmp_path, capsys):
    model, out = tmp_path / "model", tmp_path / "out"
    make_checkpoint(model)
    directions = tmp_path / "dirs.safetensors"
    make_directions(directions)
    code = streambake.main(["--model", str(model), "--directions", str(directions), "--out", str(out), "--flat"])
    assert code == 0
    assert (out / "model.safetensors").is_file()
    assert not (out / "recipe.json").exists()
    said = capsys.readouterr().out.lower()
    assert "recipe written" not in said
    assert "no recipe" not in said
