# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`stream-bake` applies the edit a search picked, checks it, and says in the folder what it did.

The reference is the resident bake itself: a tiny model is edited in memory with `bake_pc`, the same
pristine model is edited on disk by `stream-bake` from the directions file, and the weights are compared.
"""
import json

import numpy as np
import pytest
import torch
from conftest import TinyTokenizer, make_track
from safetensors.torch import load_file

from senbonzakura import cli, searchedit, streambake, streamextract

transformers = pytest.importorskip("transformers")

BASE = dict(vocab_size=128, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, intermediate_size=64, head_dim=8)
#: Attention and MLP windows that differ, peak on different layers, and leave the last layer's MLP alone.
PROFILE = (0, 1.0, 0.25, 2, 1, 0.8, 0.4, 1)


def _dense():
    return transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**BASE))


def _gemma3():
    return transformers.Gemma3ForCausalLM(transformers.Gemma3TextConfig(**BASE))


def _qwen3_moe():
    return transformers.Qwen3MoeForCausalLM(transformers.Qwen3MoeConfig(
        **BASE, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16, decoder_sparse_step=1))


def _gemma4_moe():
    return transformers.Gemma4ForCausalLM(transformers.Gemma4TextConfig(
        **BASE, enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=16,
        layer_types=["full_attention"] * 3))


def _abliterator(model, args):
    args.skip_conv_ablation = False
    a = cli.Abliterator(args, lambda _m: None, model=model.eval(), tok=TinyTokenizer(vocab_size=128))
    torch.manual_seed(9)
    dirs = torch.zeros(a.NL + 1, a.KMAX, a.H)
    for li in range(a.NL + 1):
        q, _ = torch.linalg.qr(torch.randn(a.H, a.KMAX))
        dirs[li] = q.T[:a.KMAX]
    a.dirs_multi = dirs
    return a


def _searched(build, args, tmp_path, *, mode="per_layer", didx=None, k=2):
    """`(pristine folder, directions file, the resident edit's weights)` for one winning config."""
    torch.manual_seed(4)
    model = build()
    model.save_pretrained(tmp_path / "model")
    (tmp_path / "model" / "README.md").write_text("---\nlicense: mit\n---\nThe base model.\n", encoding="utf-8")
    (tmp_path / "model" / "abliteration.json").write_text('{"stale": true}', encoding="utf-8")
    a = _abliterator(model, args)
    a.snapshot_weights()
    a.bake_pc(*PROFILE, k, mode, didx)
    recipe = a.edit_recipe(PROFILE, k, mode, didx)
    path = tmp_path / "d.safetensors"
    streambake.save_directions(path, a.dirs_multi.numpy(), model="tiny", mode=mode, recipe=recipe)
    a.model.save_pretrained(tmp_path / "resident")
    return tmp_path / "model", path, load_file(str(tmp_path / "resident" / "model.safetensors"))


def _run(model, directions, out, *flags):
    return streambake.main(["--model", str(model), "--directions", str(directions), "--out", str(out), *flags])


def _record(out):
    return json.loads((out / "abliteration.json").read_text(encoding="utf-8"))


@pytest.fixture
def too_big(monkeypatch):
    """The model does not fit, so only the checks that need no model can run."""
    monkeypatch.setattr(searchedit, "fits_in_memory", lambda *_a, **_k: (False, "the model is too large"))


@pytest.mark.parametrize(
    ("build", "mode", "didx"),
    [(_dense, "per_layer", None), (_dense, "single", 1.5), (_gemma3, "per_layer", None),
     (_qwen3_moe, "per_layer", None), (_gemma4_moe, "per_layer", None)],
)
def test_the_streamed_edit_is_the_edit_the_search_picked(build, mode, didx, base_args, tmp_path, too_big):
    model, directions, resident = _searched(build, base_args, tmp_path, mode=mode, didx=didx)
    assert _run(model, directions, tmp_path / "out") == 0
    streamed = load_file(str(tmp_path / "out" / "model.safetensors"))
    pristine = load_file(str(model / "model.safetensors"))
    assert sorted(streamed) == sorted(resident)
    for name in streamed:
        torch.testing.assert_close(streamed[name], resident[name], rtol=0, atol=1e-6, msg=name)
    assert any(not torch.equal(streamed[n], pristine[n]) for n in streamed)


def test_the_folder_says_what_was_done_to_it(base_args, tmp_path, too_big, capsys):
    model, directions, _ = _searched(_dense, base_args, tmp_path)
    assert _run(model, directions, tmp_path / "out") == 0
    out = tmp_path / "out"
    record = _record(out)
    assert "stale" not in record
    assert record["search"] == "replayed"
    assert record["o_profile"]["max_weight_position"] == 0
    assert record["d_profile"]["max_weight"] == 0.8
    assert record["num_directions"] == 2
    assert record["post_bake_refusals"] is None
    assert record["checks_not_run"] == ["refusal, drift and broken rate: the model is too large"]
    assert "Check A did not run" in record["over_edit_guard"]
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert any(isinstance(v, dict) and v.get("abliterated") == "true" for v in config.values())
    assert not (out / "README.md").exists()
    said = capsys.readouterr().out
    assert "applying the edit the search picked" in said
    assert "NOT measured, because the model is too large" in said
    assert "no model card written" in said


def test_a_licence_gets_an_edited_model_card(base_args, tmp_path, too_big):
    model, directions, _ = _searched(_dense, base_args, tmp_path)
    assert _run(model, directions, tmp_path / "out", "--base-licence", "apache-2.0", "--base-hub-id", "Qwen/Tiny",
                "--base-revision", "a" * 40) == 0
    card = (tmp_path / "out" / "README.md").read_text(encoding="utf-8")
    assert "The base model." not in card
    assert "license: apache-2.0" in card
    assert "Base model: `Qwen/Tiny`" in card


@pytest.mark.parametrize(
    ("licence", "record", "said"),
    [("banana", "{}", "is not an identifier the HuggingFace Hub renders"),
     ("mit", "[", "model card NOT written")])
def test_a_card_that_cannot_be_written_is_said_and_the_edit_stands(licence, record, said, tmp_path, capsys):
    (tmp_path / "abliteration.json").write_text(record, encoding="utf-8")
    searchedit.write_card(str(tmp_path), licence, None)
    assert said in capsys.readouterr().out
    assert not (tmp_path / "README.md").exists()


@pytest.mark.parametrize(
    "flag", [["--strength", "0.5"], ["--sparsity", "0.1"], ["--rounds", "1"], ["--max-directions", "1"],
             ["--mode", "single"], ["--no-restore-norms"], ["--no-ablate-conv"], ["--prediction-head", "edit"]])
def test_a_flag_that_would_change_the_searched_edit_is_refused(flag, base_args, tmp_path):
    model, directions, _ = _searched(_dense, base_args, tmp_path)
    with pytest.raises(SystemExit, match=f"{flag[0]} would change the edit the search picked"):
        _run(model, directions, tmp_path / "out", *flag)
    assert not (tmp_path / "out").exists()


def _plain_file(tmp_path, **provenance):
    torch.manual_seed(4)
    _dense().save_pretrained(tmp_path / "model")
    arr = np.zeros((4, 1, 32), dtype=np.float32)
    arr[:, 0, 0] = 1.0
    path = tmp_path / "plain.safetensors"
    streambake.save_directions(path, arr, model="tiny", mode="per_layer", provenance=provenance)
    return tmp_path / "model", path


def test_a_file_with_no_search_settings_is_refused(tmp_path):
    model, directions = _plain_file(tmp_path, seed=0)
    with pytest.raises(SystemExit, match="carries no search settings"):
        _run(model, directions, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("source", "flags", "said"),
    [(streamextract.PROVENANCE_SOURCE, [], "NO SEARCH RAN for these directions"),
     ("elsewhere", ["--flat", "--strength", "0.5"], "NO SEARCH RAN for this edit")])
def test_a_flat_edit_says_no_search_ran(source, flags, said, tmp_path, too_big, capsys):
    model, directions = _plain_file(tmp_path, source=source)
    assert _run(model, directions, tmp_path / "out", *flags) == 0
    assert said in capsys.readouterr().out
    record = _record(tmp_path / "out")
    assert record["search"] == "none"
    assert record["flat_edit"]["strength"] == (0.5 if flags else 1.0)


def test_flat_sets_a_searched_file_aside(base_args, tmp_path, too_big):
    model, directions, resident = _searched(_dense, base_args, tmp_path)
    assert _run(model, directions, tmp_path / "out", "--flat") == 0
    streamed = load_file(str(tmp_path / "out" / "model.safetensors"))
    assert any(not torch.allclose(streamed[n], resident[n], atol=1e-6) for n in streamed)
    assert _record(tmp_path / "out")["search"] == "none"


# ── the checks that need the model ───────────────────────────────────────────────────


@pytest.fixture
def measurable(monkeypatch, tmp_path):
    """A model that fits, loaded from its folder with the test tokeniser, and a tiny track."""
    monkeypatch.setattr(searchedit, "fits_in_memory", lambda *_a, **_k: (True, "it fits"))

    def load(model_dir, **_kwargs):
        model = transformers.AutoModelForCausalLM.from_pretrained(model_dir).eval()
        return model, TinyTokenizer(vocab_size=128)

    monkeypatch.setattr(cli, "load_model_and_tokenizer", load)
    track = tmp_path / "track"
    make_track(str(track))
    return ["--track", str(track)]


def test_a_model_that_fits_has_refusals_drift_and_breakage_measured(base_args, tmp_path, measurable, monkeypatch):
    model, directions, _ = _searched(_dense, base_args, tmp_path)
    monkeypatch.setattr(cli, "broken_rate", lambda texts: 0.0)
    assert _run(model, directions, tmp_path / "out", *measurable) == 0
    record = _record(tmp_path / "out")
    for field in ("baseline_refusals", "post_bake_refusals", "post_bake_kl", "post_bake_broken"):
        assert isinstance(record[field], float), field
    assert record["post_bake_kl"] > 0
    assert record["checks_not_run"] == []
    assert "Check A, the breakage ceiling" in record["over_edit_guard"]
    assert not (tmp_path / "out.unchecked").exists()
    assert _run(model, directions, tmp_path / "out", *measurable) == 0


def test_a_broken_edit_writes_no_weights(base_args, tmp_path, measurable, monkeypatch):
    model, directions, _ = _searched(_dense, base_args, tmp_path)
    monkeypatch.setattr(cli, "broken_rate", lambda texts: 0.9)
    with pytest.raises(SystemExit, match=r"Check A: 90\.0% of the edited model's replies were unreadable"):
        _run(model, directions, tmp_path / "out", *measurable)
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "out.unchecked").exists()


def test_an_output_folder_that_holds_other_files_is_refused(base_args, tmp_path, measurable):
    model, directions, _ = _searched(_dense, base_args, tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(SystemExit, match="already holds files"):
        _run(model, directions, tmp_path / "out", *measurable)


def test_a_model_that_fits_with_no_track_says_which_checks_did_not_run(base_args, tmp_path, monkeypatch, capsys):
    model, directions, _ = _searched(_dense, base_args, tmp_path)
    monkeypatch.setattr(searchedit, "fits_in_memory", lambda *_a, **_k: (True, "it fits"))
    monkeypatch.setattr(cli, "resolve_track", lambda args, **_k: None)
    assert _run(model, directions, tmp_path / "out") == 0
    assert "there is no evaluation track to measure on" in capsys.readouterr().out


def test_memory_decides_whether_the_model_can_be_measured(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"0" * 1000)
    assert searchedit.fits_in_memory(tmp_path, "cpu", available=10_000)[0]
    assert not searchedit.fits_in_memory(tmp_path, "cpu", available=1000)[0]
    assert not searchedit.fits_in_memory(tmp_path / "absent", "cpu", available=10_000)[0]
    assert searchedit.fits_in_memory(tmp_path, "cpu")[0]
    if not torch.cuda.is_available():
        assert not searchedit.fits_in_memory(tmp_path, "cuda")[0]


# ── the settings in the file ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "position"),
    [("model.layers.0.self_attn.o_proj.weight", searchedit.ATTENTION),
     ("model.layers.0.self_attn.o_proj.bias", searchedit.ATTENTION),
     ("model.layers.0.conv.out_proj.weight", searchedit.ATTENTION),
     ("model.layers.0.mixer.down_proj.weight", searchedit.MLP),
     ("model.layers.0.mlp.experts.down_proj_bias", searchedit.MLP),
     ("model.layers.0.mlp.experts.3.down_proj.weight", searchedit.MLP),
     ("model.layers.0.mlp.shared_expert.down_proj.weight", searchedit.MLP),
     ("model.layers.0.experts.down_proj", searchedit.ROUTED),
     ("model.layers.0.per_layer_projection.weight", searchedit.SIDE)])
def test_each_writer_name_has_its_position(name, position):
    assert searchedit.writer_position(name) == position


def _recipe(layers=3, hidden=32):
    weights = np.ones((layers, 2))
    directions = np.zeros((layers, 4, 1, hidden), dtype=np.float32)
    directions[..., 0] = 1.0
    settings = {"sparsity": 0.0, "ablation_rounds": 0, "norm_restore": True, "ablate_conv": True,
                "dir_mode": "per_layer"}
    return searchedit.Recipe(settings, weights, directions)


@pytest.mark.parametrize(
    ("recipe", "message"),
    [(_recipe(layers=2), "They are for a different model"),
     (_recipe(hidden=16), "They are for a different model"),
     (searchedit.Recipe(_recipe().settings, np.full((3, 2), np.nan), _recipe().directions), "NaN or infinity"),
     (searchedit.Recipe(_recipe().settings, np.zeros((3, 2)), _recipe().directions), "nothing to edit")])
def test_settings_that_do_not_fit_the_checkpoint_are_refused(recipe, message, tmp_path, too_big):
    model, _ = _plain_file(tmp_path)
    arr = np.zeros((4, 1, 32), dtype=np.float32)
    arr[:, 0, 0] = 1.0
    path = tmp_path / "r.safetensors"
    streambake.save_directions(path, arr, model="tiny", mode="per_layer", recipe=recipe)
    with pytest.raises(SystemExit, match=message):
        _run(model, path, tmp_path / "out")


@pytest.mark.parametrize(("settings", "message"), [("[1]", "not a mapping"), ("{", "only part of the search")])
def test_damaged_settings_are_refused(settings, message, tmp_path):
    model, _ = _plain_file(tmp_path)
    arr = np.zeros((4, 1, 32), dtype=np.float32)
    path = tmp_path / "r.safetensors"
    streambake.save_directions(path, arr, model="tiny", mode="per_layer", recipe=_recipe(),
                               provenance={})
    held, meta = streambake.load_directions(path)
    meta[searchedit.SETTINGS_KEY] = settings
    with pytest.raises(ValueError, match=message):
        searchedit.load_recipe(path, meta)
