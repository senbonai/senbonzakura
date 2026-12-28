# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""The default name for an edited copy, and where it is proposed.

The rule is `<base stem>-Senbonzakura-Abliterated`. These tests pin the rule itself, the CLI's `--out` default
through `resolve_out`, the guided prompt's default, a typed name being kept, and the GGUF quant tag that follows.
"""
import pytest

from senbonzakura import editname, interactive, parser, quantise

pytestmark = pytest.mark.usefixtures("a_machine_with_nothing_on_it")


@pytest.mark.parametrize(("base", "expected"), [
    ("Qwen3-1.7B", "Qwen3-1.7B-Senbonzakura-Abliterated"),
    ("Qwen/Qwen3-1.7B", "Qwen3-1.7B-Senbonzakura-Abliterated"),
    ("/home/someone/models/Qwen3-1.7B/", "Qwen3-1.7B-Senbonzakura-Abliterated"),
    ("C:\\models\\Qwen3-1.7B", "Qwen3-1.7B-Senbonzakura-Abliterated"),
])
def test_the_default_is_the_base_name_with_the_suffix_and_no_org(base, expected):
    assert editname.edited_name(base) == expected


def test_a_base_that_already_ends_in_the_suffix_is_not_doubled():
    assert editname.edited_name("Qwen3-1.7B-senbonzakura-abliterated") == "Qwen3-1.7B-Senbonzakura-Abliterated"
    assert editname.edited_name("org/Qwen3-1.7B-Senbonzakura-Abliterated") == "Qwen3-1.7B-Senbonzakura-Abliterated"


def test_a_base_that_is_only_the_suffix_is_named_model_and_not_doubled():
    assert editname.edited_name("senbonzakura-abliterated") == "model-Senbonzakura-Abliterated"


def test_spaces_and_unsafe_characters_become_hyphens():
    assert editname.edited_name("My Model (v2)?") == "My-Model-v2-Senbonzakura-Abliterated"


def test_unicode_is_made_filesystem_safe_and_a_base_with_nothing_left_is_named_model():
    assert editname.edited_name("Qwén-模型") == "Qw-n-Senbonzakura-Abliterated"
    assert editname.edited_name("模型") == "model-Senbonzakura-Abliterated"


def test_a_very_long_name_is_capped_with_the_suffix_kept_whole():
    name = editname.edited_name("a" * 300)
    assert len(name) == editname.MAX_LENGTH
    assert name.endswith(editname.SUFFIX)


def test_an_empty_or_dot_only_base_is_named_model():
    assert editname.edited_name("") == "model-Senbonzakura-Abliterated"
    assert editname.edited_name("..") == "model-Senbonzakura-Abliterated"


def test_the_gguf_quant_tag_goes_after_the_suffix(tmp_path):
    source = tmp_path / f"{editname.edited_name('Qwen3-1.7B')}.gguf"
    target = quantise.default_output(source, "Q4_K_M")
    assert target.name == "Qwen3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf"


def test_the_gguf_export_plan_names_its_file_after_the_suffixed_source(tmp_path):
    from senbonzakura import gguf_export
    source = tmp_path / "Qwen3-1.7B-Senbonzakura-Abliterated.gguf"
    source.write_bytes(b"GGUF")
    out = tmp_path / "exports"
    out.mkdir()
    steps = gguf_export.plan(source, out)
    assert [step.target.name for step in steps] == ["Qwen3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf"]


def test_resolve_out_fills_the_default_from_the_model_when_no_out_was_typed():
    args = parser.build_parser().parse_args(["--model", "Qwen/Qwen3-1.7B"])
    assert args.out is None
    assert parser.resolve_out(args).out == "Qwen3-1.7B-Senbonzakura-Abliterated"


def test_resolve_out_keeps_a_typed_out_exactly():
    args = parser.build_parser().parse_args(["--model", "Qwen/Qwen3-1.7B", "--out", "my weights"])
    assert parser.resolve_out(args).out == "my weights"


def test_resolve_out_without_a_model_names_the_copy_model():
    class Bare:
        out = None
    assert parser.resolve_out(Bare()).out == "model-Senbonzakura-Abliterated"


def test_the_guided_prompt_offers_the_default_and_keeps_a_typed_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out, resume = interactive.ask_output(ask_fn=lambda prompt: "", log=lambda *_: None,
                                         chosen={"model": "Qwen/Qwen3-1.7B"})
    assert out == "Qwen3-1.7B-Senbonzakura-Abliterated"
    assert not resume

    typed = iter(["my-own-name"])
    out, _ = interactive.ask_output(ask_fn=lambda prompt: next(typed), log=lambda *_: None,
                                    chosen={"model": "Qwen/Qwen3-1.7B"})
    assert out == "my-own-name"


def test_a_gguf_repo_name_adds_gguf_after_the_suffix():
    assert editname.edited_name("Qwen/Qwen3-1.7B", gguf=True) == "Qwen3-1.7B-Senbonzakura-Abliterated-GGUF"
    assert editname.edited_name("LiquidAI/LFM3-1.7B", gguf=False) == "LFM3-1.7B-Senbonzakura-Abliterated"


def test_a_gguf_repo_name_is_capped_with_its_extra_tail():
    name = editname.edited_name("a" * 300, gguf=True)
    assert len(name) == editname.MAX_LENGTH
    assert name.endswith(editname.SUFFIX + editname.GGUF_SUFFIX)


def test_a_gguf_base_that_already_carries_the_suffix_is_not_doubled():
    assert editname.edited_name("Qwen3-1.7B-Senbonzakura-Abliterated", gguf=True) == (
        "Qwen3-1.7B-Senbonzakura-Abliterated-GGUF")
