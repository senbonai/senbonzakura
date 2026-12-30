# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""What `convert` mends in a checkpoint before, and after, the vendored converter refuses it.

The checkpoints, tokenisers and GGUF files here are real files. The converter is stood in for by a script this
file writes, run as a real process, which refuses in the words the vendored one uses and succeeds once the
repair it asked for is in place.
"""

from __future__ import annotations

import json
import textwrap

import numpy as np
import pytest
from safetensors.numpy import save_file

from senbonzakura import convert, convertrepair, gguf_io

tokenizers = pytest.importorskip("tokenizers")
gguf = pytest.importorskip("gguf")


def _folder(d, config, tok_config=None, tokenizer=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if tok_config is not None:
        (d / "tokenizer_config.json").write_text(json.dumps(tok_config), encoding="utf-8")
    if tokenizer is not None:
        (d / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    return d


def _tokenizer(post=None, model="WordLevel"):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.WordLevel({"<unk>": 0, "<s>": 1, "a": 2, "b": 3}, unk_token="<unk>"))  # noqa: S106 - a vocabulary entry
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(["<s>"])
    doc = json.loads(tok.to_str())
    doc["post_processor"] = post
    doc["model"]["type"] = model
    return doc


def _gguf(path, *, declared, blocks):
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(declared)
    for i in range(blocks):
        w.add_tensor(f"blk.{i}.attn_q.weight", np.zeros((2, 2), dtype=np.float32))
    w.add_tensor("output.weight", np.zeros((2, 2), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


# ── fields a current save no longer writes ──────────────────────────────────────

def test_rotary_pct_comes_from_the_rope_parameters(tmp_path):
    d = _folder(tmp_path / "m", {"architectures": ["GPTNeoXForCausalLM"],
                                 "rope_parameters": {"partial_rotary_factor": 0.25}})
    files, done = convertrepair.repairs(d)
    assert json.loads(files["config.json"])["rotary_pct"] == 0.25
    assert "rotary_pct=0.25" in done[0]


@pytest.mark.parametrize("extra", [{"rotary_pct": 0.5, "rope_parameters": {}}, {"rope_parameters": {}}, {}])
def test_rotary_pct_is_not_guessed(tmp_path, extra):
    d = _folder(tmp_path / "m", {"architectures": ["GPTNeoXForCausalLM"], **extra})
    assert convertrepair.repairs(d) == ({}, [])


def test_a_written_rotary_pct_is_kept_and_read_from_the_file(tmp_path):
    d = _folder(tmp_path / "m", {"architectures": ["GPTNeoXForCausalLM"], "model_type": "gpt_neox", "rotary_pct": 0.5,
                                 "rope_parameters": {"partial_rotary_factor": 0.25}})
    files, _ = convertrepair.repairs(d)
    written = json.loads(files["config.json"])
    assert written["rotary_pct"] == 0.5 and written["model_type"] == "gpt_neox-as-written"


def test_hash_layers_are_counted_from_the_layer_types(tmp_path):
    d = _folder(tmp_path / "m", {"architectures": ["DeepseekV4ForCausalLM"],
                                 "mlp_layer_types": ["hash_moe", "hash_moe", "moe"]})
    files, _ = convertrepair.repairs(d)
    assert json.loads(files["config.json"])["num_hash_layers"] == 2


def test_hash_layers_that_are_not_first_are_not_counted(tmp_path):
    d = _folder(tmp_path / "m", {"architectures": ["DeepseekV4ForCausalLM"],
                                 "mlp_layer_types": ["moe", "hash_moe"]})
    assert convertrepair.repairs(d) == ({}, [])


def test_a_bpe_phi_without_a_sentencepiece_file_takes_the_bpe_route(tmp_path):
    d = _folder(tmp_path / "m", {"architectures": ["Phi3ForCausalLM"]},
                {"tokenizer_class": "TokenizersBackend"}, _tokenizer(model="BPE"))
    files, _ = convertrepair.repairs(d)
    assert json.loads(files["tokenizer_config.json"])["tokenizer_class"] == "GPT2Tokenizer"


@pytest.mark.parametrize(("klass", "model", "sentencepiece"), [
    ("GPT2Tokenizer", "BPE", False), ("TokenizersBackend", "Unigram", False), ("TokenizersBackend", "BPE", True)])
def test_a_phi_that_needs_no_repair_is_left_alone(tmp_path, klass, model, sentencepiece):
    d = _folder(tmp_path / "m", {"architectures": ["Phi3ForCausalLM"]}, {"tokenizer_class": klass},
                _tokenizer(model=model))
    if sentencepiece:
        (d / "tokenizer.model").write_bytes(b"x")
    assert convertrepair.repairs(d) == ({}, [])


def test_a_folder_with_unreadable_files_has_nothing_to_repair(tmp_path):
    (tmp_path / "config.json").write_text("{", encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text("[1]", encoding="utf-8")
    assert convertrepair.repairs(tmp_path) == ({}, [])


# ── the beginning token ─────────────────────────────────────────────────────────

@pytest.mark.parametrize(("config", "tok_config"), [
    ({}, {"bos_token": "<s>"}), ({}, {"bos_token": {"content": "<s>"}}), ({"bos_token_id": 1}, {})])
def test_the_repaired_tokeniser_encodes_with_the_beginning_token(tmp_path, config, tok_config):
    d = _folder(tmp_path / "m", config, tok_config, _tokenizer())
    files = convertrepair.bos_repair(d)
    tok = tokenizers.Tokenizer.from_str(files["tokenizer.json"])
    assert tok.encode("a b").ids == [1, 2, 3]
    assert tok.encode("a", "b").ids == [1, 2, 3]
    assert json.loads(files["tokenizer_config.json"])["add_bos_token"] is True


def test_an_existing_post_processor_is_kept_in_front_of_the_token(tmp_path):
    post = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
    d = _folder(tmp_path / "m", {}, {"bos_token": "<s>"}, _tokenizer(post=post))
    doc = json.loads(convertrepair.bos_repair(d)["tokenizer.json"])
    assert [p["type"] for p in doc["post_processor"]["processors"]] == ["ByteLevel", "TemplateProcessing"]


def test_a_tokeniser_that_already_adds_the_token_does_not_get_it_twice(tmp_path):
    first = json.loads(convertrepair.bos_repair(
        _folder(tmp_path / "a", {}, {"bos_token": "<s>"}, _tokenizer()))["tokenizer.json"])
    again = convertrepair.bos_repair(_folder(tmp_path / "b", {}, {"bos_token": "<s>"}, first))
    assert tokenizers.Tokenizer.from_str(again["tokenizer.json"]).encode("a").ids == [1, 2]


def test_no_named_token_means_no_repair(tmp_path):
    assert convertrepair.bos_repair(_folder(tmp_path / "a", {}, {}, _tokenizer())) is None
    assert convertrepair.bos_repair(_folder(tmp_path / "b", {}, {"bos_token": "<nope>"}, _tokenizer())) is None
    assert convertrepair.bos_repair(_folder(tmp_path / "c", {})) is None


# ── the view ────────────────────────────────────────────────────────────────────

def test_a_view_links_everything_but_what_it_replaces_and_keeps_the_name(tmp_path):
    src = _folder(tmp_path / "My-Model", {"a": 1}, {"b": 2})
    (src / "templates").mkdir()
    work = convertrepair.view(src, tmp_path / "parent", {"config.json": '{"a": 3}'})
    assert work.name == "My-Model"
    assert (work / "tokenizer_config.json").is_symlink() and (work / "templates").is_dir()
    assert not (work / "config.json").is_symlink()
    assert json.loads((work / "config.json").read_text())["a"] == 3
    assert json.loads((src / "config.json").read_text())["a"] == 1


# ── the header against the tensors ──────────────────────────────────────────────

def test_a_header_that_matches_its_blocks_passes(tmp_path):
    out = _gguf(tmp_path / "ok.gguf", declared=2, blocks=2)
    convert.check_block_count(out, gguf_io.read_header(out))


def test_a_header_promising_a_block_it_lacks_is_refused(tmp_path):
    out = _gguf(tmp_path / "bad.gguf", declared=3, blocks=2)
    with pytest.raises(gguf_io.GGUFError, match="declares 3 blocks and the tensors provide 2"):
        convert.check_block_count(out, gguf_io.read_header(out))


def test_a_header_with_no_block_count_has_nothing_to_check(tmp_path):
    out = _gguf(tmp_path / "ok.gguf", declared=1, blocks=0)
    header = gguf_io.read_header(out)
    header["metadata"].pop("llama.block_count")
    convert.check_block_count(out, header)


@pytest.mark.parametrize("cfg", [{"mtp_num_hidden_layers": 1}, {"text_config": {"mtp_num_hidden_layers": 1}},
                                 {"text_config": {convert.MTP_LAYERS_KEY: 1}}])
def test_a_draft_head_declared_under_either_name_is_counted(cfg):
    assert convert.mtp_layers(cfg) == 1


# ── running it again ────────────────────────────────────────────────────────────

STAND_IN = """
import json, pathlib, sys
src = pathlib.Path(sys.argv[1])
flag = "--no-mtp" in sys.argv
want = json.loads((src / "config.json").read_text()).get("want")
def die(line):
    print(line)
    sys.exit(1)
if want == "unsupported" and flag:
    die("ERROR:hf-to-gguf:--mtp / --no-nextn are not supported for SomeForCausalLM")
if want in ("missing", "both") and not flag:
    die("    assert self.opt_num_mtp_layers != 0")
tok = src / "tokenizer_config.json"
has_bos = tok.is_file() and json.loads(tok.read_text()).get("add_bos_token") is True
if want in ("bos", "both") and not has_bos:
    die("NotImplementedError: BPE pre-tokenizer was not recognized - update get_vocab_base_pre()")
if want == "hopeless":
    die("BPE pre-tokenizer was not recognized")
if want == "other":
    die("KeyError: 'something'")
print("done")
"""


def _script(tmp_path, body=STAND_IN):
    script = tmp_path / "convert_stand_in.py"
    script.write_text(textwrap.dedent(body), encoding="utf-8")
    return script


def _run(tmp_path, want, *flags):
    import sys

    src = _folder(tmp_path / "m", {"want": want}, {"bos_token": "<s>"}, _tokenizer())
    argv = [sys.executable, str(_script(tmp_path)), str(src), *flags]
    views, said = [], []
    code, tail = convert.convert_with_repairs(argv, tmp_path / "o.gguf", views, verbose=False, log=said.append)
    return code, tail, argv, views, " ".join(said)


def test_a_converter_without_a_draft_head_export_is_run_again_without_the_flag(tmp_path):
    code, _, argv, _, said = _run(tmp_path, "unsupported", "--no-mtp")
    assert code == 0 and "--no-mtp" not in argv and "refuses --no-mtp" in said


def test_a_converter_that_expects_draft_layers_is_run_again_with_the_flag(tmp_path):
    code, _, argv, _, _ = _run(tmp_path, "missing")
    assert code == 0 and argv[-1] == "--no-mtp"


def test_two_refusals_in_turn_are_both_repaired_in_a_view(tmp_path):
    code, _, argv, views, _ = _run(tmp_path, "both")
    assert code == 0 and len(views) == 1 and argv[2].startswith(str(views[0]))


def test_a_repair_is_tried_once_and_then_the_refusal_stands(tmp_path):
    code, tail, _, views, _ = _run(tmp_path, "hopeless")
    assert code == 1 and len(views) == 1 and "not recognized" in tail[-1]


def test_an_unknown_refusal_is_not_run_again(tmp_path):
    code, tail, _, views, said = _run(tmp_path, "other")
    assert code == 1 and views == [] and said == ""


def test_a_repair_that_cannot_be_built_leaves_the_refusal(tmp_path):
    import sys

    src = _folder(tmp_path / "m", {"want": "bos"})
    argv = [sys.executable, str(_script(tmp_path)), str(src)]
    code, _ = convert.convert_with_repairs(argv, tmp_path / "o.gguf", [], verbose=False, log=lambda _l: None)
    assert code == 1 and argv[2] == str(src)


# ── the whole command ───────────────────────────────────────────────────────────

WRITES_A_GGUF = """
import json, pathlib, sys
import gguf, numpy as np
src = pathlib.Path(sys.argv[1])
cfg = json.loads((src / "config.json").read_text())
out = sys.argv[sys.argv.index("--outfile") + 1]
assert cfg["rotary_pct"] == 0.25
w = gguf.GGUFWriter(out, "gptneox")
w.add_file_type(32)
w.add_block_count(cfg["declared"])
w.add_tensor("blk.0.attn_q.weight", np.zeros((2, 2), dtype=np.float32))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
"""


def _command(tmp_path, monkeypatch, **extra):
    d = _folder(tmp_path / "m", {"architectures": ["GPTNeoXForCausalLM"],
                                 "rope_parameters": {"partial_rotary_factor": 0.25}, **extra})
    save_file({"a": np.zeros((2, 2), dtype=np.float32)}, str(d / "model.safetensors"))
    script = _script(tmp_path, WRITES_A_GGUF)
    monkeypatch.setattr(convert, "find_script", lambda _n: script)
    monkeypatch.setattr(convert, "supported_architectures", lambda _s, **k: ({"GPTNeoXForCausalLM"}, [], None))
    out = tmp_path / "o.gguf"
    said = []
    return d, out, said


def test_the_command_converts_through_a_view_and_leaves_nothing_behind(tmp_path, monkeypatch):
    d, out, said = _command(tmp_path, monkeypatch, declared=1)
    assert convert.run([str(d), str(out), "--outtype", "auto"], log=said.append) == 0
    assert any("rotary_pct" in line for line in said)
    assert "rotary_pct" not in (d / "config.json").read_text()
    assert not list(tmp_path.glob("senbonzakura-view-*"))


def test_the_command_refuses_a_draft_head_conversion_whose_header_overclaims(tmp_path, monkeypatch):
    d, out, said = _command(tmp_path, monkeypatch, declared=2, num_nextn_predict_layers=1)
    with pytest.raises(SystemExit, match="declares 2 blocks and the tensors provide 1"):
        convert.run([str(d), str(out), "--outtype", "auto"], log=said.append)


# ── a converter class that writes no file type ──────────────────────────────────

def _typed(path, *dtypes, file_type=None):
    w = gguf.GGUFWriter(str(path), "gptneox")
    if file_type is not None:
        w.add_file_type(file_type)
    for i, dtype in enumerate(dtypes):
        w.add_tensor(f"blk.{i}.attn_qkv.weight", np.zeros((2, 2), dtype=dtype))
    w.add_tensor("output_norm.weight", np.zeros(2, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_a_file_with_no_file_type_is_read_from_its_matrices(tmp_path):
    out = _typed(tmp_path / "a.gguf", np.float16, np.float16)
    assert gguf_io.verify(out, expect_quant="F16")["file_type"] == "F16"


def test_matrices_of_the_wrong_type_still_fail_the_claim(tmp_path):
    out = _typed(tmp_path / "a.gguf", np.float32)
    with pytest.raises(gguf_io.GGUFError, match="is a F32 file"):
        gguf_io.verify(out, expect_quant="F16")


def test_mixed_matrices_leave_the_type_unknown(tmp_path):
    out = _typed(tmp_path / "a.gguf", np.float32, np.float16)
    with pytest.raises(gguf_io.GGUFError, match=r"no readable general\.file_type"):
        gguf_io.verify(out, expect_quant="F16")


def test_a_written_file_type_wins_over_the_tensors(tmp_path):
    out = _typed(tmp_path / "a.gguf", np.float32, file_type=1)
    assert gguf_io.verify(out, expect_quant=False)["file_type"] == "F16"
