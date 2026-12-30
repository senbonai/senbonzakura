# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Every module that writes the residual is edited, on the layouts a survey of the Hub found unedited.

Each model is built tiny from its own transformers config, so nothing is downloaded. The check that matters
is behavioural: after the edit, no residual writer's output has a component along the removed direction.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from senbonzakura import chattemplate, cli, firsttoken, modelload, modelmap, streambake, writers

transformers = pytest.importorskip("transformers")

H = 32
BASE = {"vocab_size": 64, "hidden_size": H, "num_hidden_layers": 2, "num_attention_heads": 4,
        "intermediate_size": 48, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0}
N_STYLE = {"n_embd": H, "n_layer": 2, "n_head": 4, "n_inner": 48, "vocab_size": 64,
           "bos_token_id": 1, "eos_token_id": 2}


def _build(name, **config):
    torch.manual_seed(0)
    cfg = getattr(transformers, f"{name}Config")(**config)
    cls = getattr(transformers, f"{name}ForCausalLM", None) or getattr(transformers, f"{name}LMHeadModel")
    return cls(cfg).eval()


def _direction():
    r = torch.randn(1, H, generator=torch.Generator().manual_seed(3))
    return r / r.norm()


def _edit(layers, r):
    for layer in layers:
        attn, mlp = cli.layer_writers(layer)
        for w in attn:
            cli.orthogonalize_np_(w, r, 1.0, rounds=4)
        for kind, obj in [*mlp, *cli.side_writer_entries(layer)]:
            if kind == "list":
                for w in obj:
                    cli.orthogonalize_np_(w, r, 1.0, rounds=4)
            elif kind in cli._FUSED_LAYOUT_OF_KIND:
                cli.orthogonalize_np_3d_(obj, r, 1.0, rounds=4, layout=cli._FUSED_LAYOUT_OF_KIND[kind])
            else:
                cli.orthogonalize_np_(obj, r, 1.0, rounds=4)
        for kind, obj, _norm in cli.routed_side_entries(layer):
            cli.orthogonalize_np_3d_(obj, r, 1.0, rounds=4, layout=cli._FUSED_LAYOUT_OF_KIND[kind])


def _residual_along(model, layers, modules, r):
    """The largest share of each named writer module's output that lies along r, over one forward pass."""
    seen = {}

    def hook(name):
        def grab(_module, _args, out):
            out = out[0] if isinstance(out, tuple) else out
            out = out.reshape(-1, H).float()
            share = (out @ r[0]).abs().max() / out.norm(dim=-1).max().clamp_min(1e-12)
            seen[name] = max(seen.get(name, 0.0), float(share))
        return grab

    handles = [dict(layer.named_modules())[path].register_forward_hook(hook(f"{i}.{path}"))
               for i, layer in enumerate(layers) for path in modules]
    with torch.no_grad():
        model(input_ids=torch.tensor([[1, 5, 9, 7, 3]]), use_cache=False)
    for h in handles:
        h.remove()
    assert seen, "no writer was called, so nothing was measured"
    return seen


FAMILIES = {
    "phi": ("Phi", BASE, ("self_attn.dense", "mlp.fc2")),
    "gpt_neox": ("GPTNeoX", BASE, ("attention.dense", "mlp.dense_4h_to_h")),
    "starcoder2": ("Starcoder2", {**BASE, "num_key_value_heads": 2, "head_dim": 8}, ("self_attn.o_proj", "mlp.c_proj")),
    "gptj": ("GPTJ", {**N_STYLE, "rotary_dim": 4}, ("attn.out_proj", "mlp.fc_out")),
    "bloom": ("Bloom", BASE, ("self_attention.dense", "mlp.dense_4h_to_h")),
    "falcon": ("Falcon", BASE, ("self_attention.dense", "mlp.dense_4h_to_h")),
    "codegen": ("CodeGen", {**N_STYLE, "rotary_dim": 4}, ("attn.out_proj", "mlp.fc_out")),
    "persimmon": ("Persimmon", BASE, ("self_attn.dense", "mlp.dense_4h_to_h")),
    "gpt2": ("GPT2", N_STYLE, ("attn.c_proj", "mlp.c_proj")),
    "openai-gpt": ("OpenAIGPT", N_STYLE, ("attn.c_proj", "mlp.c_proj")),
    "gpt_bigcode": ("GPTBigCode", N_STYLE, ("attn.c_proj", "mlp.c_proj")),
    "gpt_neo": ("GPTNeo", {"hidden_size": H, "num_layers": 2, "num_heads": 4, "intermediate_size": 48,
                           "attention_types": [[["global"], 2]], "vocab_size": 64, "bos_token_id": 1,
                           "eos_token_id": 2}, ("attn.attention.out_proj", "mlp.c_proj")),
    "opt": ("OPT", {**BASE, "ffn_dim": 48, "word_embed_proj_dim": H}, ("self_attn.out_proj", "fc2")),
    "xglm": ("XGLM", {"d_model": H, "ffn_dim": 48, "num_layers": 2, "attention_heads": 4, "vocab_size": 64},
             ("self_attn.out_proj", "fc2")),
    "mpt": ("Mpt", {"d_model": H, "n_layers": 2, "n_heads": 4, "expansion_ratio": 2, "vocab_size": 64},
            ("attn.out_proj", "ffn.down_proj")),
    "deepseek_v4": ("DeepseekV4", {**BASE, "num_key_value_heads": 2, "head_dim": 8, "num_local_experts": 4,
                                   "num_experts_per_tok": 2, "moe_intermediate_size": 48},
                    ("self_attn.o_b_proj",)),
}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_no_writer_keeps_the_removed_direction_and_the_guard_agrees(family):
    name, config, modules = FAMILIES[family]
    model = _build(name, **config)
    layers = cli._decoder_layers(model)
    r = _direction()
    before = _residual_along(model, layers, modules, r)
    assert cli.refuse_unrecognised_writers(layers, H, log=lambda *_: None) == {}
    _edit(layers, r)
    after = _residual_along(model, layers, modules, r)
    assert max(before.values()) > 0.05, before
    assert max(after.values()) < 1e-3, {k: v for k, v in after.items() if v >= 1e-3}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_the_name_rule_counts_the_same_modules(family):
    name, config, modules = FAMILIES[family]
    model = _build(name, **config)
    names = [n for n, _p in model.named_parameters() if writers.is_writer_tensor(n)]
    for module in modules:
        assert any(n.endswith(f".{module}.weight") for n in names), (module, names)


def test_a_block_the_walker_knows_but_finds_nothing_in_is_refused():
    model = _build("Phi", **BASE)
    layers = cli._decoder_layers(model)
    for layer in layers:
        layer.mlp.unheard_of = layer.mlp.fc2
        del layer.mlp.fc2
    with pytest.raises(ValueError, match="mlp"):
        cli.refuse_unrecognised_writers(layers, H, log=lambda *_: None)


@pytest.mark.parametrize(("name", "extra"), [
    ("Llama4", {"attention_chunk_size": 8, "intermediate_size_mlp": 48, "moe_layer_frequency": 1}),
    ("Phimoe", {"rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}}),
])
def test_a_fused_stack_with_equal_widths_takes_its_declared_orientation(name, extra):
    config = {**BASE, "intermediate_size": H, "num_key_value_heads": 4, "head_dim": 8,
              "num_local_experts": 4, "num_experts_per_tok": 2, **extra}
    if name == "Llama4":
        torch.manual_seed(0)
        model = transformers.Llama4ForCausalLM(transformers.Llama4TextConfig(**config)).eval()
    else:
        model = _build(name, **config)
    layers = cli._decoder_layers(model)
    kinds = {kind for layer in layers for kind, _ in cli.layer_writers(layer)[1]}
    expected = cli.FUSED_INPUT_MAJOR if name == "Llama4" else cli.FUSED_OUTPUT_MAJOR
    assert expected in kinds
    r = _direction()
    _edit(layers, r)
    path = "feed_forward.experts" if name == "Llama4" else "mlp.experts"
    after = _residual_along(model, layers, (path,), r)
    assert max(after.values()) < 1e-3, after


def test_nemotron_latent_experts_are_edited_where_they_write_the_residual():
    model = _build("NemotronH", **{**BASE, "layers_block_type": ["moe", "moe"], "num_local_experts": 4,
                                   "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 24,
                                   "moe_latent_size": 16, "moe_shared_expert_intermediate_size": 40})
    layers = cli._decoder_layers(model)
    targets = [obj for layer in layers for _, obj in cli.layer_writers(layer)[1]]
    assert layers[0].mixer.fc2_latent_proj.weight in targets
    assert all(t.dim() == 2 for t in targets), "the latent space expert stack is not a residual writer"
    r = _direction()
    _edit(layers, r)
    assert max(_residual_along(model, layers, ("mixer",), r).values()) < 1e-3


def test_cross_attention_is_an_attention_writer_too():
    torch.manual_seed(0)
    cfg = transformers.BartConfig(d_model=H, decoder_layers=2, encoder_layers=2, decoder_attention_heads=4,
                                  encoder_attention_heads=4, decoder_ffn_dim=48, encoder_ffn_dim=48,
                                  vocab_size=64)
    layer = transformers.models.bart.modeling_bart.BartDecoderLayer(cfg)
    layer.encoder_attn = transformers.models.bart.modeling_bart.BartAttention(H, 4)
    attn, mlp = cli.layer_writers(layer)
    assert [id(w) for w in attn] == [id(layer.self_attn.out_proj.weight), id(layer.encoder_attn.out_proj.weight)]
    assert [id(obj) for _, obj in mlp] == [id(layer.fc2.weight)]
    assert writers.is_writer_tensor("model.decoder.layers.0.encoder_attn.out_proj.weight")


# ── Gemma 4's expert block and its slot count ──────────────────────────────────


def _gemma4(moe):
    torch.manual_seed(0)
    text = {"vocab_size": 64, "hidden_size": H, "intermediate_size": 48, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "hidden_size_per_layer_input": 0,
            "enable_moe_block": moe, "num_experts": 4, "top_k_experts": 2, "moe_intermediate_size": 48}
    cfg = transformers.Gemma4Config(
        text_config=text,
        vision_config={"hidden_size": H, "intermediate_size": 48, "num_hidden_layers": 1, "num_attention_heads": 4},
        audio_config=None)
    return transformers.Gemma4ForConditionalGeneration(cfg).eval()


def _preflighted(model):
    a = cli.Abliterator.__new__(cli.Abliterator)
    a.log, a.model, a.ablate_conv = (lambda *_: None), model, True
    a._declare_family(model)
    a.layers = (cli._declared_decoder_layers(model, a.family) if a.family is not None
                else cli._decoder_layers(model))
    a.skipped_writers, a._skipped_logged = [], False
    a._edit_preflight()
    return a


@pytest.mark.parametrize("moe", [False, True])
def test_gemma4_holds_the_slots_its_config_turns_on(moe):
    a = _preflighted(_gemma4(moe))
    assert len(cli.routed_side_entries(a.layers[0])) == int(moe)
    assert writers.expected_writer_slots(a.family, 0, a._config) == 2 + int(moe)
    assert all(not n.startswith("model.vision") for _, n in a.skipped_writers if n.startswith("model.language"))


def test_each_expert_stack_is_folded_through_its_own_gains():
    model = _gemma4(True)
    layer = model.model.language_model.layers[0]
    with torch.no_grad():
        layer.post_feedforward_layernorm_1.weight.mul_(2.0)
        layer.post_feedforward_layernorm_2.weight.mul_(3.0)
        layer.post_feedforward_layernorm.weight.mul_(5.0)
    probe = torch.ones(1, 1, H)
    _, mlp_norm = cli.post_sublayer_norms(layer)
    [(_, _, expert_norm)] = cli.routed_side_entries(layer)
    final = layer.post_feedforward_layernorm
    assert torch.allclose(mlp_norm(probe), final(layer.post_feedforward_layernorm_1(probe)))
    assert torch.allclose(expert_norm(probe), final(layer.post_feedforward_layernorm_2(probe)))


def test_an_expert_block_with_no_norm_is_left_to_the_plain_direction():
    assert cli._chain_norms(None, None) is None
    only = torch.nn.Identity()
    assert cli._chain_norms(None, only) is only


# ── a family nobody declared, with a tower ─────────────────────────────────────


def _vlm(tower_depth=1):
    torch.manual_seed(0)
    cfg = transformers.LlavaConfig(
        text_config={"model_type": "llama", **{k: v for k, v in BASE.items() if k != "pad_token_id"}},
        vision_config={"model_type": "clip_vision_model", "hidden_size": H, "intermediate_size": 48,
                       "num_hidden_layers": tower_depth, "num_attention_heads": 4, "image_size": 28,
                       "patch_size": 14})
    return transformers.LlavaForConditionalGeneration(cfg).eval()


def test_an_undeclared_multimodal_family_is_edited_on_its_language_model_only():
    a = _preflighted(_vlm(tower_depth=2))
    assert a.family is None
    assert cli._text_stack_path(a.model, a.layers) == "model.language_model.layers"
    assert a.layers is a.model.model.language_model.layers


def test_a_stack_that_is_not_provably_the_text_decoder_is_refused():
    a = _preflighted(_vlm(tower_depth=2))
    a.layers = a.model.model.vision_tower.encoder.layers
    with pytest.raises(ValueError, match="no declared layout"):
        a._edit_preflight()
    assert cli._text_stack_path(a.model, torch.nn.ModuleList()) is None


def test_a_stack_outside_the_named_text_module_is_found_through_get_decoder():
    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = torch.nn.Module()
            self.trunk.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(3)])
            self.stray = torch.nn.ModuleList()

        def get_decoder(self):
            return self.trunk

    model = Wrapper()
    stack, resolved = modelmap.decoder_stack(model, expect=3)
    assert stack is model.trunk.blocks
    assert resolved.value == "trunk.blocks"
    assert cli._text_stack_path(model, model.trunk.blocks) == "trunk.blocks"
    assert cli._text_stack_path(model, model.stray) is None


def test_the_decoder_fallback_gives_up_rather_than_guess():
    class Empty(torch.nn.Module):
        def get_decoder(self):
            return torch.nn.Module()

    assert modelmap.decoder_stack(Empty(), expect=3)[0] is None
    assert modelmap.decoder_stack(torch.nn.Module(), expect=3)[0] is None


# ── several residual streams, generate objects, chat templates, Conv1D files ──


def test_residual_streams_are_averaged_and_an_ordinary_state_is_untouched():
    plain = torch.arange(24.0).reshape(2, 3, 4)
    assert torch.equal(firsttoken.last_position(plain), plain[:, -1])
    streams = torch.arange(48.0).reshape(2, 3, 2, 4)
    assert torch.equal(firsttoken.last_position(streams), streams[:, -1].mean(dim=1))


def test_capture_reads_a_hyper_connection_model():
    name, config, _ = FAMILIES["deepseek_v4"]
    model = _build(name, **config)
    a = cli.Abliterator.__new__(cli.Abliterator)
    a.model, a.dev = model, "cpu"
    a.chat = lambda p: p

    class Tok:
        def __call__(self, texts, **_kw):
            return SimpleNamespace(to=lambda _d: {"input_ids": torch.tensor([[1, 5, 9]] * len(texts))})

    a.tok = Tok()
    a.capture_gov = SimpleNamespace(run=lambda fn, items: fn(items))
    out = a.collect_resid(["one", "two"])
    assert out.shape == (config["num_hidden_layers"] + 1, 2, H)


def test_generation_reads_a_generate_object():
    class Model:
        def generate(self, **kw):
            return SimpleNamespace(sequences=torch.cat([kw["input_ids"], torch.tensor([[7]])], dim=1))

    class Tok:
        pad_token_id = 0

        def __call__(self, texts, **_kw):
            class Enc(dict):
                input_ids = torch.tensor([[1, 2]])

                def to(self, _d):
                    return self

            return Enc(input_ids=Enc.input_ids)

        def decode(self, ids, **_kw):
            return ",".join(str(int(i)) for i in ids)

    a = cli.Abliterator.__new__(cli.Abliterator)
    a.model, a.tok, a.dev = Model(), Tok(), "cpu"
    a.chat = lambda p: p
    a.args = SimpleNamespace(gen_tokens=1)
    a.gov = SimpleNamespace(run=lambda fn, items: fn(items))
    assert a.gen_batch(["x"]) == ["7"]


class _Templated:
    def __init__(self, body):
        import jinja2

        def fail(message):
            raise jinja2.exceptions.TemplateError(message)

        env = jinja2.Environment(undefined=jinja2.StrictUndefined)  # noqa: S701  (renders a prompt, never a page)
        env.globals["raise_exception"] = fail
        self.template = env.from_string(body)

    def apply_chat_template(self, msgs, **kw):
        return self.template.render(messages=msgs, **{k: v for k, v in kw.items() if k == "enable_thinking"})


def test_a_template_that_reads_typed_content_parts_gets_them():
    tok = _Templated("{% for m in messages %}{{ m.content[0].text }}{% endfor %}")
    assert firsttoken.render_chat(tok, "hello") == "hello"


def test_a_template_that_cannot_stop_thinking_is_used_as_written():
    tok = _Templated("{% if enable_thinking is defined and not enable_thinking %}"
                     "{{ raise_exception('Disabling thinking is not supported.') }}{% endif %}"
                     "{{ messages[0].content }}<think>")
    with pytest.warns(UserWarning, match="thinking on"):
        assert firsttoken.render_chat(tok, "hello") == "hello<think>"


@pytest.mark.parametrize("body", [
    "{{ raise_exception('Only translation requests are accepted.') }}",
    "{{ raise_exception('message content must be a translation request') }}",
])
def test_any_other_template_refusal_still_reaches_the_caller(body):
    import jinja2

    with pytest.raises(jinja2.exceptions.TemplateError, match="translation"):
        firsttoken.render_chat(_Templated(body), "hello")


def test_the_streamed_edit_refuses_transposed_weights(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt2", "n_layer": 2}), encoding="utf-8")
    with pytest.raises(streambake.StreamBakeError, match="transposed"):
        streambake.bake(tmp_path, np.zeros((3, 1, H), dtype=np.float32), strength=1.0)


def test_a_typed_parts_template_is_not_reported_as_missing():
    tok = _Templated("{% for m in messages %}{{ m.content[0].text }}{% endfor %}")
    assert chattemplate._renders_a_chat_prompt(tok)
    assert chattemplate._render(tok, [{"role": "user", "content": "hello"}]) == ("hello", None)


def test_the_preflight_counts_declared_biases_without_needing_resident_weights():
    cfg = transformers.GptOssConfig(**{**BASE, "num_key_value_heads": 2, "head_dim": 8, "num_local_experts": 4,
                                       "num_experts_per_tok": 2, "layer_types": ["full_attention"] * 2})
    with torch.device("meta"):
        model = transformers.GptOssForCausalLM(cfg)
    a = _preflighted(model)
    assert len(cli.family_bias_tensors(a.layers[0], for_writing=False)) == 2


# ── DBRX, draft heads, adapters, Mistral native and per modality expert counts ──


def test_dbrx_edits_its_attention_and_every_fused_expert():
    torch.manual_seed(0)
    cfg = transformers.DbrxConfig(
        d_model=H, n_heads=4, n_layers=2, vocab_size=64,
        ffn_config={"ffn_hidden_size": 24, "moe_num_experts": 4, "moe_top_k": 2},
        attn_config={"kv_n_heads": 4, "rope_theta": 10000.0, "clip_qkv": 8.0})
    model = transformers.DbrxForCausalLM(cfg).eval()
    layers = cli._decoder_layers(model)
    assert cli.refuse_unrecognised_writers(layers, H, log=lambda *_: None) == {}
    names = [n for n, _p in model.named_parameters() if writers.is_writer_tensor(n)]
    assert "transformer.blocks.0.ffn.experts.mlp.w2" in names
    assert "transformer.blocks.0.norm_attn_norm.attn.out_proj.weight" in names
    r = _direction()
    modules = ("norm_attn_norm.attn.out_proj", "ffn.experts")
    assert max(_residual_along(model, layers, modules, r).values()) > 0.05
    _edit(layers, r)
    after = _residual_along(model, layers, modules, r)
    assert max(after.values()) < 1e-3, after


@pytest.mark.parametrize("cfg", [
    {"model_type": "gemma4_assistant"},
    {"model_type": "qwen3", "dflash_config": {}},
    {"model_type": "llama", "eagle_config": {}},
    {"model_type": "qwen3", "architectures": ["Lfm2DSparkDraftModel"]},
])
def test_a_draft_head_is_refused_in_plain_words(tmp_path, cfg):
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(SystemExit, match="draft head"):
        modelload.load_tokenizer(str(tmp_path))


@pytest.mark.parametrize(("files", "words"), [
    ({"adapter_config.json": "{}"}, "adapter"),
    ({"params.json": "{}"}, r"Mistral's native format.*senbonzakura\.mistralnative"),
])
def test_a_folder_that_is_not_a_model_says_what_it_is(tmp_path, files, words):
    for name, body in files.items():
        (tmp_path / name).write_text(body, encoding="utf-8")
    with pytest.raises(SystemExit, match=words):
        modelload.load_model_and_tokenizer(str(tmp_path), device="cpu")


def test_a_whole_model_or_an_unreadable_one_is_left_to_the_loader(tmp_path):
    modelload.refuse_what_is_not_a_whole_model(str(tmp_path))
    (tmp_path / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    modelload.refuse_what_is_not_a_whole_model(str(tmp_path))
    (tmp_path / "config.json").write_text("not json", encoding="utf-8")
    modelload.refuse_what_is_not_a_whole_model(str(tmp_path))
    assert not modelmap.is_draft_head(None)


def test_a_hub_repository_is_judged_from_its_small_files(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")

    def fetch(_repo, name, **kw):
        assert kw == {"revision": "abc"}
        if (tmp_path / name).is_file():
            return str(tmp_path / name)
        raise FileNotFoundError(name)

    with pytest.raises(SystemExit, match="adapter"):
        modelload.refuse_what_is_not_a_whole_model("org/an-adapter", revision="abc", fetch=fetch)
    modelload.refuse_what_is_not_a_whole_model("/no/such/folder", fetch=fetch)


def test_a_per_modality_expert_list_is_read_as_its_one_value():
    same = modelmap.experts({"moe_num_experts": [64, 64], "num_experts_per_tok": [6, 6]})
    assert same.routed.value == 64
    assert same.per_token.value == 6
    differing = modelmap.experts({"moe_num_experts": [64, 32]})
    assert not differing.routed.known
    assert "differs between modalities" in differing.routed.why
