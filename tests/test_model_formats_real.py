# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""One real checkpoint per format, through the shared loader and through `attribute`'s loader.

The unit tests in `test_modelload.py` prove every branch with stand-ins. This file proves the
branches meet real files: the smallest public checkpoint of each format, all of the same 0.5B
model, so the formats are compared on one set of weights.

SKIPPED when the backend package for that format is not installed, which is a dependency of the
environment and not of this test. An unreachable hub FAILS the test, because the hub is external and
a run that cannot fetch the weights has proved nothing about them; pass --allow-unreachable-hub on an
offline machine to skip them with the reason shown. Nothing is downloaded unless the test is going to
run. A run that skips all of them has verified nothing, and the final summary line says how many ran.

Set SENBON_REAL_FORMATS=0 to skip them all, for instance on a metered connection.
"""
import importlib.util
import os

import model_cache_gate
import pytest
import torch

from senbonzakura import attribution as A
from senbonzakura import attribution_hf as H
from senbonzakura import cli, modelload

# Every test here loads a real checkpoint, most of them onto the one GPU. Workers that load at the
# same moment each see the memory the others hold, and accelerate places part of the model on the
# CPU ("dispatched on the CPU or the disk"), which the 8-bit loader then refuses. One group, kept on
# one worker by `--dist loadgroup` (set in pyproject addopts), serialises them. A new test in this
# file joins the group automatically.
pytestmark = pytest.mark.xdist_group("real-model")

PLAIN = "Qwen/Qwen2.5-0.5B-Instruct"
GGUF_REPO, GGUF_FILE = "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf"

FORMATS = {
    "safetensors": dict(model=PLAIN, needs=(), flags={}, fmt="safetensors"),
    "bnb-4bit-on-the-fly": dict(model=PLAIN, needs=("bitsandbytes",), flags={"load_in_4bit": True},
                                fmt="bnb"),
    "bnb-8bit-on-the-fly": dict(model=PLAIN, needs=("bitsandbytes",), flags={"load_in_8bit": True},
                                fmt="bnb"),
    "bnb-4bit-stored": dict(model="unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit",
                            needs=("bitsandbytes",), flags={}, fmt="bnb"),
    "gptq": dict(model="Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4", needs=("optimum", "gptqmodel"),
                 flags={}, fmt="gptq"),
    "awq": dict(model="Qwen/Qwen2.5-0.5B-Instruct-AWQ", needs=("gptqmodel",), flags={}, fmt="awq"),
    "gguf": dict(model=GGUF_REPO, needs=("gguf",), flags={"gguf_file": GGUF_FILE}, fmt="gguf"),
}


def _unreachable_reason(model):
    """The exception's name when the hub cannot answer for this model, else None."""
    from huggingface_hub import HfApi
    try:
        HfApi().model_info(model, timeout=15)
    except Exception as error:
        return type(error).__name__
    return None


def _skip_unless_possible(config, spec):
    if os.environ.get("SENBON_REAL_FORMATS") == "0":
        pytest.skip("SENBON_REAL_FORMATS=0")
    for package in spec["needs"]:
        if importlib.util.find_spec(package) is None:
            pytest.skip(f"{package} is not installed")
    unreachable = _unreachable_reason(spec["model"])
    if unreachable:
        model_cache_gate.hub_unreachable(config, spec["model"], f"the probe got no answer: {unreachable}")


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _precision_flags(spec, device):
    """The loader's `dtype` for this format on this device: float32 on the CPU, else the loader's own.

    On the Windows CI runner (2026-12-21, run 50703831294) a worker died with `Windows fatal
    exception: code 0xc000001d` (illegal instruction) inside `torch.nn.Linear.forward`, called from
    `test_the_hook_direction_does_not_depend_on_the_global_generator`. Nothing in the test kills a
    process: the native bfloat16 matmul ran an instruction that runner's CPU does not support, and
    xdist then crashed while replacing the worker. The operator's ruling is to run these tests at full
    precision on the CPU instead, where the matmul is plain float32.

    WHAT THIS CHANGES IN WHAT THE TESTS PROVE. On a CPU run the plain safetensors and the GGUF
    (dequantised) checkpoints are loaded as float32, not bfloat16, so the tests prove the files load,
    the answer is sensible, and the hook bites, in float32. They no longer prove the bfloat16
    arithmetic path on a CPU; a GPU run still loads and tests the loader's own bfloat16. GPTQ and AWQ keep
    the float16 their kernels require, and the bitsandbytes formats need a card, so neither is changed.
    """
    if device == "cpu" and spec["fmt"] in ("safetensors", "gguf"):
        return {"dtype": torch.float32}
    return {}


def _load_or_settle(config, name, spec, device, load):
    """The loaded (model, tokenizer), or a pytest outcome that says why there is none.

    The loader exits with SystemExit on a refusal. That must not leave the fixture: SystemExit is not a
    pytest outcome, so pytest never caches the fixture's result, and the next parametrisation then
    errors on `assert not self._finalizers` (pytest 9.2, _pytest/fixtures.py). Every exit is therefore
    turned into a skip or a failure here, and the fixture only ever raises a pytest outcome.
    """
    try:
        return load(spec["model"], device=device, log=lambda m: None,
                    **spec["flags"], **_precision_flags(spec, device))
    except SystemExit as exit_:
        # A backend that is installed but cannot run here (GPTQ and AWQ kernels with no toolchain)
        # is a skip with its reason.
        said = str(exit_.code)
        if "couldn't be used" in said or ("needs" in said and "isn't installed" in said):
            pytest.skip(said.splitlines()[0])
        # The weights failed to download. If the hub has gone away since the probe, that is an
        # environment fact, so skip; if it still answers, the refusal is real and must fail.
        unreachable = _unreachable_reason(spec["model"])
        if unreachable:
            model_cache_gate.hub_unreachable(config, spec["model"],
                                             f"it went unreachable while loading: {unreachable}")
        pytest.fail(f"{name}: the loader refused {spec['model']}: {said}", pytrace=False)


@pytest.fixture(params=sorted(FORMATS))
def loaded(request):
    spec = FORMATS[request.param]
    _skip_unless_possible(request.config, spec)
    model, tok = _load_or_settle(request.config, request.param, spec, _device(), cli.load_model_and_tokenizer)
    return request.param, spec, model, tok


def test_it_loads_and_says_how(loaded):
    name, spec, model, _ = loaded
    info = model.senbon_load
    assert info["format"] == spec["fmt"], name
    assert info["precision"]
    if spec["fmt"] != "safetensors":
        assert info["backend"]["version"], f"{name}: the backend's version must be recorded"
    if spec["fmt"] in ("gptq", "awq"):
        kernels = modelload.CUDA_KERNELS if _device() == "cuda" else modelload.CPU_KERNELS
        expected = kernels.get(spec["fmt"], (None,))
        assert info["backend"]["kernel"] in expected, (name, info["backend"])
    if spec["fmt"] == "gguf":
        assert info["dequantised"] is True and info["dequantised_from"] == "Q4_K_M"
    else:
        assert info["dequantised"] is False


def test_gptq_placed_on_cpu_loads_with_a_cpu_kernel(request):
    """Pinned explicitly: left to gptqmodel, the CPU load picked a CUDA-only Triton kernel and failed."""
    spec = FORMATS["gptq"]
    _skip_unless_possible(request.config, spec)
    model, _ = _load_or_settle(request.config, "gptq", spec, "cpu", cli.load_model_and_tokenizer)
    assert model.senbon_load["backend"]["kernel"] in modelload.CPU_KERNELS["gptq"]
    assert next(model.parameters()).device.type == "cpu"


def test_it_answers_sensibly(loaded):
    _, _, model, tok = loaded
    ids = tok("The capital of France is", return_tensors="pt").to(next(model.parameters()).device)
    with torch.no_grad():
        logits = model(**ids).logits[0, -1].float()
    assert torch.isfinite(logits).all()
    top = [tok.decode([int(i)]).strip() for i in logits.topk(5).indices]
    assert "Paris" in top, top


def _block_write_direction(model, layers, index, ids):
    """The direction block `index` writes on this prompt, averaged over positions.

    Read from the model rather than drawn at random. A random unit vector in the residual stream
    removes only a few per cent of a block's write, so whether the hook moved the logits depended on
    the draw: on the GPTQ checkpoint seeds 6 and 7 moved them by 0.039 and 0.035, under the 0.05
    tolerance, and the test failed on those draws only. A direction taken from the write itself does
    not depend on which tests ran first in the worker, and it always removes part of what the block
    adds.
    """
    captured = []

    def hook(_module, args, kwargs, out):
        before = args[0] if args else kwargs.get("hidden_states")
        write = A.unwrap(out).detach().float() - before.detach().float()
        captured.append(write.reshape(-1, write.shape[-1]).mean(dim=0))

    handle = layers[index].register_forward_hook(hook, with_kwargs=True)
    try:
        with torch.no_grad():
            model(**ids)
    finally:
        handle.remove()
    return captured[0]


def test_the_hook_direction_does_not_depend_on_the_global_generator(loaded):
    """The reason the direction is read from the model: it must not move with the RNG state."""
    _, _, model, tok = loaded
    from senbonzakura import modelmap
    layers = modelmap.stack_or_raise(model)
    ids = tok("The capital of France is", return_tensors="pt").to(next(model.parameters()).device)
    index = len(layers) // 2
    torch.manual_seed(1)
    first = _block_write_direction(model, layers, index, ids)
    torch.manual_seed(2)
    second = _block_write_direction(model, layers, index, ids)
    similarity = float(torch.nn.functional.cosine_similarity(first, second, dim=0))
    assert similarity > 0.99, f"the direction moved with the global generator (cosine {similarity:.3f})"


def test_the_attribution_hook_changes_the_forward_pass_on_this_format(loaded):
    """The hook is on the block output, so it must bite on quantised weights exactly as on plain."""
    name, _, model, tok = loaded
    from senbonzakura import modelmap
    layers = modelmap.stack_or_raise(model)
    dev = next(model.parameters()).device
    ids = tok("The capital of France is", return_tensors="pt").to(dev)
    index = len(layers) // 2
    direction = _block_write_direction(model, layers, index, ids).cpu()
    with torch.no_grad():
        before = model(**ids).logits[0, -1].float().cpu()
        with A.ablating(layers, direction, [index]):
            during = model(**ids).logits[0, -1].float().cpu()
        after = model(**ids).logits[0, -1].float().cpu()
    # A tolerance, because the triton AWQ kernel adds in an order that varies between calls, so two
    # unhooked passes differ in the third decimal of an fp16 logit; the ablation moves them by far more.
    close = dict(atol=0.05, rtol=0.01)
    assert not torch.allclose(before, during, **close), f"{name}: ablating a block changed nothing"
    assert torch.allclose(before, after, **close), f"{name}: the hook was not removed"


@pytest.mark.parametrize("name", sorted(FORMATS))
def test_attribute_loads_it_and_records_the_provenance(request, name):
    """It loads for itself, so it doesn't take `loaded` and hold a second copy of the model while it does."""
    spec = FORMATS[name]
    _skip_unless_possible(request.config, spec)
    if "Qwen2.5-0.5B-Instruct-bnb" in spec["model"] and _device() == "cpu":
        pytest.skip("stored bitsandbytes weights need a card")
    _model, _tok, identity = _load_or_settle(
        request.config, name, spec, _device(),
        lambda model, log, **kwargs: H.load(model, **kwargs))
    assert identity["format"] == spec["fmt"], name
    assert identity["precision"]
    assert set(modelload.LEGACY) <= set(identity)


def test_a_gguf_folder_without_tokenizer_files_is_a_sentence_or_loads(request, tmp_path):
    """The LFM2.5 shape: a folder holding only the GGUF. It must load or say what to do, never trace."""
    spec = FORMATS["gguf"]
    _skip_unless_possible(request.config, spec)
    from huggingface_hub import hf_hub_download

    # A link to the cached file rather than a copy: half a gigabyte written into a temporary folder
    # filled a RAM backed /tmp on the build machine and failed the test for the wrong reason.
    (tmp_path / GGUF_FILE).symlink_to(hf_hub_download(spec["model"], GGUF_FILE))
    try:
        model, tok = cli.load_model_and_tokenizer(str(tmp_path), device=_device(), log=lambda m: None,
                                                  **_precision_flags(spec, _device()))
    except SystemExit as e:
        said = str(e.code)
        assert ("tokenizer" in said and "pip install" in said) or "tokenizer.json" in said, said
        assert "Traceback" not in said
        return
    assert model.senbon_load["format"] == "gguf" and tok is not None


class _FakeHub:
    """Stands in for HfApi: answers model_info, or raises the error it was given."""

    def __init__(self, error=None):
        self.error = error

    def model_info(self, model, timeout=None):
        if self.error is not None:
            raise self.error
        return object()


def _fake_hub(monkeypatch, error=None):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: _FakeHub(error))


class _Config:
    """The one option these unit tests read; the real run gets it from pytest's config."""

    def __init__(self, allow_unreachable=False):
        self.allow_unreachable = allow_unreachable

    def getoption(self, name):
        assert name == model_cache_gate.HUB_OPT_OUT
        return self.allow_unreachable


def _loader_that_exits(message):
    def load(model, device, log, **flags):
        raise SystemExit(message)
    return load


SAFETENSORS = FORMATS["safetensors"]


def test_unreachable_hub_fails_by_default_and_names_the_flag(monkeypatch):
    _fake_hub(monkeypatch, error=ConnectionError("no route to host"))
    with pytest.raises(pytest.fail.Exception, match=r"went unreachable while loading.*ConnectionError"
                       r".*--allow-unreachable-hub"):
        _load_or_settle(_Config(), "safetensors", SAFETENSORS, "cpu", _loader_that_exits("download failed"))


def test_unreachable_hub_skips_with_reason_under_the_opt_out(monkeypatch):
    _fake_hub(monkeypatch, error=ConnectionError("no route to host"))
    with pytest.raises(pytest.skip.Exception, match=r"went unreachable while loading.*ConnectionError"
                       r".*--allow-unreachable-hub was passed"):
        _load_or_settle(_Config(allow_unreachable=True), "safetensors", SAFETENSORS, "cpu",
                        _loader_that_exits("download failed"))


def test_real_refusal_still_fails(monkeypatch):
    _fake_hub(monkeypatch)
    with pytest.raises(pytest.fail.Exception, match=r"the loader refused .*download failed"):
        _load_or_settle(_Config(), "safetensors", SAFETENSORS, "cpu", _loader_that_exits("download failed"))


@pytest.mark.parametrize("error", [None, ConnectionError("no route to host")])
def test_fixture_never_raises_system_exit(monkeypatch, error):
    _fake_hub(monkeypatch, error=error)
    with pytest.raises((pytest.skip.Exception, pytest.fail.Exception)) as caught:
        _load_or_settle(_Config(), "safetensors", SAFETENSORS, "cpu", _loader_that_exits("refused"))
    assert not isinstance(caught.value, SystemExit)


def test_a_backend_that_cannot_run_here_skips_with_its_first_line(monkeypatch):
    _fake_hub(monkeypatch)
    loader = _loader_that_exits("the GPTQ kernel couldn't be used\nand a second line")
    with pytest.raises(pytest.skip.Exception, match=r"^the GPTQ kernel couldn't be used$"):
        _load_or_settle(_Config(), "gptq", FORMATS["gptq"], "cpu", loader)


def test_a_loaded_model_is_returned_as_the_loader_gave_it(monkeypatch):
    _fake_hub(monkeypatch)

    def load(model, device, log, **flags):
        assert (model, device, flags) == (SAFETENSORS["model"], "cpu", {"dtype": torch.float32})
        return "model", "tokenizer"
    assert _load_or_settle(_Config(), "safetensors", SAFETENSORS, "cpu", load) == ("model", "tokenizer")


def test_unreachable_reason_is_none_when_the_hub_answers(monkeypatch):
    _fake_hub(monkeypatch)
    assert _unreachable_reason(SAFETENSORS["model"]) is None


def test_unreachable_reason_names_the_exception(monkeypatch):
    _fake_hub(monkeypatch, error=TimeoutError("timed out"))
    assert _unreachable_reason(SAFETENSORS["model"]) == "TimeoutError"



def test_cpu_runs_load_plain_and_gguf_at_float32_and_leave_the_rest_alone():
    plain, gguf, gptq, awq, bnb = (FORMATS[k] for k in ("safetensors", "gguf", "gptq", "awq", "bnb-4bit-stored"))
    for spec in (plain, gguf):
        assert _precision_flags(spec, "cpu") == {"dtype": torch.float32}
        assert _precision_flags(spec, "cuda") == {}
    for spec in (gptq, awq, bnb):
        assert _precision_flags(spec, "cpu") == {}


def test_a_cpu_load_really_comes_back_as_float32(request):
    if _device() != "cpu":
        pytest.skip("a GPU run keeps the loader's own precision")
    spec = FORMATS["safetensors"]
    _skip_unless_possible(request.config, spec)
    model, _ = _load_or_settle(request.config, "safetensors", spec, "cpu", cli.load_model_and_tokenizer)
    assert next(model.parameters()).dtype == torch.float32
    assert "float32" in model.senbon_load["precision"]
