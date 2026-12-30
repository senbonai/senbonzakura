# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The unpacker registry and the shared steps every format gets: checked against a fake format.

These tests use a small fake format rather than GGUF, so a failure here means the shared steps are
wrong (the sidecar, the sharding, the partial folder, the absent-module rule), not that one format
read its file wrongly. The GGUF format has its own tests in `test_gguf_import.py`.
"""

import json
import os

import pytest
import torch

from senbonzakura import resources
from senbonzakura import unpackers as U
from senbonzakura.unpackers import Plan, Unpacker, UnpackError


class _Config:
    """A config object with the two attributes `_write` sets and a `save_pretrained` that writes a file."""

    def __init__(self):
        self.architectures = None
        self.dtype = None

    def save_pretrained(self, folder):
        with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as fh:
            json.dump({"architectures": self.architectures}, fh)


def _plan(expected=None, absent=(), path="/src/fake.bin", **kw):
    expected = {"a.weight": (2, 2)} if expected is None else expected
    base = dict(
        path=path,
        format="fake",
        quant="Q4_K_M",
        squeezed=["Q4_K"],
        config=_Config(),
        model_class="FakeLM",
        expected=expected,
        absent=tuple(absent),
        weights=4,
        largest=4,
    )
    base.update(kw)
    return Plan(**base)


def _fake(tensors_fn, plan_fn=None, extras=None, name="fake"):
    return Unpacker(
        name=name,
        find=lambda folder: None,
        plan=plan_fn or (lambda path, **options: _plan()),
        tensors=tensors_fn,
        extras=extras,
    )


def _tensor(*values):
    return torch.tensor(list(values), dtype=torch.float32).reshape(2, -1)


@pytest.fixture
def registry(monkeypatch):
    """An empty registry, so a test sees only the formats it registers."""
    # The built-in formats register once, on first import; importing them into the empty stand-in would lose them.
    U._load_builtin()
    monkeypatch.setattr(U, "UNPACKERS", {})
    return U.UNPACKERS


# --------------------------------------------------------------------------- finding a format


def test_a_folder_with_no_recognised_file_finds_no_format(tmp_path, registry):
    """`find` must say None rather than pick a format at random, because the caller then reads nothing."""
    assert U.find(str(tmp_path)) is None


def test_the_first_format_that_recognises_a_file_is_the_one_found(tmp_path, registry):
    """Order is registration order, so two formats claiming a folder resolve the same way every run."""
    U.register(Unpacker("one", find=lambda folder: None, plan=None, tensors=None))
    second = U.register(Unpacker("two", find=lambda folder: os.path.join(folder, "x.bin"), plan=None, tensors=None))
    U.register(Unpacker("three", find=lambda folder: os.path.join(folder, "y.bin"), plan=None, tensors=None))
    assert U.find(str(tmp_path)) == (second, os.path.join(str(tmp_path), "x.bin"))


def test_registering_a_name_twice_replaces_the_first_so_a_reload_is_harmless(registry):
    """A module imported twice registers twice; the second must replace, never leave two of one format."""
    old = U.register(Unpacker("same", find=None, plan=None, tensors=None))
    new = U.register(Unpacker("same", find=lambda folder: None, plan=None, tensors=None))
    assert registry == {"same": new} and old is not new


def test_the_built_in_gguf_format_is_registered_when_a_folder_is_searched(tmp_path):
    """`find` imports the built-in formats itself, so a caller never has to remember to import them.

    This uses the real registry on purpose: the built-in format registers only once, at its first import.
    """
    U.find(str(tmp_path))
    assert "gguf" in U.UNPACKERS


# --------------------------------------------------------------------------- what a format may declare absent


@pytest.mark.parametrize(
    "prefix",
    [
        "model.vision_tower.",
        "model.vision_adapter.",
        "audio_tower.",
        "model.visual.blocks.",
        "model.multi_modal_projector.",
        "mm_projector.",
        "image_encoder.",
    ],
)
def test_a_vision_or_audio_module_may_be_declared_absent(prefix):
    assert U.check_absent([prefix]) == (prefix,)


def test_a_decoder_block_is_never_declared_absent_so_the_allowance_cannot_hide_a_lost_layer():
    """The allowance covers only modules a text model never runs; a missing decoder layer must stay fatal."""
    with pytest.raises(UnpackError, match=r"model.layers.0. can't be declared absent: only a vision or audio"):
        U.check_absent(["model.vision_tower.", "model.layers.0."])


def test_no_absent_modules_is_an_empty_allowance():
    assert U.check_absent([]) == ()


# --------------------------------------------------------------------------- room before the first byte


def test_the_room_needed_is_the_bf16_copy_with_a_margin_and_the_largest_step_twice_over():
    """The disk figure is 2 bytes a weight plus the margin; the memory figure is the largest tensor at bf16 twice
    over (a reorder's copy) plus one slice being unpacked, because large tensors are unpacked a slice at a time.
    """
    found = _plan(weights=1000, largest=10)
    assert U.requirements(found) == (2100, 40 + 40)


def test_a_large_tensor_is_charged_the_whole_slice_reserve():
    found = _plan(weights=1000, largest=10**9)
    assert U.requirements(found) == (2100, 4 * 10**9 + U.SLICE_BYTES)


def test_a_small_model_is_not_charged_the_slice_reserve():
    """A tiny model needs a few kilobytes, not the 1.5 GiB reserve; charging the reserve refused it on a 770 MB host."""
    _disk, peak = U.requirements(_plan(weights=1000, largest=10))
    assert peak < 1024 * 1024


def test_too_little_disk_is_refused_before_any_work(tmp_path):
    found = _plan(weights=10**6)
    with pytest.raises(UnpackError, match=r"writes about .* is free on the disk that holds .* Free some space"):
        U.check_room(found, str(tmp_path / "out"), memory=10**12, free=1)


def test_too_little_memory_for_the_largest_step_is_refused(tmp_path):
    found = _plan(weights=4, largest=10**6)
    with pytest.raises(UnpackError, match=r"needs about .* of memory at its largest step"):
        U.check_room(found, str(tmp_path / "out"), memory=1, free=10**12)


def test_enough_disk_and_memory_passes_and_returns_both_figures(tmp_path):
    found = _plan(weights=1000, largest=10)
    assert U.check_room(found, str(tmp_path / "out"), memory=10**10, free=10**9) == (2100, 40 + 40)


def test_an_unmeasured_memory_budget_skips_the_memory_check_rather_than_failing(tmp_path, monkeypatch):
    """When the platform can't say how much memory is free, the check is skipped, not treated as plenty
    or as none; the disk check still runs.
    """
    monkeypatch.setattr(resources, "host_memory_budget", lambda: (None, "unmeasured"))
    assert U.check_room(_plan(weights=4, largest=10**9), str(tmp_path / "o"), free=10**12)[0] > 0


def test_the_measured_memory_budget_is_used_when_none_is_passed(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "host_memory_budget", lambda: (1, "meminfo"))
    with pytest.raises(UnpackError, match="is free"):
        U.check_room(_plan(weights=4, largest=10), str(tmp_path / "o"), free=10**12)


# --------------------------------------------------------------------------- the sidecar


def test_a_sidecar_written_is_read_back_unchanged(tmp_path):
    U.write_sidecar(tmp_path, {"schema": U.SCHEMA, "absent": ["model.vision_tower."]})
    assert U.read_sidecar(tmp_path) == {"schema": U.SCHEMA, "absent": ["model.vision_tower."]}


def test_a_folder_without_a_sidecar_is_not_an_unpacked_folder(tmp_path):
    assert U.read_sidecar(tmp_path) is None


@pytest.mark.parametrize("text", ["{not json", "[1, 2]", json.dumps({"schema": "other/9"})])
def test_a_sidecar_that_is_damaged_or_of_another_schema_is_not_read(tmp_path, text):
    """A damaged or foreign record is treated as absent rather than trusted, so no allowance comes from it."""
    (tmp_path / U.SIDECAR).write_text(text, encoding="utf-8")
    assert U.read_sidecar(tmp_path) is None


def test_no_absent_modules_are_declared_for_a_folder_that_is_not_there(tmp_path):
    assert U.absent_modules(None) == ()
    assert U.absent_modules(str(tmp_path / "missing")) == ()


def test_no_absent_modules_are_declared_for_an_ordinary_folder(tmp_path):
    assert U.absent_modules(str(tmp_path)) == ()


def test_the_absent_modules_of_an_unpacked_folder_are_read_and_checked(tmp_path):
    U.write_sidecar(tmp_path, {"schema": U.SCHEMA, "absent": ["model.vision_tower."]})
    assert U.absent_modules(str(tmp_path)) == ("model.vision_tower.",)


def test_a_sidecar_that_declares_a_decoder_absent_is_refused_at_load(tmp_path):
    """A hand-edited record must not be able to allow a missing decoder block."""
    U.write_sidecar(tmp_path, {"schema": U.SCHEMA, "absent": ["model.layers.3."]})
    with pytest.raises(UnpackError, match="can't be declared absent"):
        U.absent_modules(str(tmp_path))


# --------------------------------------------------------------------------- saving and carrying the record


def test_a_model_with_no_absent_modules_saves_as_usual():
    model = torch.nn.Linear(2, 2)
    assert U.saveable_state_dict(model) is None


def test_a_model_with_absent_modules_saves_without_them_and_keeps_the_rest():
    """The absent modules were filled at random, so they must not be written out as if trained."""
    model = torch.nn.Module()
    model.vision_tower = torch.nn.Linear(2, 2)
    model.language = torch.nn.Linear(2, 2)
    model.senbon_absent = ("vision_tower.",)
    kept = U.saveable_state_dict(model)
    assert set(kept) == {"language.weight", "language.bias"}


def test_the_record_is_copied_into_a_saved_copy_and_marked_derived(tmp_path):
    source, out = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    U.write_sidecar(source, {"schema": U.SCHEMA, "quant": "Q8_0"})
    assert U.carry_sidecar(str(source), str(out)) is True
    assert U.read_sidecar(out) == {"schema": U.SCHEMA, "quant": "Q8_0", "derived": True}


def test_a_save_from_a_model_that_was_not_unpacked_carries_nothing(tmp_path):
    assert U.carry_sidecar(None, str(tmp_path)) is False
    assert U.carry_sidecar(str(tmp_path), str(tmp_path)) is False
    assert not (tmp_path / U.SIDECAR).exists()


# --------------------------------------------------------------------------- the unpack itself


def _tensors(*pairs):
    def gen(found):
        yield from pairs

    return gen


def test_an_unpack_writes_a_folder_with_its_index_config_and_sidecar(tmp_path, registry):
    out = tmp_path / "model"
    unpacker = _fake(_tensors(("a.weight", _tensor(1, 2, 3, 4))))
    record = U.unpack(unpacker, "/src/fake.bin", str(out), found=_plan(), memory=10**12, free=10**12)
    assert sorted(os.listdir(out)) == sorted(
        ["config.json", "model-00001-of-00001.safetensors", "model.safetensors.index.json", U.SIDECAR]
    )
    assert not os.path.exists(str(out) + ".partial")
    assert record["tensors"] == 1 and record["files"] == ["model-00001-of-00001.safetensors"]
    assert record["format"] == "fake" and record["quant"] == "Q4_K_M" and record["squeezed"] == ["Q4_K"]
    assert record["dtype"] == "bfloat16" and record["model_class"] == "FakeLM"
    assert record["source"] == "fake.bin" and record["tokeniser"] is None
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {"a.weight": "model-00001-of-00001.safetensors"}
    assert index["metadata"]["total_size"] == 8
    assert json.loads((out / "config.json").read_text())["architectures"] == ["FakeLM"]
    assert U.read_sidecar(out) == record


def test_an_unpack_plans_the_source_itself_when_no_plan_is_given(tmp_path, registry):
    seen = {}

    def plan(path, **options):
        seen.update(path=path, options=options)
        return _plan()

    unpacker = _fake(_tensors(("a.weight", _tensor(1, 2, 3, 4))), plan_fn=plan)
    U.unpack(unpacker, "/src/fake.bin", str(tmp_path / "m"), memory=10**12, free=10**12, fetch=None)
    assert seen == {"path": "/src/fake.bin", "options": {"fetch": None}}


def test_an_existing_folder_is_never_written_over(tmp_path, registry):
    (tmp_path / "model").mkdir()
    with pytest.raises(UnpackError, match="already exists, so nothing was written"):
        U.unpack(_fake(_tensors()), "/src/fake.bin", str(tmp_path / "model"), found=_plan(), memory=10**12, free=10**12)


def test_a_stopped_unpack_leaves_no_partial_folder_and_the_error_is_raised(tmp_path, registry):
    """A folder must only appear complete; a failure part way leaves nothing that looks finished."""

    def broken(found):
        yield "a.weight", _tensor(1, 2, 3, 4)
        raise RuntimeError("disk went away")

    with pytest.raises(RuntimeError, match="disk went away"):
        U.unpack(_fake(broken), "/src/fake.bin", str(tmp_path / "model"), found=_plan(), memory=10**12, free=10**12)
    assert not os.path.exists(str(tmp_path / "model"))
    assert not os.path.exists(str(tmp_path / "model") + ".partial")


def test_a_leftover_partial_folder_from_an_earlier_attempt_is_cleared_first(tmp_path, registry):
    partial = tmp_path / "model.partial"
    partial.mkdir()
    (partial / "stale.txt").write_text("old")
    U.unpack(
        _fake(_tensors(("a.weight", _tensor(1, 2, 3, 4)))),
        "/src/fake.bin",
        str(tmp_path / "model"),
        found=_plan(),
        memory=10**12,
        free=10**12,
    )
    assert not (tmp_path / "model" / "stale.txt").exists()


def test_a_name_that_comes_out_twice_means_the_source_is_not_one_model(tmp_path, registry):
    unpacker = _fake(_tensors(("a.weight", _tensor(1, 2, 3, 4)), ("a.weight", _tensor(5, 6, 7, 8))))
    with pytest.raises(UnpackError, match=r"a.weight came out twice, so the source isn't one model"):
        U.unpack(unpacker, "/src/fake.bin", str(tmp_path / "m"), found=_plan(), memory=10**12, free=10**12)


def test_a_tensor_the_model_needs_that_never_arrives_is_refused_and_named(tmp_path, registry):
    expected = {"a.weight": (2, 2), "b.weight": (2, 2)}
    unpacker = _fake(_tensors(("a.weight", _tensor(1, 2, 3, 4))))
    with pytest.raises(UnpackError, match=r"doesn't hold every tensor the model needs: b.weight"):
        U.unpack(
            unpacker, "/src/fake.bin", str(tmp_path / "m"), found=_plan(expected=expected), memory=10**12, free=10**12
        )


def test_a_long_list_of_missing_tensors_is_cut_to_five_names_and_a_count(tmp_path, registry):
    expected = {f"l.{i:02d}.weight": (2, 2) for i in range(8)}
    with pytest.raises(UnpackError) as stop:
        U.unpack(
            _fake(_tensors()),
            "/src/fake.bin",
            str(tmp_path / "m"),
            found=_plan(expected=expected),
            memory=10**12,
            free=10**12,
        )
    said = str(stop.value)
    assert "l.00.weight, l.01.weight, l.02.weight, l.03.weight, l.04.weight and 3 more" in said
    assert "l.05.weight" not in said


def test_a_missing_vision_module_is_not_needed_when_it_is_declared_absent(tmp_path, registry):
    """The one allowance: a declared absent vision module need not arrive, and the unpack still succeeds."""
    expected = {"a.weight": (2, 2), "vision_tower.w": (2, 2)}
    unpacker = _fake(_tensors(("a.weight", _tensor(1, 2, 3, 4))))
    record = U.unpack(
        unpacker,
        "/src/fake.bin",
        str(tmp_path / "m"),
        found=_plan(expected=expected, absent=("vision_tower.",)),
        memory=10**12,
        free=10**12,
    )
    assert record["absent"] == ["vision_tower."] and record["tensors"] == 1


def test_a_progress_callback_hears_every_tensor_out_of_the_total(tmp_path, registry):
    seen = []
    unpacker = _fake(
        _tensors(("a.weight", _tensor(1, 2, 3, 4)), ("b.weight", _tensor(1, 2, 3, 4))),
        plan_fn=lambda path, **o: _plan(expected={"a.weight": (2, 2), "b.weight": (2, 2)}),
    )
    U.unpack(
        unpacker,
        "/src/fake.bin",
        str(tmp_path / "m"),
        memory=10**12,
        free=10**12,
        progress=lambda done, total: seen.append((done, total)),
    )
    assert seen == [(1, 2), (2, 2)]


def test_a_full_shard_starts_the_next_one_and_the_index_points_at_each(tmp_path, registry, monkeypatch):
    """Each shard holds one tensor here (8 bytes, and the shard limit is 10), so two shards are written."""
    monkeypatch.setattr(U, "SHARD_BYTES", 10)
    expected = {"a.weight": (2, 2), "b.weight": (2, 2)}
    unpacker = _fake(
        _tensors(("a.weight", _tensor(1, 2, 3, 4)), ("b.weight", _tensor(5, 6, 7, 8))),
        plan_fn=lambda path, **o: _plan(expected=expected),
    )
    record = U.unpack(unpacker, "/src/fake.bin", str(tmp_path / "m"), memory=10**12, free=10**12)
    assert record["files"] == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    index = json.loads((tmp_path / "m" / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {
        "a.weight": "model-00001-of-00002.safetensors",
        "b.weight": "model-00002-of-00002.safetensors",
    }


def test_a_source_with_no_tensors_still_writes_one_empty_shard_and_an_empty_index(tmp_path, registry):
    """An empty model is unusual but not an error by itself; the folder is still complete and says so."""
    record = U.unpack(
        _fake(_tensors()), "/src/fake.bin", str(tmp_path / "m"), found=_plan(expected={}), memory=10**12, free=10**12
    )
    assert record["tensors"] == 0 and record["files"] == ["model-00001-of-00001.safetensors"]


def test_the_tokeniser_note_from_the_format_is_recorded(tmp_path, registry):
    unpacker = _fake(_tensors(("a.weight", _tensor(1, 2, 3, 4))), extras=lambda found, folder, beside: "no tokeniser")
    record = U.unpack(unpacker, "/src/fake.bin", str(tmp_path / "m"), found=_plan(), memory=10**12, free=10**12)
    assert record["tokeniser"] == "no tokeniser"


def test_a_plan_that_carries_notes_and_a_base_model_is_recorded_in_the_sidecar(tmp_path, registry):
    found = _plan(notes=["the base config wasn't read"], base_model="org/base")
    record = U.unpack(
        _fake(_tensors(("a.weight", _tensor(1, 2, 3, 4)))),
        "/src/fake.bin",
        str(tmp_path / "m"),
        found=found,
        memory=10**12,
        free=10**12,
    )
    assert record["notes"] == ["the base config wasn't read"] and record["base_model"] == "org/base"
