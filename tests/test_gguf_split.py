# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A GGUF split over several files, read as one model: the parts found, checked and unpacked; every way it fails.

The split files are written by gguf-py's own writer (`split_max_tensors`), which is llama.cpp's `gguf-split` in Python,
so the names and the three `split.*` keys are exactly what a published model carries. The bad cases are made by
renaming, deleting, truncating or rewriting those parts.
"""

from __future__ import annotations

import os
import shutil

import pytest
import torch
from safetensors.torch import load_file

from senbonzakura import gguf_import as G
from senbonzakura import gguf_io, gguf_split, llamagguf, unpackers
from senbonzakura.gguf_split import GGUFSplitError
from tests.test_gguf_import import _model_dir, _tiny, write_gguf

llamagguf.activate()
import gguf  # noqa: E402


def _written(model):
    """How many tensors `write_gguf` writes for the model (a tied output head isn't one)."""
    tied = model.config.tie_word_embeddings
    return sum(1 for k in model.state_dict() if not (k == "lm_head.weight" and tied))


def _split(folder, name="model", parts=3, model=None, **options):
    """A tiny qwen2 written as `parts` GGUF files; returns their paths in order."""
    model = model or _tiny("qwen2")
    write_gguf(folder / f"{name}.gguf", model, split=-(-_written(model) // parts), **options)
    found = sorted(p for p in os.listdir(folder) if p.startswith(name + "-") and p.endswith(".gguf"))
    return [str(folder / p) for p in found]


def _bare(path, *, arch="qwen2", number=None, count=None, tensors=None, names=("a.weight",)):
    """One part with the split keys the caller wants, and no others."""
    writer = gguf.GGUFWriter(str(path), arch)
    if number is not None:
        writer.add_uint16(gguf_split.KEY_NO, number)
    if count is not None:
        writer.add_uint16(gguf_split.KEY_COUNT, count)
    if tensors is not None:
        writer.add_int32(gguf_split.KEY_TENSORS, tensors)
    for name in names:
        writer.add_tensor(name, torch.zeros(2, 2).numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path)


# ----------------------------------------------------------------------------- names


def test_a_split_name_says_its_stem_its_number_and_the_count():
    assert gguf_split.parse("/x/Qwen3-30B-Q4_K_M-00002-of-00005.gguf") == gguf_split.Part("Qwen3-30B-Q4_K_M", 2, 5)
    assert gguf_split.parse("model-00001-OF-00002.GGUF") == gguf_split.Part("model", 1, 2)
    assert gguf_split.parse("model.gguf") is None
    assert gguf_split.is_split("a-00001-of-00002.gguf") and not gguf_split.is_split("a-1-of-2.gguf")


def test_every_part_name_a_split_name_promises_is_listed_in_order():
    assert gguf_split.part_names("m-00002-of-00003.gguf") == [
        "m-00001-of-00003.gguf",
        "m-00002-of-00003.gguf",
        "m-00003-of-00003.gguf",
    ]


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("model.gguf", "isn't one part of a split GGUF"),
        ("m-00001-of-00000.gguf", "between 1 and 1024"),
        ("m-00001-of-99999.gguf", "between 1 and 1024"),
        ("m-00004-of-00003.gguf", "is part 4 of 3, which can't be"),
        ("m-00000-of-00003.gguf", "is part 0 of 3, which can't be"),
    ],
)
def test_a_split_name_that_cannot_be_true_is_refused(name, reason):
    with pytest.raises(GGUFSplitError, match=reason):
        gguf_split.part_names(name)


# ----------------------------------------------------------------------------- finding the parts


def test_a_file_that_is_not_split_is_its_own_only_part(tmp_path):
    assert gguf_split.find_parts(str(tmp_path / "model.gguf")) == [str(tmp_path / "model.gguf")]


def test_every_part_is_found_whichever_one_is_named(tmp_path):
    parts = _split(_model_dir(tmp_path))
    assert len(parts) == 3
    for part in parts:
        assert gguf_split.find_parts(part) == parts


def test_the_part_names_are_matched_without_regard_to_case(tmp_path):
    folder = _model_dir(tmp_path)
    parts = _split(folder)
    os.rename(parts[1], folder / "MODEL-00002-of-00003.gguf")
    found = gguf_split.find_parts(parts[0])
    assert [os.path.basename(p) for p in found] == [
        "model-00001-of-00003.gguf",
        "MODEL-00002-of-00003.gguf",
        "model-00003-of-00003.gguf",
    ]


def test_a_missing_part_is_named(tmp_path):
    parts = _split(_model_dir(tmp_path))
    os.remove(parts[1])
    with pytest.raises(GGUFSplitError) as caught:
        gguf_split.find_parts(parts[0])
    assert caught.value.missing == ("model-00002-of-00003.gguf",) and caught.value.kind == "missing"
    assert "split into 3 GGUF files" in str(caught.value)
    assert "model-00002-of-00003.gguf is missing" in str(caught.value)
    assert "Download it into the same folder" in str(caught.value)


def test_several_missing_parts_are_all_named_in_one_sentence(tmp_path):
    parts = _split(_model_dir(tmp_path))
    os.remove(parts[0])
    os.remove(parts[2])
    with pytest.raises(GGUFSplitError) as caught:
        gguf_split.find_parts(parts[1])
    assert caught.value.missing == ("model-00001-of-00003.gguf", "model-00003-of-00003.gguf")
    assert "model-00001-of-00003.gguf and model-00003-of-00003.gguf are missing" in str(caught.value)
    assert "Download them" in str(caught.value)


def test_a_folder_that_cannot_be_listed_is_refused(tmp_path):
    with pytest.raises(GGUFSplitError, match="couldn't be listed to find the other parts"):
        gguf_split.find_parts(str(tmp_path / "nowhere" / "m-00001-of-00002.gguf"))


# ----------------------------------------------------------------------------- checking them


def test_a_whole_set_of_parts_is_one_group_with_every_tensor_counted(tmp_path):
    parts = _split(_model_dir(tmp_path))
    group = gguf_split.inspect(parts[2])
    assert group.paths == tuple(parts)
    assert group.architecture == "qwen2"
    assert group.tensors == _written(_tiny("qwen2"))


def test_a_file_that_is_not_split_is_a_group_of_one(tmp_path):
    path = write_gguf(_model_dir(tmp_path) / "one.gguf", _tiny("qwen2"))
    group = gguf_split.inspect(str(path))
    assert group.paths == (str(path),) and group.architecture == "qwen2"


def test_a_part_swapped_with_another_is_refused(tmp_path):
    folder = _model_dir(tmp_path)
    parts = _split(folder)
    os.rename(parts[1], folder / "tmp.gguf")
    os.rename(parts[2], parts[1])
    os.rename(folder / "tmp.gguf", parts[2])
    with pytest.raises(
        GGUFSplitError, match=r"model-00002-of-00003.gguf says it is part 3 .* its file name says part 2"
    ):
        gguf_split.inspect(parts[0])


def test_a_part_from_a_model_split_another_way_is_refused(tmp_path):
    folder = _model_dir(tmp_path)
    parts = _split(folder)
    # the three parts renamed as three of four: every file is there, but each says it is one of three
    for index, part in enumerate(parts, 1):
        os.rename(part, folder / f"model-{index:05d}-of-00004.gguf")
    shutil.copy(folder / "model-00003-of-00004.gguf", folder / "model-00004-of-00004.gguf")
    with pytest.raises(GGUFSplitError, match="says the model has 3 parts, but its file name says 4"):
        gguf_split.inspect(str(folder / "model-00001-of-00004.gguf"))


def test_a_file_that_says_it_is_a_part_but_is_not_named_like_one_is_refused(tmp_path):
    folder = _model_dir(tmp_path)
    parts = _split(folder)
    os.rename(parts[0], folder / "renamed.gguf")
    with pytest.raises(GGUFSplitError, match="one part of a model split into 3 files, but its name doesn't say so"):
        gguf_split.inspect(str(folder / "renamed.gguf"))


def test_parts_that_disagree_on_the_tensor_total_are_refused(tmp_path):
    folder = _model_dir(tmp_path)
    one = _bare(folder / "m-00001-of-00002.gguf", number=0, count=2, tensors=2)
    two = _bare(folder / "m-00002-of-00002.gguf", number=1, count=2, tensors=3, names=("b.weight",))
    with pytest.raises(GGUFSplitError, match=r"disagree on how many tensors the model has \(2 and 3\)") as caught:
        gguf_split.inspect(one)
    assert caught.value.kind == "mismatch"
    assert two


def test_parts_whose_tensors_do_not_add_up_are_refused(tmp_path):
    folder = _model_dir(tmp_path)
    one = _bare(folder / "m-00001-of-00002.gguf", number=0, count=2, tensors=5)
    _bare(folder / "m-00002-of-00002.gguf", number=1, count=2, tensors=5, names=("b.weight",))
    with pytest.raises(GGUFSplitError, match="hold 2 tensors between them and the model says it has 5"):
        gguf_split.inspect(one)


def test_parts_of_different_designs_are_refused(tmp_path):
    folder = _model_dir(tmp_path)
    one = _bare(folder / "m-00001-of-00002.gguf", number=0, count=2, tensors=2)
    _bare(folder / "m-00002-of-00002.gguf", arch="llama", number=1, count=2, tensors=2, names=("b.weight",))
    with pytest.raises(GGUFSplitError, match=r"different designs \(qwen2 and llama\)"):
        gguf_split.inspect(one)


def test_parts_that_never_say_what_design_they_are_are_refused(tmp_path):
    folder = _model_dir(tmp_path)
    one = _bare(folder / "m-00001-of-00002.gguf", number=0, count=2)
    _bare(folder / "m-00002-of-00002.gguf", number=1, count=2, names=("b.weight",))

    def read(path, *, max_bytes):
        header = gguf_io.read_header(path, max_bytes=max_bytes)
        header["metadata"].pop("general.architecture", None)
        return header

    with pytest.raises(GGUFSplitError, match="none of the 2 parts says what design the model is"):
        gguf_split.inspect(one, read=read)


def test_a_part_that_cannot_be_read_is_named_not_skipped(tmp_path):
    folder = _model_dir(tmp_path)
    parts = _split(folder, parts=2)
    with open(parts[1], "wb") as fh:
        fh.write(b"this is an HTML error page, not a GGUF")
    with pytest.raises(
        GGUFSplitError, match=r"model-00002-of-00002.gguf, one part of a split GGUF, couldn't be read"
    ) as caught:
        gguf_split.inspect(parts[0])
    assert caught.value.kind == "damaged"
    assert "download it again" in _message(lambda: gguf_split.inspect(parts[0]))


def _message(call):
    try:
        call()
    except GGUFSplitError as exc:
        return str(exc)
    raise AssertionError("it did not refuse")


def test_a_tensor_held_in_two_parts_is_refused(tmp_path):
    folder = _model_dir(tmp_path)
    one = _bare(folder / "m-00001-of-00002.gguf", number=0, count=2, tensors=2)
    two = _bare(folder / "m-00002-of-00002.gguf", number=1, count=2, tensors=2)
    with pytest.raises(GGUFSplitError, match=r"the tensor a.weight is held in both m-00001-of-00002.gguf and m-00002"):
        gguf_split.tensor_names([one, two])


def test_the_tensor_names_of_every_part_come_back_in_order(tmp_path):
    parts = _split(_model_dir(tmp_path))
    names = gguf_split.tensor_names(parts)
    assert names[0] == "token_embd.weight" and len(names) == len(set(names))


def test_a_tensor_table_that_cannot_be_read_is_refused_naming_the_part(tmp_path):
    folder = _model_dir(tmp_path)
    one = _bare(folder / "m-00001-of-00002.gguf", number=0, count=2, tensors=2)

    def broken(path, *, max_bytes):
        raise gguf_io.GGUFError("the table is cut short")

    with pytest.raises(
        GGUFSplitError, match=r"m-00001-of-00002.gguf, one part of a split GGUF, has a tensor table that"
    ) as caught:
        gguf_split.tensor_names([one], read_tensors=broken)
    assert caught.value.kind == "damaged"


# ----------------------------------------------------------------------------- reading them as one


def test_a_reader_over_every_part_lists_every_tensor_and_the_first_parts_settings(tmp_path):
    parts = _split(_model_dir(tmp_path))
    reader = gguf_split.open_reader(parts[1], gguf.GGUFReader)
    assert isinstance(reader, gguf_split.SplitReader) and reader.paths == tuple(parts)
    assert len(reader.tensors) == _written(_tiny("qwen2"))
    assert reader.fields["general.architecture"].contents() == "qwen2"
    assert len(reader.readers) == 3


def test_a_reader_over_a_whole_file_is_gguf_pys_own(tmp_path):
    path = write_gguf(_model_dir(tmp_path) / "one.gguf", _tiny("qwen2"))
    assert isinstance(gguf_split.open_reader(str(path), gguf.GGUFReader), gguf.GGUFReader)


def test_a_reader_over_parts_refuses_what_the_checks_refuse(tmp_path):
    parts = _split(_model_dir(tmp_path))
    os.remove(parts[2])
    with pytest.raises(GGUFSplitError, match=r"model-00003-of-00003\.gguf is missing"):
        gguf_split.open_reader(parts[0], gguf.GGUFReader)


def test_the_unpack_reads_the_tensors_across_the_parts_and_matches_the_unsplit_file(tmp_path):
    folder = _model_dir(tmp_path)
    model = _tiny("qwen2")
    parts = _split(folder, parts=3, model=model)
    whole = write_gguf(folder / "whole.gguf", model)
    out_split, out_whole = tmp_path / "split-out", tmp_path / "whole-out"
    record = G.convert(parts[0], str(out_split), fetch=None)
    G.convert(str(whole), str(out_whole), fetch=None)
    a = {}
    b = {}
    for f in sorted(out_split.glob("*.safetensors")):
        a.update(load_file(str(f)))
    for f in sorted(out_whole.glob("*.safetensors")):
        b.update(load_file(str(f)))
    assert a.keys() == b.keys() and a
    for key, value in a.items():
        assert torch.equal(value, b[key]), key
    assert any(
        "read across 3 parts, model-00001-of-00003.gguf to model-00003-of-00003.gguf" in n for n in record["notes"]
    )


def test_a_split_file_found_in_a_folder_is_planned_from_its_first_part(tmp_path):
    folder = _model_dir(tmp_path)
    parts = _split(folder)
    assert unpackers.find(str(folder))[1] == parts[0]
    found = G.plan(parts[0], fetch=None)
    model = _tiny("qwen2")
    assert found.weights == sum(int(t.numel()) for k, t in model.state_dict().items() if k != "lm_head.weight")


def test_a_missing_part_stops_the_plan_with_its_name(tmp_path):
    folder = _model_dir(tmp_path)
    parts = _split(folder)
    os.remove(parts[1])
    with pytest.raises(GGUFSplitError, match=r"model-00002-of-00003\.gguf is missing"):
        G.plan(parts[0], fetch=None)


def test_code_that_opens_the_reader_by_name_reads_every_part_inside_the_block_and_only_there(tmp_path):
    parts = _split(_model_dir(tmp_path))
    original = gguf.GGUFReader
    with gguf_split.reading_parts(gguf):
        inside = gguf.GGUFReader(parts[0])
        assert isinstance(inside, gguf_split.SplitReader)
        whole = write_gguf(tmp_path / "one.gguf", _tiny("qwen2"))
        assert isinstance(gguf.GGUFReader(str(whole)), original)
        assert isinstance(gguf.GGUFReader(str(whole), "r"), original)
        assert isinstance(gguf.GGUFReader(parts[0], "r"), original)
    assert gguf.GGUFReader is original


def test_the_reader_is_put_back_even_when_the_block_fails(tmp_path):
    original = gguf.GGUFReader
    with pytest.raises(RuntimeError, match="boom"), gguf_split.reading_parts(gguf):
        raise RuntimeError("boom")
    assert gguf.GGUFReader is original
