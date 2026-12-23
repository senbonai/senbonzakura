# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""llama.cpp's own gguf-py, pinned: where it is put on the path, and that the pin holds.

The pin is `vendor/pins.json` (`llama_conversion`): a tag, the commit it points at, and the archive and content
checksums. The tree it describes is fetched at build time, so the tests that need it skip where it is absent, as the
vendoring tests do; the ones about the manifest and the path logic always run.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from senbonzakura import llamagguf, vendored, vendoring

ROOT = Path(__file__).resolve().parents[1]


def _pin():
    return json.loads((ROOT / "src/senbonzakura/vendor/pins.json").read_text(encoding="utf-8"))["pins"][
        "llama_conversion"
    ]


# ----------------------------------------------------------------------------- the pin


def test_the_conversion_pin_names_a_tag_a_commit_and_both_checksums():
    pin = _pin()
    assert re.fullmatch(r"b\d{4,6}", pin["tag"])
    assert re.fullmatch(r"[0-9a-f]{40}", pin["commit"]), "a pin by commit needs the whole 40 character commit"
    assert re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]["any"])
    assert re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]["content"])
    assert "gguf-py/gguf/" in pin["assets"]["any"]["keep"]


def test_the_conversion_pin_was_a_release_at_least_seven_days_old_when_it_was_chosen():
    """The day it was refreshed is not recorded, so this holds the weaker truth that is checkable for ever: the pin is
    older than the cooldown today, and it names a publication time at all.
    """
    pin = _pin()
    published = dt.datetime.fromisoformat(pin["published"])
    assert dt.datetime.now(dt.UTC) - published >= dt.timedelta(days=vendoring.COOLDOWN_DAYS)


def test_the_pin_is_newer_than_the_one_that_could_not_read_the_newest_designs():
    """b11046 was the tag before this refresh; the point of the refresh is a newer gguf-py, never an older one."""
    assert int(_pin()["tag"][1:]) > 11046


def test_the_vendored_gguf_py_here_is_the_pinned_one_when_it_is_present():
    folder = llamagguf.vendored_path()
    if folder is None:
        pytest.skip("the vendored gguf-py is fetched at build time and is not in this checkout")
    constants = (folder / "gguf" / "constants.py").read_text(encoding="utf-8")
    assert "class GGMLQuantizationType" in constants


# ----------------------------------------------------------------------------- the newest quant types


_DEQUANTISE_ALL = textwrap.dedent(
    """
    import json, sys
    import numpy as np
    from senbonzakura import llamagguf
    where = llamagguf.activate()
    import gguf
    from gguf import quants
    out = {"where": where, "types": {}}
    rng = np.random.default_rng(0)
    for qtype in sorted(quants._type_traits, key=int):
        block, size = gguf.GGML_QUANT_SIZES[qtype]
        raw = rng.integers(0, 256, size=(3, 2 * size), dtype=np.uint8)
        values = gguf.dequantize(raw, qtype)
        out["types"][qtype.name] = list(values.shape) + [block]
    print(json.dumps(out))
    """
)


def test_every_quant_type_the_vendored_gguf_py_knows_dequantises_through_gguf_dequantize():
    """The newest types (the IQ family, TQ, MXFP4 and the newer K variants) are the ones PyPI's gguf lacked."""
    if llamagguf.vendored_path() is None:
        pytest.skip("the vendored gguf-py is fetched at build time and is not in this checkout")
    done = subprocess.run(
        [sys.executable, "-c", _DEQUANTISE_ALL], capture_output=True, text=True, timeout=300, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert got["where"] == "vendored"
    for name in (
        "IQ1_S",
        "IQ1_M",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_S",
        "IQ3_XXS",
        "IQ3_S",
        "IQ4_NL",
        "IQ4_XS",
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
        "TQ1_0",
        "TQ2_0",
        "MXFP4",
    ):
        assert name in got["types"], f"{name} is not dequantisable by the pinned gguf-py"
    for name, (rows, cols, block) in got["types"].items():
        assert (rows, cols) == (3, 2 * block), f"{name} came out the wrong shape"


# ----------------------------------------------------------------------------- the path logic


@pytest.fixture
def fake_tree(tmp_path, monkeypatch):
    """A vendored tree whose `gguf` is a marker module, with `sys.path` and `sys.modules` restored afterwards."""
    root = tmp_path / "src"
    package = root / "gguf-py" / "gguf"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("MARKER = 'vendored'\n", encoding="utf-8")
    monkeypatch.setattr(vendored, "VENDOR_SRC", root)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in [n for n in sys.modules if n == "gguf" or n.startswith("gguf.")]:
        monkeypatch.delitem(sys.modules, name)
    yield root / "gguf-py"
    for name in [n for n in sys.modules if n == "gguf" or n.startswith("gguf.")]:
        sys.modules.pop(name, None)


def test_no_vendored_tree_means_the_installed_package_is_used(tmp_path, monkeypatch):
    monkeypatch.setattr(vendored, "VENDOR_SRC", tmp_path)
    assert llamagguf.vendored_path() is None
    assert llamagguf.activate() == "installed"


def test_a_vendored_tree_is_put_first_and_imported(fake_tree):
    assert llamagguf.vendored_path() == fake_tree
    assert llamagguf.activate() == "vendored"
    assert sys.path[0] == str(fake_tree)
    import gguf

    assert gguf.MARKER == "vendored"
    assert llamagguf.source() == "vendored"


def test_a_folder_already_on_the_path_is_moved_to_the_front_not_added_twice(fake_tree):
    sys.path.append(str(fake_tree))
    llamagguf.activate()
    assert sys.path[0] == str(fake_tree) and sys.path.count(str(fake_tree)) == 1


def test_activating_twice_changes_nothing(fake_tree):
    llamagguf.activate()
    first = list(sys.path)
    assert llamagguf.activate() == "vendored"
    assert sys.path == first


def test_a_gguf_imported_from_elsewhere_is_replaced_by_the_vendored_one(fake_tree, tmp_path):
    other = tmp_path / "other" / "gguf"
    other.mkdir(parents=True)
    (other / "__init__.py").write_text("MARKER = 'installed'\n", encoding="utf-8")
    sys.path.insert(0, str(other.parent))
    import gguf

    assert gguf.MARKER == "installed" and llamagguf.source() == "installed"
    sys.modules["gguf.sub"] = type(sys)("gguf.sub")
    assert llamagguf.activate() == "vendored"
    assert "gguf.sub" not in sys.modules
    import gguf as again

    assert again.MARKER == "vendored"


def test_a_module_without_a_file_is_not_the_vendored_one(fake_tree):
    sys.modules["gguf"] = type(sys)("gguf")
    assert llamagguf.source() == "installed"
    assert llamagguf.activate() == "vendored"


def test_source_says_when_gguf_was_not_imported(fake_tree):
    assert llamagguf.source() == "not imported"


def test_an_import_that_still_finds_another_gguf_is_refused_loudly(fake_tree, monkeypatch):
    monkeypatch.setattr(llamagguf, "_is_under", lambda module, folder: False)
    with pytest.raises(ImportError, match="still found"):
        llamagguf.activate()


def test_a_path_outside_the_folder_is_not_under_it(tmp_path):
    module = type(sys)("m")
    module.__file__ = str(tmp_path / "a.py")
    assert llamagguf._is_under(module, tmp_path)
    assert not llamagguf._is_under(module, tmp_path / "elsewhere")
