# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`vendor_llama.py --skip-binaries`: the conversion package and the pinned gguf-py, and no binary.

A test run needs the pinned gguf-py to write and read the newest GGUF designs, and it doesn't need the 17 MB
of llama.cpp binaries that come with the full fetch. The flag must fetch the first and never touch the second, and it
must not rewrite the recorded binary hashes it didn't check.
"""

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

_SPEC = importlib.util.spec_from_file_location("vendor_llama_skip", REPO / "tools" / "packaging" / "vendor_llama.py")
vendor = importlib.util.module_from_spec(_SPEC)
sys.modules["vendor_llama_skip"] = vendor
_SPEC.loader.exec_module(vendor)


def _manifest(tmp_path):
    doc = {
        "pins": {
            "llama.cpp": {"tag": "b1", "published": "2026-01-01T00:00:00Z", "assets": {"linux-x86_64": {}},
                          "sha256": {"linux-x86_64": "kept"}},
            "llama_conversion": {"sha256": {"any": "old"}},
        }
    }
    path = tmp_path / "pins.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_skip_binaries_fetches_the_conversion_package_and_never_the_binaries(monkeypatch, tmp_path, capsys):
    path = _manifest(tmp_path)
    monkeypatch.setattr(vendor.vendoring, "load_manifest", lambda p=None: json.loads(path.read_text("utf-8")))
    monkeypatch.setattr(vendor, "ROOT", tmp_path)
    monkeypatch.setattr(vendor, "vendor_conversion", lambda *a, **k: {"any": "new", "content": "c"})

    def boom(*a, **k):
        raise AssertionError("a binary was fetched")

    monkeypatch.setattr(vendor, "vendor_binaries", boom)
    assert vendor.main(["--skip-binaries", "--platform", "linux-x86_64", "--manifest", str(path)]) == 0
    doc = json.loads(path.read_text("utf-8"))["pins"]
    assert doc["llama.cpp"]["sha256"] == {"linux-x86_64": "kept"}
    assert doc["llama_conversion"]["sha256"] == {"any": "new", "content": "c"}
    capsys.readouterr()


def test_skipping_both_halves_is_refused_with_the_reason(capsys):
    assert vendor.main(["--skip-script", "--skip-binaries"]) == 2
    assert "would fetch nothing" in capsys.readouterr().err
