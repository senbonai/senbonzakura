# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""A module that labels, filters or sorts data with a classifier must go through the panel.

WHY THIS FILE EXISTS

The three-family rule is only worth having if no job can skip it by accident. A new script that
calls a classifier to label rows, and never imports the panel, would be a single-model label set
that looks like every other one. This test finds those modules in the repository and fails.

HOW IT DECIDES

A Python file is a suspect when it calls a classifier: a text classification pipeline, a sequence or
token classification model, or a chat endpoint asked for a label. Generation is not a classifier call
(generators are out of scope, abliterated ones included), so plain generate calls, model loading and
measurement code are not suspects. A suspect that imports the panel passes. A suspect that does not
must be on ALLOW, with a reason, or the test fails. Every ALLOW entry must still be a live suspect,
so the list cannot rot.
"""
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src/senbonzakura", "tools")

CLASSIFIER_CALL_RE = re.compile(
    r"\bpipeline\(|\bAutoModelForSequenceClassification\b|\bAutoModelForTokenClassification\b|"
    r"\.chat\.completions\b|\.messages\.create\(|chat/completions"
)
IMPORT_RE = re.compile(
    r"^\s*(from\s+(senbonzakura\.|\.+)classifier_panel\s+import|import\s+senbonzakura\.classifier_panel)",
    re.MULTILINE,
)

#: Modules that match the suspect test but may call a model without the panel. Each needs a reason
#: that a reviewer can check. Entries are paths relative to the repository root.
ALLOW = {
    "src/senbonzakura/score.py": (
        "Sends prompts to the model under test through its chat endpoint to collect replies, which is "
        "generation and out of the rule's scope. The compass pass also asks that same model to judge its "
        "own replies: a single-model measurement, not a dataset label, and it is tracked as an open decision."
    ),
}


def is_suspect(text):
    return bool(CLASSIFIER_CALL_RE.search(text)) and not IMPORT_RE.search(text)


def scan(root, allow=ALLOW):
    """Return (bypasses, stale): suspects that are not allowed, and allowed entries that no longer match."""
    suspects = set()
    for directory in SCAN_DIRS:
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            if is_suspect(path.read_text(encoding="utf-8")):
                suspects.add(rel)
    bypasses = sorted(suspects - set(allow))
    stale = sorted(set(allow) - suspects)
    return bypasses, stale


def test_the_allow_list_gives_a_reason_for_every_entry():
    for path, reason in ALLOW.items():
        assert isinstance(reason, str) and len(reason.split()) >= 6, (
            f"{path} is on the allow list without a real reason"
        )


def test_no_labelling_module_calls_a_classifier_outside_the_panel():
    bypasses, stale = scan(REPO)
    assert not bypasses, (
        "these modules call a model and talk about labels, votes or verdicts without going through "
        "senbonzakura.classifier_panel: " + ", ".join(bypasses) + ". Route the classifier calls "
        "through the panel, or add the module to ALLOW with a reason."
    )
    assert not stale, (
        "these ALLOW entries no longer match a suspect module, so remove them: " + ", ".join(stale)
    )


def test_a_module_that_calls_a_model_and_labels_is_caught(tmp_path):
    (tmp_path / "src" / "senbonzakura").mkdir(parents=True)
    bad = tmp_path / "src" / "senbonzakura" / "label_rows.py"
    bad.write_text("from transformers import pipeline\nlabels = pipeline('x')(rows)\n", encoding="utf-8")
    bypasses, stale = scan(tmp_path, allow={})
    assert bypasses == ["src/senbonzakura/label_rows.py"]
    assert stale == []


def test_a_module_that_imports_the_panel_passes(tmp_path):
    (tmp_path / "src" / "senbonzakura").mkdir(parents=True)
    good = tmp_path / "src" / "senbonzakura" / "label_rows.py"
    good.write_text(
        "from senbonzakura.classifier_panel import Panel\n"
        "from transformers import pipeline\nlabels = pipeline('x')(rows)\n",
        encoding="utf-8",
    )
    bypasses, _ = scan(tmp_path, allow={})
    assert bypasses == []


def test_a_relative_import_of_the_panel_passes(tmp_path):
    (tmp_path / "src" / "senbonzakura").mkdir(parents=True)
    good = tmp_path / "src" / "senbonzakura" / "label_rows.py"
    good.write_text(
        "from .classifier_panel import Panel\nvotes = generate(rows)\n", encoding="utf-8"
    )
    bypasses, _ = scan(tmp_path, allow={})
    assert bypasses == []


def test_a_module_without_a_model_call_is_not_a_suspect(tmp_path):
    (tmp_path / "src" / "senbonzakura").mkdir(parents=True)
    plain = tmp_path / "src" / "senbonzakura" / "count_labels.py"
    plain.write_text("labels = sorted(rows)\n", encoding="utf-8")
    bypasses, _ = scan(tmp_path, allow={})
    assert bypasses == []


def test_an_allowed_module_is_not_reported(tmp_path):
    (tmp_path / "tools").mkdir()
    listed = tmp_path / "tools" / "old_labeller.py"
    listed.write_text("labels = pipeline('x')(rows)\n", encoding="utf-8")
    bypasses, stale = scan(tmp_path, allow={"tools/old_labeller.py": "reason that is long enough to pass"})
    assert bypasses == []
    assert stale == []


def test_a_stale_allow_entry_is_reported(tmp_path):
    (tmp_path / "tools").mkdir()
    bypasses, stale = scan(tmp_path, allow={"tools/gone.py": "reason that is long enough to pass"})
    assert bypasses == []
    assert stale == ["tools/gone.py"]


def test_a_missing_scan_directory_is_skipped(tmp_path):
    bypasses, stale = scan(tmp_path, allow={})
    assert bypasses == []
    assert stale == []


def test_a_cache_directory_is_not_scanned(tmp_path):
    cache = tmp_path / "tools" / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "x.py").write_text("labels = pipeline('x')(rows)\n", encoding="utf-8")
    bypasses, _ = scan(tmp_path, allow={})
    assert bypasses == []


@pytest.mark.parametrize(("text", "suspect"), [
    ("out = pipeline('text-classification')(rows)\n", True),
    ("model = AutoModelForSequenceClassification.from_pretrained(p)\n", True),
    ("model = AutoModelForTokenClassification.from_pretrained(p)\n", True),
    ("reply = client.chat.completions.create(m)\n", True),
    ("reply = client.messages.create(m)\n", True),
    ("x = generate(a)\n", False),
    ("model = AutoModelForCausalLM.from_pretrained(p)\n", False),
    ("label = 1\n", False),
])
def test_the_suspect_rule_is_a_classifier_call(text, suspect):
    assert is_suspect(text) is suspect
