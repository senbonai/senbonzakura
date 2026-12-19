# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Each exception class renamed to end in Error still answers to its old name.

The old names were kept as module level aliases so that existing imports and pytest.raises
blocks keep working. Nothing else checks that they stay, so deleting one would pass every other
test until a caller broke. This file is that check: the old name must resolve to the very same
class object as the new one, from the module it was defined in.
"""

import importlib

import pytest

RENAMED_EXCEPTIONS = [
    ("senbonzakura.completion", "CompletionRefused", "CompletionRefusedError"),
    ("senbonzakura.legacyremote", "Refusal", "LegacyRemoteRefusedError"),
    ("senbonzakura.stock_edit", "EditRefused", "EditRefusedError"),
    ("senbonzakura.writers", "UndeclaredExpertLayout", "UndeclaredExpertLayoutError"),
]


@pytest.mark.parametrize(
    ("module_name", "old_name", "new_name"),
    RENAMED_EXCEPTIONS,
    ids=[old for _, old, _ in RENAMED_EXCEPTIONS],
)
def test_the_old_name_is_the_renamed_class_itself(module_name, old_name, new_name):
    module = importlib.import_module(module_name)
    new_class = getattr(module, new_name)
    old_alias = getattr(module, old_name)

    assert isinstance(new_class, type)
    assert issubclass(new_class, BaseException)
    assert old_alias is new_class
