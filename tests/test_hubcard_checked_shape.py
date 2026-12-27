# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`hubcard._checked_shape`: a tensor shape is a list of non-negative integers, or the header is refused."""

import pytest

from senbonzakura import hubcard


def test_a_shape_of_non_negative_integers_is_returned_unchanged():
    assert hubcard._checked_shape([2, 3]) == [2, 3]
    assert hubcard._checked_shape([]) == []


@pytest.mark.parametrize("bad", ["2,3", [2, -1], [2.0], [True, "3"], None])
def test_anything_else_is_refused_with_the_shape_named(bad):
    with pytest.raises(TypeError, match="shape"):
        hubcard._checked_shape(bad)
