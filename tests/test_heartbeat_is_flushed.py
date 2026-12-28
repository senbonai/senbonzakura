# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""A progress heartbeat reaches a redirected log as it is written, not when the run ends.

Found 2026-12-25: with output going to a file the capability probe's lines were block buffered and all
arrived after a 21 minute run had finished, so the run looked hung.
"""

import io
import sys

from senbonzakura import generation_runtime


def test_a_heartbeat_line_is_flushed_when_it_is_written(monkeypatch):
    flushed = []

    class Stream(io.StringIO):
        def flush(self):
            flushed.append(self.getvalue())
            super().flush()

    stream = Stream()
    monkeypatch.setattr(sys, "stdout", stream)
    generation_runtime._beat(print, 5, 100, 2.0, 1)
    assert flushed and "capability probe: 5/100 items" in flushed[-1]
