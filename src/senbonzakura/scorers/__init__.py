# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Deterministic scorers for benchmark answers that aren't a letter or a single number.

S1 alias match, S2 span F1 (SQuAD and DROP), S3 ROUGE, S4 chrF. Each is a pure function; each result
records the scorer and its version. `VERSIONS` lists them all, so a result file can say which rules
produced its numbers.
"""
from ._core import FOLD_VERSION, ScoreResult, ScorerError
from .alias import SCORER as S1, VERSION as S1_VERSION, aggregate_alias, score_alias
from .rouge import SCORER as S3, VERSION as S3_VERSION, aggregate_rouge, score_rouge
from .span_f1 import (
    DROP_SCORER,
    DROP_VERSION,
    SPAN_SCORER,
    SPAN_VERSION,
    aggregate_drop,
    aggregate_span,
    drop_gold_variants,
    score_drop,
    score_span,
)

VERSIONS = {S1: S1_VERSION, SPAN_SCORER: SPAN_VERSION, DROP_SCORER: DROP_VERSION, S3: S3_VERSION, "fold": FOLD_VERSION}

__all__ = ["ScoreResult", "ScorerError", "VERSIONS", "aggregate_alias", "aggregate_drop", "aggregate_rouge", "aggregate_span", "drop_gold_variants", "score_alias", "score_drop", "score_rouge", "score_span"]
