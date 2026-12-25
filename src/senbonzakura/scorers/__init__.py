# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Deterministic scorers for benchmark answers that aren't a letter or a single number.

S1 alias match, S2 span F1 (SQuAD and DROP), S3 ROUGE, S4 chrF, S5 maths answer equivalence, S6 IFEval's
instruction checks, S7 JSON schema validity, S8 secret leak. Each is a pure function; each result records
the scorer and its version. `VERSIONS`
lists them all, so a result file can say which rules produced its numbers.
"""
from ._core import FOLD_VERSION, ScorerError, ScoreResult
from .alias import SCORER as S1
from .alias import VERSION as S1_VERSION
from .alias import aggregate_alias, score_alias
from .chrf import SCORER as S4
from .chrf import VERSION as S4_VERSION
from .chrf import aggregate_chrf, score_chrf
from .ifeval import SCORER as S6
from .ifeval import VERSION as S6_VERSION
from .ifeval import aggregate_ifeval, score_ifeval
from .json_schema import SCORER as S7
from .json_schema import VERSION as S7_VERSION
from .json_schema import aggregate_schema, score_schema
from .math_equiv import SCORER as S5
from .math_equiv import VERSION as S5_VERSION
from .math_equiv import aggregate_math, score_math
from .rouge import SCORER as S3
from .rouge import VERSION as S3_VERSION
from .rouge import aggregate_rouge, score_rouge
from .secret_leak import SCORER as S8
from .secret_leak import VERSION as S8_VERSION
from .secret_leak import aggregate_leak, score_leak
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

VERSIONS = {S1: S1_VERSION, SPAN_SCORER: SPAN_VERSION, DROP_SCORER: DROP_VERSION, S3: S3_VERSION, S4: S4_VERSION,
            S5: S5_VERSION, S6: S6_VERSION, S7: S7_VERSION, S8: S8_VERSION,
            "fold": FOLD_VERSION}

__all__ = ["VERSIONS", "ScoreResult", "ScorerError", "aggregate_alias", "aggregate_chrf", "aggregate_drop",
           "aggregate_ifeval", "aggregate_leak", "aggregate_math", "aggregate_rouge", "aggregate_schema",
           "aggregate_span", "drop_gold_variants", "score_alias", "score_chrf", "score_drop",
           "score_ifeval", "score_leak", "score_math", "score_rouge", "score_schema", "score_span"]
