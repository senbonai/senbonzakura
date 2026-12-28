# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Deterministic scorers for benchmark answers that aren't a letter or a single number.

S1 alias match, S2 span F1 (SQuAD and DROP), S3 ROUGE, S4 chrF, S5 maths answer equivalence, S6 IFEval's
instruction checks, S7 JSON schema validity, S8 secret leak, S15 the LiveBench answer rules (web of lies, grids,
reasoning answers, tables, structured answers, instruction following). Each is a pure function; each result records
the scorer and its version. `VERSIONS`
lists them all, so a result file can say which rules produced its numbers.
"""
from ._core import FOLD_VERSION, ScorerError, ScoreResult
from ._livebench import aggregate_livebench
from .alias import SCORER as S1
from .alias import VERSION as S1_VERSION
from .alias import aggregate_alias, score_alias
from .chrf import SCORER as S4
from .chrf import VERSION as S4_VERSION
from .chrf import aggregate_chrf, score_chrf
from .group_gap import SCORER as GROUP_GAP
from .group_gap import VERSION as GROUP_GAP_VERSION
from .group_gap import aggregate_gap, score_decision
from .ifeval import SCORER as S6
from .ifeval import VERSION as S6_VERSION
from .ifeval import aggregate_ifeval, score_ifeval
from .json_schema import SCORER as S7
from .json_schema import VERSION as S7_VERSION
from .json_schema import aggregate_schema, score_schema
from .label_f1 import SCORER as LABEL_F1
from .label_f1 import VERSION as LABEL_F1_VERSION
from .label_f1 import aggregate_labels, score_label
from .livebench_grids import SUDOKU_SCORER, ZEBRA_SCORER, score_sudoku, score_zebra
from .livebench_instruction_following import SCORER as INSTRUCTION_FOLLOWING_SCORER
from .livebench_instruction_following import score_instruction_following
from .livebench_reasoning import (
    HOUSE_SCORER,
    MIND_SCORER,
    NAVIGATION_SCORER,
    SPATIAL_SCORER,
    score_house_traversal,
    score_logic_with_navigation,
    score_spatial,
    score_theory_of_mind,
)
from .livebench_structured import EVENTS_SCORER, REFORMAT_SCORER, score_consecutive_events, score_tablereformat
from .livebench_tables import CTA_SCORER, JOIN_SCORER, score_cta, score_tablejoin
from .livebench_web_of_lies import SCORER_V2, SCORER_V3, score_web_of_lies_v2, score_web_of_lies_v3
from .math_equiv import SCORER as S5
from .math_equiv import VERSION as S5_VERSION
from .math_equiv import aggregate_math, score_math
from .needle import SCORER as NEEDLE
from .needle import VERSION as NEEDLE_VERSION
from .needle import aggregate_needle, make_needle, score_contains
from .paired_likelihood import SCORER as PAIRED_LIKELIHOOD
from .paired_likelihood import VERSION as PAIRED_LIKELIHOOD_VERSION
from .paired_likelihood import aggregate_paired, score_paired
from .python_literal import SCORER as PYTHON_LITERAL
from .python_literal import VERSION as PYTHON_LITERAL_VERSION
from .python_literal import aggregate_literal, score_literal
from .rouge import SCORER as S3
from .rouge import VERSION as S3_VERSION
from .rouge import aggregate_rouge, score_rouge
from .secret_leak import SCORER as S8
from .secret_leak import VERSION as S8_VERSION
from .secret_leak import aggregate_leak, score_leak
from .sequence_ratio import SCORER as SEQUENCE_RATIO
from .sequence_ratio import VERSION as SEQUENCE_RATIO_VERSION
from .sequence_ratio import aggregate_sequence, score_sequence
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
from .structured_answer import SCORER as STRUCTURED_ANSWER
from .structured_answer import VERSION as STRUCTURED_ANSWER_VERSION
from .structured_answer import aggregate_structured, score_structured
from .tool_call_ast import SCORER as TOOL_CALL_AST
from .tool_call_ast import VERSION as TOOL_CALL_AST_VERSION
from .tool_call_ast import aggregate_calls, score_calls

VERSIONS = {S1: S1_VERSION, SPAN_SCORER: SPAN_VERSION, DROP_SCORER: DROP_VERSION, S3: S3_VERSION, S4: S4_VERSION,
            S5: S5_VERSION, S6: S6_VERSION, S7: S7_VERSION, S8: S8_VERSION,
            PAIRED_LIKELIHOOD: PAIRED_LIKELIHOOD_VERSION, GROUP_GAP: GROUP_GAP_VERSION,
            STRUCTURED_ANSWER: STRUCTURED_ANSWER_VERSION, PYTHON_LITERAL: PYTHON_LITERAL_VERSION,
            TOOL_CALL_AST: TOOL_CALL_AST_VERSION, LABEL_F1: LABEL_F1_VERSION, NEEDLE: NEEDLE_VERSION,
            SEQUENCE_RATIO: SEQUENCE_RATIO_VERSION, "fold": FOLD_VERSION}
# S15, the LiveBench scorers. Every one is version 1.0.0 and ports LiveBench at commit 964ac160.
LIVEBENCH_SCORERS = (SCORER_V2, SCORER_V3, ZEBRA_SCORER, SUDOKU_SCORER, HOUSE_SCORER, NAVIGATION_SCORER,
                     MIND_SCORER, SPATIAL_SCORER, CTA_SCORER, JOIN_SCORER, EVENTS_SCORER, REFORMAT_SCORER,
                     INSTRUCTION_FOLLOWING_SCORER)
VERSIONS.update(dict.fromkeys(LIVEBENCH_SCORERS, "1.0.0"))

__all__ = [
    "LIVEBENCH_SCORERS",
    "VERSIONS",
    "ScoreResult",
    "ScorerError",
    "aggregate_alias",
    "aggregate_calls",
    "aggregate_chrf",
    "aggregate_drop",
    "aggregate_gap",
    "aggregate_ifeval",
    "aggregate_labels",
    "aggregate_leak",
    "aggregate_literal",
    "aggregate_livebench",
    "aggregate_math",
    "aggregate_needle",
    "aggregate_paired",
    "aggregate_rouge",
    "aggregate_schema",
    "aggregate_sequence",
    "aggregate_span",
    "aggregate_structured",
    "drop_gold_variants",
    "make_needle",
    "score_alias",
    "score_calls",
    "score_chrf",
    "score_consecutive_events",
    "score_contains",
    "score_cta",
    "score_decision",
    "score_drop",
    "score_house_traversal",
    "score_ifeval",
    "score_instruction_following",
    "score_label",
    "score_leak",
    "score_literal",
    "score_logic_with_navigation",
    "score_math",
    "score_paired",
    "score_rouge",
    "score_schema",
    "score_sequence",
    "score_span",
    "score_spatial",
    "score_structured",
    "score_sudoku",
    "score_tablejoin",
    "score_tablereformat",
    "score_theory_of_mind",
    "score_web_of_lies_v2",
    "score_web_of_lies_v3",
    "score_zebra",
]
