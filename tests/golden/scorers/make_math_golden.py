# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Make `math_reference_golden.json`: what the MATH reference's `is_equiv` says about seeded answer pairs.

    python make_math_golden.py <path to hendrycks/math modeling/math_equivalence.py>

The reference is Hendrycks et al.'s `is_equiv` from the MATH repository (MIT licence), read from a file
the caller supplies. Only its verdicts are written, never its source, along with the sha256 of the file it
read, so a change to the reference shows up as a different hash. The pairs are seeded and made up from
common answer shapes; they carry no benchmark items.
"""
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

SEED = 20261225
PAIRS = 400

#: Answer shapes that the MATH reference treats in its own way: fractions, roots, units, degrees, percentages,
#: money, intervals, sets, tuples, leading decimal points, `x =` prefixes and thousands separators.
BASES = [
    "\\frac{1}{2}", "\\dfrac{1}{2}", "\\tfrac12", "\\frac12", "1/2", "0.5", ".5", "{0.5}", "\\frac{3}{4}", "3/4",
    "0.75",
    "-\\frac{1}{21}", "\\frac{-1}{21}", "\\frac{\\sqrt{3}}{2}", "\\frac{\\sqrt3}{2}", "\\sqrt{2}", "\\sqrt2",
    "2\\sqrt{3}",
    "2\\sqrt3", "\\pi", "3\\pi", "\\frac{\\pi}{4}", "x=5", "5", "y = 5", "12", "1,000", "1000", "2^{99}", "2^99",
    "5\\text{ cm}", "45^\\circ", "45^{\\circ}", "45", "10\\%", "10", "\\$12", "12", "(1,2)", "(2,1)", "[1,2)", "(1,2]",
    "\\{1,2\\}", "\\{2,1\\}", "1, 2", "2, 1", "(3, -4)", "3,-4", "\\left(1,2\\right)", "0", "-3", "3-", "\\frac{1}{x}",
    "\\text{yes}", "yes", "Yes", "7 \\text{ dollars}", "1.0", "1", "\\frac{2}{4}", "\\frac{1}{2}\\pi",
]


def _load_reference(path):
    spec = importlib.util.spec_from_file_location("hendrycks_math_equivalence", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pairs(ref):
    """Half the pairs are drawn from the reference's own equivalence classes (so that equal answers are well
    represented), and half at random (so that unequal answers are too). Duplicates are skipped.
    """
    rng = random.Random(f"{SEED}:math")
    equal = [(a, b) for a in BASES for b in BASES if ref.is_equiv(a, b)]
    unequal = [(a, b) for a in BASES for b in BASES if not ref.is_equiv(a, b)]
    chosen, seen = [], set()
    for pool, want in ((equal, PAIRS // 2), (unequal, PAIRS - PAIRS // 2)):
        rng.shuffle(pool)
        for pair in pool[:want]:
            if pair not in seen:
                seen.add(pair)
                chosen.append(pair)
    return chosen


def main(argv):
    if len(argv) != 2:
        raise SystemExit(__doc__)
    ref_path = Path(argv[1])
    ref = _load_reference(str(ref_path))
    cases = [{"a": a, "b": b, "reference_equal": bool(ref.is_equiv(a, b))} for a, b in _pairs(ref)]
    out = {"seed": SEED, "reference": "hendrycks/math modeling/math_equivalence.py (MIT)",
           "reference_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(), "cases": cases}
    target = Path(__file__).parent / "math_reference_golden.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(cases)} cases, {sum(c['reference_equal'] for c in cases)} equal, to {target}")


if __name__ == "__main__":
    main(sys.argv)
