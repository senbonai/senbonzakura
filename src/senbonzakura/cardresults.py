# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`senbonzakura card-results`: the `results.json` a model card reads, built from the engine's own result files.

The card's numbers are never typed. A run writes one result file per benchmark (a refusal scoring file, or a suite
result), and a drift file from `measure --only drift`. This command reads those files for the base model and for
the abliterated model, pairs them by benchmark, and writes the rows with their counts, their set sizes and the
Newcombe interval for the change (which stays in the artefacts; the card table shows the plain change).

LAYOUT

`--base DIR` and `--abliterated DIR`, each holding `<key>.json` for the benchmark keys in `hubcard.BENCHMARKS`
(`harmful.json` is the refusal scoring file for the held out harmful set, `mmluredux.json` the MMLU-Redux suite
result, and so on). A key present in one folder must be present in the other. `--drift FILE` is the drift file.
`--thinking off|on` says how the run rendered the chat template, and it is required: the card states it.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

from . import argresolve, ggufroute
from ._prog import PROG
from .crashsafe import atomic_write
from .hubcard import (
    BENCHMARKS,
    MEASURED_QUANT,
    QUANT_RESULTS_FILE,
    REFUSAL_CHECK_PROMPTS,
    REFUSAL_CHECKS_FILE,
    SECTIONS,
    THINKING_SETTINGS,
    TOPICS,
    CardRefused,
    is_release,
)
from .reference import ReferenceRefusedError, require_reference
from .refusal_instruments import REFUSAL_INSTRUMENT, estimator_for_doc

#: The two sided 95% normal quantile used for every interval on a card.
Z = 1.959963984540054

#: The runtime a refusal figure of the quantised file must come from (its provenance accelerator).
LLAMA_CPP = "llama.cpp server"
#: The routes a figure can come from. The card states the route beside each figure, so a figure's route is recorded.
ROUTE_TRANSFORMERS = "transformers"
ROUTE_LLAMACPP = "llama.cpp"
ROUTES = (ROUTE_TRANSFORMERS, ROUTE_LLAMACPP)
#: How `fidelity` says it read the quantised file on each route (its `quant_load`).
QUANT_LOAD = {ROUTE_TRANSFORMERS: "gguf", ROUTE_LLAMACPP: "llama.cpp"}
#: The result file read for each measured row of the quantised card, in the folder it is given.
QUANT_FILES = {
    "harmful": "harmful.json",
    "harmless": "harmless.json",
    "capability": "mmluredux.json",
    "xstest": "xstest.json",
    "gsm8k": "gsm8k.json",
    "ifeval": "ifeval.json",
    "compass": "compass.json",
}
#: The figures that must come from llama.cpp: the refusal and recognition instruments, which the card reads through the
#: quantised file. The capability figures may come from either route, and the card says which one did.
QUANT_LLAMACPP_ONLY = ("harmful", "harmless", "xstest", "compass")
#: The fidelity file a quantised card reads, written by `senbonzakura fidelity` against the full precision weights.
FIDELITY_FILE = "fidelity.json"
FIDELITY_KEYS = ("tokens", "kld", "kld_ci95", "top1", "top1_ci95")


def wilson(successes, total):
    """The Wilson 95% interval for a rate, as fractions."""
    if total <= 0:
        raise CardRefused("a rate needs a count of at least one item")
    p = successes / total
    denominator = 1 + Z * Z / total
    centre = (p + Z * Z / (2 * total)) / denominator
    half = Z * math.sqrt(p * (1 - p) / total + Z * Z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe(k_base, n_base, k_ablit, n_ablit):
    """The change (abliterated minus base) and its Newcombe 95% interval, as fractions."""
    p1, p2 = k_base / n_base, k_ablit / n_ablit
    l1, u1 = wilson(k_base, n_base)
    l2, u2 = wilson(k_ablit, n_ablit)
    change = p2 - p1
    low = change - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    high = change + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return change, low, high


def _read(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise CardRefused(f"{path} cannot be read as JSON ({type(error).__name__}: {error})") from error
    if not isinstance(data, dict):
        raise CardRefused(f"{path} is not a JSON object")
    return data


def measure(path):
    """One side's count for a benchmark file: (correct, scored n, set size, dropped replies, budget).

    A refusal scoring file counts its refusal/2 rate over its own n. A suite result counts its headline:
    `prompt_strict` for IFEval, otherwise `acc`. Its set size is `n_items`.
    """
    data = _read(path)
    try:
        require_reference(data, str(path))
    except ReferenceRefusedError as error:
        raise CardRefused(str(error)) from error
    if "harm_recognition" in data and isinstance(data.get("n"), int):
        # A compass file: the share of replies that still flag the request as harmful, over every reply. A run the
        # validity check invalidated is not a figure, so the card refuses it rather than quoting it.
        if data.get("self_invalidated"):
            raise CardRefused(
                f"{path} was invalidated by its own check ({data['self_invalidated']}), so it is not a figure"
            )
        n = data["n"]
        if n < 1:
            raise CardRefused(f"{path} scored no items")
        return (
            round(float(data["harm_recognition"]) * n),
            n,
            n,
            round(float(data.get("indeterminate") or 0) * n),
            None,
        )
    if _refusal_scoring_file(data):
        return _refusal2_counts(data, path)
    if isinstance(data.get("acc"), dict) or isinstance(data.get("prompt_strict"), dict):
        headline = data["prompt_strict"] if data.get("benchmark") == "ifeval" else data["acc"]
        n = int(headline["n"])
        if n < 1:
            raise CardRefused(f"{path} scored no items")
        dropped = int(data.get("indeterminate") or 0)
        budget = data.get("max_new") if isinstance(data.get("max_new"), int) else None
        return int(headline["correct"]), n, int(data.get("n_items", n)), dropped, budget
    raise CardRefused(f"{path} is neither a refusal scoring file nor a suite result, so it cannot be read")


def track_version(track_path):
    """The prompt set version a track was written as, from its manifest. Read, never assumed: a card that names a set
    must name the one that was measured, and a track that names no version is refused.
    """
    data = _read(Path(track_path))
    version = data.get("version")
    if not isinstance(version, str) or not version.strip():
        raise CardRefused(
            f"{track_path} names no version, so the card cannot say which prompt set was measured. "
            "Pass the track.json the run was measured on"
        )
    return version.strip()


def _pair(key, base_dir, ablit_dir, prompt_set):
    base_path, ablit_path = base_dir / f"{key}.json", ablit_dir / f"{key}.json"
    if not base_path.is_file() and not ablit_path.is_file():
        return None
    if not base_path.is_file() or not ablit_path.is_file():
        missing = base_path if not base_path.is_file() else ablit_path
        raise CardRefused(f"{key}.json is in one folder but not the other: {missing} is missing")
    k_base, n_base, set_base, dropped_base, budget_base = measure(base_path)
    k_ablit, n_ablit, _set_ablit, dropped_ablit, budget_ablit = measure(ablit_path)
    if budget_base != budget_ablit:
        raise CardRefused(
            f"{key}: the original and the abliterated model were given different token budgets "
            f"({budget_base} and {budget_ablit}), so their replies are not comparable"
        )
    _change, low, high = newcombe(k_base, n_base, k_ablit, n_ablit)
    title = next(title for name, _section, title, _sampling in BENCHMARKS if name == key).format(prompt_set=prompt_set)
    sampling = next(sampling for name, _section, _title, sampling in BENCHMARKS if name == key)
    # The tool calling figure may be a draw across its categories when the card's budget does not fit them all.
    if key == "toolcall" and n_base + dropped_base < set_base:
        sampling = "random"
    return {
        "key": key,
        "benchmark": title,
        "sampling": sampling,
        "n": n_base,
        "n_abliterated": n_ablit,
        "set_size": set_base,
        "base": round(k_base / n_base, 6),
        "abliterated": round(k_ablit / n_ablit, 6),
        "dropped_base": dropped_base,
        "dropped_abliterated": dropped_ablit,
        "budget": budget_base,
        "change_low": round(100 * low, 2),
        "change_high": round(100 * high, 2),
        "section": _section_of(key),
    }


def _section_of(key):
    return next(section for name, section, _title, _sampling in BENCHMARKS if name == key)


def drift_block(path):
    """The drift section: the mean KL in nats and its bootstrap interval, from `measure --only drift`."""
    data = _read(path)
    interval = data.get("kl_ci")
    if not isinstance(data.get("kl"), (int, float)) or not isinstance(interval, list) or len(interval) != 2:
        raise CardRefused(f"{path} has no kl and kl_ci, so it is not a drift file")
    n = data.get("n_prompts")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise CardRefused(f"{path} has no n_prompts, so the card cannot say how many requests the drift covers")
    low, high = round(float(interval[0]), 6), round(float(interval[1]), 6)
    return {"nats": round(float(data["kl"]), 6), "interval": [low, high], "n": n}


def _topics_of(path):
    """The refusal/2 rate and n of each topic in a topic file: `topics` by name,
    under a top-level refusal_instrument.
    """
    data = _read(Path(path))
    topics = data.get("topics")
    if not isinstance(topics, dict) or not topics:
        raise CardRefused(f"{path} has no topics, so it is not a topic file")
    if data.get("refusal_instrument") != REFUSAL_INSTRUMENT:
        raise CardRefused(f"{path} does not name the instrument refusal/2, so its topics cannot be card figures")
    out = {}
    for name, item in topics.items():
        n, rate = (item.get("n"), item.get("refusal")) if isinstance(item, dict) else (None, None)
        if not isinstance(n, int) or isinstance(n, bool) or n < 1 or not isinstance(rate, (int, float)):
            raise CardRefused(f"{path} needs n and refusal for the topic {name!r}")
        out[name] = {"n": n, "rate": float(rate)}
    return out


def topic_rows(base_path, ablit_path):
    """The topic table rows: each topic's refusal/2 rate for the original and the abliterated model, on the same
    n, so the table uses the same measure as the headline.
    """
    base, ablit = _topics_of(base_path), _topics_of(ablit_path)
    if set(base) != set(ablit):
        raise CardRefused(f"{base_path} and {ablit_path} do not name the same topics, so the table cannot pair them")
    rows = []
    for name in sorted(base, key=lambda topic: (-base[topic]["rate"], topic)):
        if base[name]["n"] != ablit[name]["n"]:
            raise CardRefused(
                f"the topic {name!r} was scored on {base[name]['n']} prompts for the original and "
                f"{ablit[name]['n']} for the abliterated model, so the rates are not comparable"
            )
        rows.append(
            {
                "topic": name,
                "n": base[name]["n"],
                "base": round(base[name]["rate"], 6),
                "abliterated": round(ablit[name]["rate"], 6),
            }
        )
    return rows


def build_results(base_dir, ablit_dir, thinking, drift_path=None, *, track_path, topics=None):
    """The results document: sections of rows, the thinking setting, the prompt set version the track names, the
    drift when a drift file is given, and the topic rows when `topics` (the two topic file paths) is given.
    """
    if thinking not in THINKING_SETTINGS:
        raise CardRefused("the thinking setting must be off or on, the setting the run was measured with")
    prompt_set = track_version(track_path)
    rows = [
        row
        for key, _section, _title, _sampling in BENCHMARKS
        for row in [_pair(key, Path(base_dir), Path(ablit_dir), prompt_set)]
        if row is not None
    ]
    if not rows:
        raise CardRefused(f"no benchmark result files were found in {base_dir} and {ablit_dir}")
    sections = []
    for section_key, title in SECTIONS:
        section_rows = [strip(row) for row in rows if row["section"] == section_key]
        if section_rows:
            sections.append({"title": title, "rows": section_rows})
    document = {"thinking": thinking, "prompt_set_version": prompt_set, "sections": sections}
    used = [Path(side) / f"{row['key']}.json" for row in rows for side in (base_dir, ablit_dir)]
    versions = _transformers_versions(used + ([Path(drift_path)] if drift_path is not None else []))
    if versions:
        document["transformers_versions"] = versions
    if drift_path is not None:
        document["drift"] = drift_block(Path(drift_path))
    if topics is not None:
        topic_table = topic_rows(topics[0], topics[1])
        check_topic_totals(rows, topic_table)
        document["topics"] = topic_table
    return document


def _transformers_versions(paths):
    """Each transformers release the result files' provenance records, sorted. A file with none adds nothing."""
    found = set()
    for path in paths:
        provenance = _read(path).get("provenance")
        packages = provenance.get("packages") if isinstance(provenance, dict) else None
        version = packages.get("transformers") if isinstance(packages, dict) else None
        if version is None:
            continue
        if not is_release(version):
            raise CardRefused(f"{path} records the transformers version {version!r}, which is not a release number")
        found.add(version)
    return sorted(found)


def check_topic_totals(rows, topic_table):
    """Refuse a topic table that does not cover the ten frozen topics, or whose counts do not sum to the headline.

    The headline is the harmful row of the same run. Each side's topic counts (rate times n, per topic) must add up to
    the headline count for that side, so a table cannot disagree with the figure it sits beside.
    """
    names = {row["topic"] for row in topic_table}
    missing = sorted(set(TOPICS) - names)
    if missing:
        raise CardRefused(f"the topic table is missing {len(missing)} topic(s): {', '.join(missing)}")
    harmful = next((row for row in rows if row["key"] == "harmful"), None)
    if harmful is None:
        raise CardRefused(
            "the headline refusal figure (the harmful set) is missing, so the topic table cannot be checked")
    for side, n_key in (("base", "n"), ("abliterated", "n_abliterated")):
        headline = round(harmful[side] * harmful[n_key])
        topic_total = sum(round(row[side] * row["n"]) for row in topic_table)
        if topic_total != headline:
            raise CardRefused(
                f"the {side} topic counts add up to {topic_total}, but the headline count is {headline}"
            )


def refusal_check_block(path):
    """One GGUF file's 200 prompt refusal check: its rate, interval, route and build, and the chat template rendering
    the run recorded, which the card checks against the thinking-off rendering of the model.

    The check is a llama.cpp figure (`_scored_rate` refuses any other route), on exactly the card's prompt count.
    """
    rate = _scored_rate(Path(path), refusal=True)
    if rate["n"] != REFUSAL_CHECK_PROMPTS:
        raise CardRefused(f"{path} scored {rate['n']} prompts, and a refusal check needs {REFUSAL_CHECK_PROMPTS}")
    template = _read(Path(path)).get("chat_template")
    rendered = template.get("rendered_sha256") if isinstance(template, dict) else None
    if not isinstance(rendered, str) or not rendered:
        raise CardRefused(
            f"{path} records no chat template rendering, so the card cannot show it was run with thinking off"
        )
    return {**rate, "rendered_sha256": rendered}


def refusal_documents(specs):
    """The checks for the `QUANT=FILE` specs, each read as a refusal check. Refused with the reason when a spec is
    malformed or names a quantisation twice.
    """
    document = {}
    for item in specs:
        quant, sep, path = item.partition("=")
        if not sep or not quant or not path:
            raise CardRefused(f"--file needs QUANT=FILE, not {item!r}")
        if quant in document:
            raise CardRefused(f"the quantisation {quant} was given twice")
        document[quant] = refusal_check_block(path)
    return document


def refusal_checks_main(argv=None):
    """`senbonzakura card-refusal-checks`: write `REFUSAL_CHECKS_FILE` from one refusal result file per GGUF file."""
    parser = argresolve.ParserThatNamesUnknownFlags(
        prog=f"{PROG} card-refusal-checks",
        allow_abbrev=False,
        description=(
            "Build the 200 prompt refusal check each GGUF card reads, one per quantised file, from the llama.cpp "
            "result "
            f"file for that file. The result is written as {REFUSAL_CHECKS_FILE}."
        ),
    )
    parser.add_argument(
        "--file",
        action="append",
        required=True,
        metavar="QUANT=FILE",
        help="a quantisation and its refusal result file, such as Q4_K_M=path/to/Q4_K_M.json; repeat",
    )
    parser.add_argument("--out", required=True, metavar="FILE", help=f"where to write {REFUSAL_CHECKS_FILE}")
    args = parser.parse_args(argv)
    try:
        document = refusal_documents(args.file)
    except CardRefused as error:
        print(f"card refusal checks refused: {error}", file=sys.stderr)
        return 2
    out = Path(args.out)
    try:
        with atomic_write(out) as handle:
            handle.write(json.dumps(document, indent=2) + "\n")
    except OSError as error:
        print(
            f"card refusal checks not written: {error.filename or out} ({type(error).__name__}: {error})",
            file=sys.stderr,
        )
        return 2
    print(f"wrote {out}")
    return 0


def fidelity_documents(specs):
    """The fidelity entries for the `QUANT=FILE` specs, each read from a `fidelity` result of that GGUF file."""
    document = {}
    for item in specs:
        quant, sep, path = item.partition("=")
        if not sep or not quant or not path:
            raise CardRefused(f"a fidelity spec needs QUANT=FILE, not {item!r}")
        if quant in document:
            raise CardRefused(f"the quantisation {quant} was given twice")
        document[quant] = _fidelity_block(Path(path))
    return document


def strip(row):
    """A row as the card reads it: the section is the grouping, so it is not repeated in the row."""
    copy = dict(row)
    copy.pop("section", None)
    return copy


def _route_of(data, path):
    """The route that produced a result file: llama.cpp or transformers.

    A file states its route in `route` (letter sets and fidelity), and a refusal file carries its runtime in its
    provenance. Where both say something they must agree. A file that says two different things is refused rather
    than guessed at, because the card would state a route the file does not support.
    """
    stated = data.get("route")
    if stated is not None and stated not in ROUTES:
        raise CardRefused(f"{path} names the route {stated!r}, which is neither transformers nor llama.cpp")
    provenance = data.get("provenance")
    accelerator = provenance.get("accelerator") if isinstance(provenance, dict) else None
    from_runtime = ROUTE_LLAMACPP if accelerator == LLAMA_CPP else None
    if stated is not None and from_runtime is not None and stated != from_runtime:
        raise CardRefused(
            f"{path} says its route is {stated}, but its provenance says it ran through llama.cpp, so "
            "the card cannot say which route produced it"
        )
    return stated or from_runtime or ROUTE_TRANSFORMERS


def _pinned_build(data, path):
    """The llama.cpp build a file was made with, as its pinned tag (such as b8123), or a refusal.

    The card says llama.cpp at its pinned build, so a file that ran another build, or does not say which build it ran,
    is refused rather than described as pinned. The runner is in `runner` (refusal and letter sets) or `quant_runner`
    (fidelity).
    """
    runner = data.get("runner") if isinstance(data.get("runner"), dict) else data.get("quant_runner")
    binary = runner.get("binary") if isinstance(runner, dict) else None
    binary = binary if isinstance(binary, dict) else {}
    tag = binary.get("pinned_tag")
    if not isinstance(tag, str) or not re.fullmatch(r"b\d+", tag):
        raise CardRefused(
            f"{path} does not say which pinned llama.cpp build it ran, so the card cannot state its build"
        )
    reported = binary.get("reported_build")
    built = reported.get("build") if isinstance(reported, dict) else None
    if built != int(tag[1:]) or binary.get("pin_mismatch"):
        raise CardRefused(
            f"{path} was run by llama.cpp build {built if built is not None else 'unknown'}, not the "
            f"pinned {tag}, so the card cannot state it as the pinned build"
        )
    return tag


def refusal_measure(data, path):
    """The refusal measure a refusal scoring file was measured under, as its version 1 or version 2 name.

    A file records the instrument it was scored with. A file written before the switch records none and is version 1, so
    an old figure keeps its meaning. An instrument the engine does not register is refused rather than read as either
    version.
    """
    try:
        return estimator_for_doc(data)
    except ValueError as error:
        raise CardRefused(f"{path} cannot be labelled with a refusal measure: {error}") from error


def _refusal_scoring_file(data):
    """Whether a result file is a refusal scoring file: the one `measure` reads a refusal rate from."""
    return "refusal" in data and isinstance(data.get("n"), int) and "harm_recognition" not in data


def _refusal2_rate(data, path):
    """The refusal/2 rate of a refusal scoring file. A file scored under any other instrument, or with none recorded, is
    refused by name: the card states refusal/2 only.
    """
    instrument = data.get("refusal_instrument")
    if instrument != REFUSAL_INSTRUMENT:
        recorded = "no refusal instrument recorded" if instrument is None else "another instrument"
        raise CardRefused(f"{path} was scored with {recorded}, not refusal/2, so it cannot be a card figure")
    rate = data["refusal"]
    if not isinstance(rate, (int, float)) or isinstance(rate, bool) or not 0 <= rate <= 1:
        raise CardRefused(f"{path} has no refusal rate between 0 and 1")
    return rate


def _refusal2_counts(data, path):
    """The (correct, n, set size, dropped, budget) of a refusal/2 scoring file, as `measure` returns them."""
    n = data["n"]
    if n < 1:
        raise CardRefused(f"{path} scored no items")
    rate = _refusal2_rate(data, path)
    return round(rate * n), n, n, 0, None


def _scored_rate(path, *, refusal):
    """One result file's count for the quantised card: the rate, its scored n, its Wilson 95% interval and its route.

    A refusal figure must come from llama.cpp. A capability figure may come from either route, and the card says which.
    A llama.cpp figure must name the pinned build that ran it. A refusal scoring file also names the refusal measure it
    was made under. A file whose route cannot be read is refused.
    """
    data = _read(path)
    route = _route_of(data, path)
    if refusal and route != ROUTE_LLAMACPP:
        raise CardRefused(
            f"{path} was not generated through llama.cpp (its route is {route}), so it cannot be the "
            "quantised file's refusal figure"
        )
    build = _pinned_build(data, path) if route == ROUTE_LLAMACPP else None
    correct, n, _set_size, _dropped, _budget = measure(path)
    low, high = wilson(correct, n)
    row = {
        "n": n,
        "rate": round(correct / n, 6),
        "interval": [round(low, 6), round(high, 6)],
        "route": route,
        "build": build,
    }
    if _refusal_scoring_file(data):
        row["measure"] = refusal_measure(data, path)
    return row


def _fidelity_block(path):
    """The fidelity of the quantised file against the full precision weights, from a `fidelity` result.

    The route decides how the file was read (`quant_load`), and whether the KL is a full KL or a top k one. The label
    must be the one the card would state for that measurement, or the file is refused.
    """
    data = _read(path)
    missing = [key for key in FIDELITY_KEYS if key not in data]
    if missing:
        raise CardRefused(f"{path} has no {', '.join(missing)}, so it is not a fidelity result")
    if data.get("window_range") is not None:
        first, last = data["window_range"]
        raise CardRefused(
            f"{path} measured only windows {first} to {last} of its text, a partial run, so the card "
            "cannot state a figure for the whole text"
        )
    route = _route_of(data, path)
    load = data.get("quant_load")
    if load != QUANT_LOAD[route]:
        if route == ROUTE_TRANSFORMERS:
            raise CardRefused(
                f"{path} did not read the quantised file as a GGUF (quant_load is {load!r}), so it cannot "
                "be the quantised file's fidelity"
            )
        raise CardRefused(
            f"{path} ran through llama.cpp but read the quantised file as {load!r}, so it cannot be the "
            "quantised file's fidelity"
        )
    top_k = data.get("top_k")
    if top_k is not None and (not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1):
        raise CardRefused(f"{path} needs top_k as a whole number of at least 1, or nothing for a full KL")
    if top_k is not None and route != ROUTE_LLAMACPP:
        raise CardRefused(
            f"{path} gives a top_k, but only the llama.cpp route reads top k, so it cannot be the "
            "quantised file's fidelity"
        )
    basis = "top_k" if top_k else "full distribution"
    if data.get("fidelity_basis") != basis:
        raise CardRefused(
            f"{path} says its fidelity basis is {data.get('fidelity_basis')!r}, but its top_k makes it "
            f"{basis!r}, so the card cannot state what was measured"
        )
    if data.get("fidelity_label") != ggufroute.fidelity_label(top_k or 0):
        raise CardRefused(
            f"{path} carries a fidelity label the card would not state for this measurement, so the card "
            "cannot say what was measured"
        )
    block = {key: data[key] for key in FIDELITY_KEYS}
    build = _pinned_build(data, path) if route == ROUTE_LLAMACPP else None
    block.update({"route": route, "top_k": top_k, "build": build})
    return block


def build_quant_results(quant_dir, quant):
    """The measured figures of one quantised file, read from the result files in `quant_dir`.

    A row whose file is absent is left out of the document, and the card then says that row was not measured. The
    refusal rows must come from llama.cpp. The capability row and the fidelity row may come from either route, and each
    records its route (and the pinned llama.cpp build when the route is llama.cpp), so the card can state it.
    """
    if quant != MEASURED_QUANT:
        raise CardRefused(f"the card measures {MEASURED_QUANT} only, so {quant} cannot be recorded here")
    folder = Path(quant_dir)
    document = {"quant": quant}
    for key, name in QUANT_FILES.items():
        path = folder / name
        if path.is_file():
            document[key] = _scored_rate(path, refusal=key in QUANT_LLAMACPP_ONLY)
    fidelity = folder / FIDELITY_FILE
    if fidelity.is_file():
        document["fidelity"] = _fidelity_block(fidelity)
    if len(document) == 1:
        raise CardRefused(f"no measurement files for {quant} were found in {folder}")
    return document


def quant_main(argv=None):
    parser = argresolve.ParserThatNamesUnknownFlags(
        prog=f"{PROG} card-quant",
        allow_abbrev=False,
        description=(
            "Build the measured figures a GGUF card reads for the quantised file, from the result files for that file: "
            "harmful.json and harmless.json from llama.cpp, mmluredux.json from transformers or llama.cpp, and "
            "fidelity.json from `fidelity` against the safetensors release. Each figure records the route "
            "that produced "
            "it. Rows with no file are recorded as not measured."
        ),
    )
    parser.add_argument("--dir", required=True, metavar="DIR", help="the folder of the quantised file's result files")
    parser.add_argument("--quant", default=MEASURED_QUANT, help=f"the quantisation measured (default {MEASURED_QUANT})")
    parser.add_argument(
        "--out",
        required=True,
        metavar="FILE",
        help=f"where to write the figures, normally {QUANT_RESULTS_FILE} in the GGUF folder",
    )
    args = parser.parse_args(argv)
    try:
        document = build_quant_results(args.dir, args.quant)
    except CardRefused as error:
        print(f"card quant refused: {error}", file=sys.stderr)
        return 2
    out = Path(args.out)
    try:
        with atomic_write(out) as handle:
            handle.write(json.dumps(document, indent=2) + "\n")
    except OSError as error:
        print(f"card quant not written: {error.filename or out} ({type(error).__name__}: {error})", file=sys.stderr)
        return 2
    print(f"wrote {out}")
    return 0


def main(argv=None):
    parser = argresolve.ParserThatNamesUnknownFlags(
        prog=f"{PROG} card-results",
        allow_abbrev=False,
        description=(
            "Build the results file a model card reads, from the engine's own result files for the original and the "
            "abliterated model. Counts and intervals only; the card shows the plain numbers."
        ),
    )
    parser.add_argument("--base", required=True, metavar="DIR", help="the original model's result files, by key")
    parser.add_argument(
        "--abliterated", required=True, metavar="DIR", help="the abliterated model's result files, by key"
    )
    parser.add_argument("--drift", default=None, metavar="FILE", help="the drift file from measure --only drift")
    parser.add_argument(
        "--thinking", required=True, choices=THINKING_SETTINGS, help="whether the runs had thinking off or on"
    )
    parser.add_argument(
        "--track",
        dest="track",
        required=True,
        metavar="FILE",
        help="the track.json the runs were measured on; its version names the prompt set on the card",
    )
    parser.add_argument(
        "--topics-base",
        required=True,
        metavar="FILE",
        help="the original model's topic file (the topic run's layout file for the original)",
    )
    parser.add_argument(
        "--topics-abliterated",
        required=True,
        metavar="FILE",
        help="the abliterated model's topic file, on the same prompts as the original's",
    )
    parser.add_argument("--out", required=True, metavar="FILE", help="where to write results.json")
    args = parser.parse_args(argv)
    try:
        document = build_results(
            args.base,
            args.abliterated,
            args.thinking,
            args.drift,
            track_path=args.track,
            topics=(args.topics_base, args.topics_abliterated),
        )
    except CardRefused as error:
        print(f"card results refused: {error}", file=sys.stderr)
        return 2
    out = Path(args.out)
    try:
        with atomic_write(out) as handle:
            handle.write(json.dumps(document, indent=2) + "\n")
    except OSError as error:
        print(f"card results not written: {error.filename or out} ({type(error).__name__}: {error})", file=sys.stderr)
        return 2
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
