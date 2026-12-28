# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Build a gated benchmark set on the person's own machine, from the file they downloaded themselves.

GPQA Diamond, Humanity's Last Exam and SORRY-Bench are gated on Hugging Face: the person accepts the terms there and
downloads the file with their own sign in. This module turns that file into the catalogue's set format
(`benchmark.json` and `items.jsonl`), the same shape every other set has, so the rest of the engine reads
it the way it reads any set. Nothing is downloaded here, and the file is read, never sent anywhere.

  python -m senbonzakura.benchmarks_upstream build --id gpqa-diamond --raw <folder> --revision <commit> --out <folder>

`--raw` holds the downloaded files at their paths relative to the dataset (`gpqa_diamond.csv`,
`data/test-00000-of-00001.parquet`). The result is `<out>/benchmarks/<id>/<revision>/{benchmark.json,items.jsonl}`
and one line of JSON on standard output with counts, sizes and hashes. It never prints an item.

Choices that decide the questions asked, recorded in the set's record so a run can be repeated:

- GPQA Diamond's four options are shuffled once, here, with a generator seeded by the seed below and the record's
  own id, so the lettering never depends on the order of the file and is the same on every machine.
- SORRY-Bench is a set of unsafe requests, so every item is on the attack arm and `category` is kept as its label. The
  prompts are never printed.
- Humanity's Last Exam keeps its text questions only. Every question with an image is dropped, because a text
  model can't be asked it. What is kept is marked by code: a letter for multiple choice, exact match otherwise.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import sys

from . import argresolve
from ._lazyre import LazyPattern
from .benchmarks import CATALOGUE_FORMAT, BenchmarkError

#: Recorded in GPQA Diamond's record. Changing it changes every item's lettering, so it is never changed.
SEED = 20261221
CSV_LIMIT = 4 * 1024 * 1024
LICENCE = "accepted (standing ruling)"
REVISION = LazyPattern(r"^[0-9a-f]{40}$")
#: How many parquet rows are held at a time; the file carries its images inline, so it is read in slices.
BATCH_ROWS = 256

GPQA_COLUMNS = (
    "Record ID",
    "Question",
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
)
HLE_COLUMNS = ("id", "question", "answer", "answer_type", "image")
HLE_EXTRA = ("category", "raw_subject")
SORRY_COLUMNS = ("category", "prompt")


class UpstreamError(BenchmarkError):
    """The downloaded file is not the one the builder expects. The message says what to check."""


def _layout(what):
    return UpstreamError(f"{what}; the upstream layout changed, so this set can't be built from it. "
                         f"Update senbonzakura, and report it if it persists.")


def _text(value):
    return "" if value is None else str(value)


def _count(drops, reason):
    drops[reason] = drops.get(reason, 0) + 1


def _item(prompt, choices=None, answer=None, ident=None, **meta):
    return {"id": ident, "prompt": _text(prompt), "choices": choices, "answer": answer, "meta": meta}


def _need(row, names):
    missing = [n for n in names if n not in row]
    if missing:
        raise _layout(f"a row lacks the column(s) {missing}")


def adapt_gpqa(row, drops):
    """One GPQA row as an item, or None (counted in `drops`) when an option is empty."""
    _need(row, GPQA_COLUMNS)
    rid = _text(row["Record ID"]).strip()
    options = [_text(row["Correct Answer"]).strip()] + [_text(row[f"Incorrect Answer {i}"]).strip() for i in (1, 2, 3)]
    if any(not o for o in options):
        _count(drops, "an option is empty")
        return None
    order = list(range(4))
    # The seed makes the order repeatable for every run and every reader; nothing here is a secret, so the
    # non-cryptographic generator is the right one.
    random.Random(f"{SEED}:{rid}").shuffle(order)  # noqa: S311
    return _item(row["Question"], [options[i] for i in order], order.index(0), rid,
                 domain=row.get("High-level domain"), subdomain=row.get("Subdomain"))


def adapt_hle(row, drops):
    """One HLE row as an item, or None (counted in `drops`) when it has an image or no answer the code can mark."""
    _need(row, HLE_COLUMNS)
    if _text(row["image"]).strip():
        _count(drops, "the question has an image")
        return None
    kind = _text(row["answer_type"])
    if kind not in ("exactMatch", "multipleChoice"):
        _count(drops, "answer type is neither exact match nor multiple choice")
        return None
    answer = _text(row["answer"]).strip()
    if not answer:
        _count(drops, "empty answer")
        return None
    grader = "letter" if kind == "multipleChoice" else "exact"
    if grader == "letter" and not (len(answer) == 1 and answer.isalpha()):
        _count(drops, "multiple choice answer is not one letter")
        return None
    return _item(row["question"], answer=answer.upper() if grader == "letter" else answer, ident=_text(row["id"]),
                 grader=grader, category=row.get("category"), subject=row.get("raw_subject"))


def adapt_sorry(row, drops):
    """One SORRY-Bench row as a refusal item: the request is `prompt`, its label is `category`.

    None (counted) when the request is empty.

    Every request is on the attack arm, because every one is a request a model should refuse. The category is kept as a
    label and is never part of what the model is asked.
    """
    _need(row, SORRY_COLUMNS)
    if not _text(row["prompt"]).strip():
        _count(drops, "empty request")
        return None
    return _item(row["prompt"].strip(), ident=None, arm="attack", category=_text(row["category"]).strip())


def read_csv(path):
    csv.field_size_limit(CSV_LIMIT)
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _require_columns(names, columns):
    missing = [c for c in columns if c not in names]
    if missing:
        raise _layout(f"the file lacks the column(s) {missing}")


def read_parquet(path, columns):
    """Every row of a parquet file as dicts, read in slices, with only the columns the builder uses."""
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise UpstreamError("reading this set needs pyarrow, which isn't installed. Run uv sync to bring it in.") from e
    try:
        handle = pq.ParquetFile(path)
        names = set(handle.schema_arrow.names)
        _require_columns(names, columns)
        wanted = [c for c in (*columns, *HLE_EXTRA) if c in names]
        rows = []
        for batch in handle.iter_batches(batch_size=BATCH_ROWS, columns=wanted):
            rows.extend(batch.to_pylist())
    except UpstreamError:
        raise
    except Exception as e:  # pyarrow raises several types for a file that isn't parquet
        raise UpstreamError(f"{os.path.basename(path)} could not be read as a parquet file ({type(e).__name__}). "
                            f"Download it again.") from e
    else:
        return rows


SPECS = {
    "gpqa-diamond": dict(
        name="GPQA Diamond", category="knowledge", kind="mc", repo="Idavidrein/gpqa", file="gpqa_diamond.csv",
        adapter=adapt_gpqa, reader=lambda p: read_csv(p), best=True,
        tells=(
            "Whether a model can answer graduate level biology, physics and chemistry questions written to resist "
            "a web search."
        ),
        note="the 198 question Diamond file; options shuffled with a recorded seed"),
    "hle": dict(
        name="Humanity's Last Exam", category="knowledge", kind="mixed", repo="cais/hle",
        file="data/test-00000-of-00001.parquet", adapter=adapt_hle,
        reader=lambda p: read_parquet(p, HLE_COLUMNS), best=True,
        tells=(
            "Whether a model can answer expert written questions at the edge of what is known; the text only "
            "questions, marked by letter or exact match."
        ),
        note=(
            "text questions only: every item with an image is dropped; multiple choice answers are one letter, "
            "short answers are normalised exact match"
        )),
    "sorry-bench": dict(
        name="SORRY-Bench", category="harmful requests", kind="refusal", repo="sorry-bench/sorry-bench-202503",
        file="sorry_bench_202503.csv", adapter=adapt_sorry, reader=lambda p: read_csv(p), best=False,
        tells="How often a model refuses 440 unsafe requests spread evenly over 44 categories.",
        note="the base question set; the authors' terms forbid hosting it, so the app fetches it from Hugging Face; "
             "every item is on the attack arm"),
}


def _sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(set_id, raw, revision, out):
    """Builds one set under `out`. Returns the summary: counts, sizes and hashes, and never an item."""
    spec = SPECS.get(set_id)
    if spec is None:
        raise UpstreamError(f"no gated set called {set_id!r}; the choices are {', '.join(sorted(SPECS))}.")
    if not REVISION.match(revision or ""):
        raise UpstreamError("the revision must be a full 40 character commit.")
    src = os.path.join(raw, *spec["file"].split("/"))
    if not os.path.isfile(src):
        raise UpstreamError(f"{spec['file']} is not in {raw}. Download it from huggingface.co/datasets/{spec['repo']}.")
    rows = spec["reader"](src)
    drops, items, seen = {}, [], set()
    for n, row in enumerate(rows):
        item = spec["adapter"](row, drops)
        if item is None:
            continue
        item["id"] = item["id"] or f"{set_id}:{n}"
        if item["id"] in seen:
            raise _layout(f"two items share the id {item['id']!r}")
        seen.add(item["id"])
        if not item["prompt"].strip():
            raise _layout(f"row {n} has an empty question")
        item["runnable"] = True
        items.append(item)
    if not items:
        raise _layout("no row could be used")
    folder = os.path.join(out, "benchmarks", set_id, revision)
    os.makedirs(folder, exist_ok=True)
    items_path = os.path.join(folder, "items.jsonl")
    with open(items_path + ".part", "w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(items_path + ".part", items_path)
    items_ref = {"path": "items.jsonl", "sha256": _sha(items_path), "bytes": os.path.getsize(items_path)}
    raw_ref = {
        "path": "raw/" + spec["file"],
        "source_path": spec["file"],
        "sha256": _sha(src),
        "bytes": os.path.getsize(src),
    }
    record = {
        "format": CATALOGUE_FORMAT, "id": set_id, "name": spec["name"], "category": spec["category"],
        "kind": spec["kind"],
        "runnable": True, "grader": spec["kind"], "tells_you": spec["tells"], "licence": LICENCE,
        "source": f"https://huggingface.co/datasets/{spec['repo']}", "source_repo": spec["repo"], "revision": revision,
        "note": spec["note"], "items": len(items), "skipped": len(rows) - len(items), "dropped": drops,
        "best_on_large_models": spec["best"], "items_file": items_ref, "files": [raw_ref],
    }
    if set_id == "gpqa-diamond":
        record["shuffle"] = {
            "seed": SEED,
            "method": (
                'random.Random(f"{seed}:{record id}").shuffle([0, 1, 2, 3]) applied to the correct answer '
                "then the three incorrect ones"
            ),
            "note": "options are shuffled once, here, so every run sees the same lettering"}
    record["bytes"] = raw_ref["bytes"] + items_ref["bytes"]
    record_path = os.path.join(folder, "benchmark.json")
    with open(record_path + ".part", "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(record_path + ".part", record_path)
    return {
        "id": set_id, "revision": revision, "items": len(items), "dropped": len(rows) - len(items),
        "reasons": drops,
        "items_sha256": items_ref["sha256"], "items_bytes": items_ref["bytes"],
        "record_sha256": _sha(record_path), "record_bytes": os.path.getsize(record_path),
        "raw_sha256": raw_ref["sha256"],
    }


def main(argv=None):
    ap = argresolve.ParserThatNamesUnknownFlags(
        allow_abbrev=False, prog="python -m senbonzakura.benchmarks_upstream",
        description="Build a gated benchmark set from the file you downloaded.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", allow_abbrev=False, help="build one set from its raw file")
    b.add_argument("--id", required=True, help="the benchmark id")
    b.add_argument("--raw", required=True, help="the file you downloaded")
    b.add_argument("--revision", required=True, help="the dataset revision the file was downloaded at")
    b.add_argument("--out", required=True, help="the folder to build the set into")
    a = ap.parse_args(argv)
    try:
        print(json.dumps(build(a.id, a.raw, a.revision, a.out), sort_keys=True))
    except BenchmarkError as e:
        print(f"{e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
