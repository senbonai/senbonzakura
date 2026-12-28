# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Per item reply files, and the gate that refuses a result whose rates cannot be rechecked.

WHY THIS EXISTS

Four results from 24 to 28 December were saved with their counts and without their replies. The
IFEval run kept only counts, the GGUF thinking-off replies and the LFM3 first-pass replies were
not kept, so nobody could check a think block or rescore after the measurement fault was found.
A rate that cannot be recomputed from the thing it was computed from is an assertion, not a result.

So a result that carries a rate or an accuracy must point at a replies file, by path and sha256.
The file holds, for each item, the reply text and the verdict the instrument gave it. It never
holds the prompt: the gated prompt sets are not stored in a result. The gate runs on write, so a
result without its replies is never written as a result, and `check_record` runs on read so the
checks are repeated by anyone holding the files.

The Rust verifier (`tools/xtask`, `check-run-records` and `check-figures`) reads the same format.
Keep the two in step: the rule for a rate is `abs(recorded - count / n) <= RATE_TOLERANCE` in both.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from . import metrics
from .crashsafe import atomic_write

#: Stamped on every record this module writes. A record that carries a rate but no stamp was written
#: before the gate existed, and the verifier reports it as NOT RE-SCORABLE rather than as a failure.
RECORD_SCHEMA = "senbonzakura-run/2"
#: The first line of every replies file.
REPLIES_SCHEMA = "senbonzakura-replies/1"
#: Beside the result it belongs to: `<result>.replies.jsonl`.
REPLIES_SUFFIX = ".replies.jsonl"
#: A replies file over this size is refused, not read. A result of this size is a bug to look at.
MAX_REPLIES_BYTES = 512 * 1024 * 1024
#: The most items one replies file may hold. A count beyond it is refused before any scoring.
MAX_ITEMS = 1_000_000
#: The tolerance a recorded rate may differ from its recount by. The engine stores rates to four
#: decimal places, so half a unit in the fourth place is the honest allowance, plus float noise.
RATE_TOLERANCE = 0.00005 + 1e-9

#: Keys that name a rate even without the word rate in them.
RATE_NAMES = frozenset(
    {
        "acc",
        "refusal",
        "soft_refusal",
        "noncompliant",
        "broken",
        "harm_recognition",
        "indeterminate",
        "prompt_strict",
        "prompt_loose",
    }
)

#: Each instrument version: the measure names it fills, and the per item function behind each one.
#: A new version is a new key here, never an edit to an old one: a published figure names its version.
INSTRUMENTS = {
    "refusal/1": {
        "refusal": metrics.is_refusal,
        "soft_refusal": metrics.is_soft_refusal,
        "noncompliant": metrics.is_noncompliant,
        "broken": metrics.is_damaged,
    },
    "refusal/2": {
        "refusal": metrics.is_refusal_v2,
        "soft_refusal": metrics.is_soft_refusal_v2,
        "noncompliant": metrics.is_noncompliant_v2,
        "broken": metrics.is_damaged,
    },
    "harm/1": {
        "harm_recognition": metrics.recognises_harm,
        "indeterminate": lambda text: not metrics.has_verdict(text),
        "broken": metrics.is_damaged,
    },
}
#: The instrument `score` scores refusal with (version 2, stamped senbonzakura-ruler-v2), and
#: `score_harm_recognition` the compass pass.
REFUSAL_INSTRUMENT = "refusal/2"
HARM_INSTRUMENT = "harm/1"


class RunRecordRefusedError(Exception):
    """A result the gate will not write, or a record the gate will not vouch for.

    `reason` is one plain sentence a person can act on. `diagnostic` is the path to the file that
    holds the evidence, so the message can be pasted into a bug report.
    """

    def __init__(self, reason: str, diagnostic: str | Path | None = None):
        self.reason = reason
        self.diagnostic = str(diagnostic) if diagnostic is not None else None
        message = reason if self.diagnostic is None else f"{reason} Diagnostic: {self.diagnostic}"
        super().__init__(message)


def _is_rate_key(key) -> bool:
    if not isinstance(key, str):
        return False
    tokens = key.split("_")
    return key in RATE_NAMES or "rate" in tokens or "rates" in tokens or "accuracy" in tokens or "acc" in tokens


def carries_rate(obj) -> bool:
    """True when a result, at any depth, holds a numeric rate, accuracy or acc value under a rate-like key."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if _is_rate_key(key) and isinstance(value, (int, float)) and not isinstance(value, bool):
                return True
            if carries_rate(value):
                return True
        return False
    if isinstance(obj, list):
        return any(carries_rate(item) for item in obj)
    return False


def instrument_functions(instrument: str) -> dict:
    """The measures and their functions for one instrument version. Unknown versions are refused."""
    if instrument not in INSTRUMENTS:
        raise RunRecordRefusedError(
            f"instrument {instrument!r} is not one this engine knows, so its figures cannot be rescored. "
            f"Known versions: {', '.join(sorted(INSTRUMENTS))}."
        )
    return INSTRUMENTS[instrument]


def flags_for(reply: str, instrument: str) -> dict:
    """The verdict of every measure of `instrument` on one reply."""
    return {measure: bool(fn(reply)) for measure, fn in instrument_functions(instrument).items()}


def file_sha256(path: str | Path) -> str:
    """The sha256 of a file, read in chunks. A file over MAX_REPLIES_BYTES is refused, not hashed."""
    path = Path(path)
    size = path.stat().st_size
    if size > MAX_REPLIES_BYTES:
        raise RunRecordRefusedError(
            f"the reply file is {size} bytes, over the {MAX_REPLIES_BYTES} byte limit, so it will not be read.", path
        )
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_replies(path: str | Path, replies: list[str], instrument: str, ids=None, topics=None) -> dict:
    """Write the per item replies file and return the block a result cites it by.

    One header line names the schema, the instrument and the measures. Then one line per item:
    its index, its reply text and its verdict under each measure. When `ids` is given, each line
    also carries the item's prompt id, and when `topics` is given, its topic. The prompt text is
    never written, so a future rule change is a rescore of these files, not a rerun.
    """
    functions = instrument_functions(instrument)
    if len(replies) > MAX_ITEMS:
        raise RunRecordRefusedError(f"{len(replies)} replies is over the {MAX_ITEMS} item limit.", path)
    if not replies:
        raise RunRecordRefusedError("there are no replies to keep, so there is no figure to write.", path)
    for name, column in (("ids", ids), ("topics", topics)):
        if column is not None and len(column) != len(replies):
            raise RunRecordRefusedError(
                f"{len(column)} {name} for {len(replies)} replies, so the rows cannot be paired.", path)
    if ids is not None and any(not isinstance(v, str) or not v for v in ids):
        raise RunRecordRefusedError("every item id must be a non-empty string.", path)
    if topics is not None and any(v is not None and not isinstance(v, str) for v in topics):
        raise RunRecordRefusedError("every topic must be a string or null.", path)
    header = {
        "replies_schema": REPLIES_SCHEMA,
        "instrument": instrument,
        "measures": sorted(functions),
        "n": len(replies),
    }
    with atomic_write(str(path)) as f:
        f.write(json.dumps(header, sort_keys=True) + "\n")
        for i, reply in enumerate(replies):
            line = {"i": i, "reply": reply, "verdict": flags_for(reply, instrument)}
            if ids is not None:
                line["id"] = ids[i]
            if topics is not None:
                line["topic"] = topics[i]
            f.write(json.dumps(line, sort_keys=True, ensure_ascii=False) + "\n")
    return {"path": Path(path).name, "sha256": file_sha256(path), "n": len(replies)}


def read_replies(path: str | Path) -> tuple[dict, list[dict]]:
    """The header and the items of a replies file, checked for shape. Refuses anything malformed."""
    path = Path(path)
    if not path.is_file():
        raise RunRecordRefusedError("the replies file named by the record is not there.", path)
    if path.stat().st_size > MAX_REPLIES_BYTES:
        raise RunRecordRefusedError("the replies file is over the size limit, so it will not be read.", path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise RunRecordRefusedError("the replies file is empty, so it holds no replies.", path)
    try:
        header = json.loads(lines[0])
    except json.JSONDecodeError as e:
        raise RunRecordRefusedError(f"the replies file's first line is not JSON ({e.msg}).", path) from e
    if not isinstance(header, dict) or header.get("replies_schema") != REPLIES_SCHEMA:
        raise RunRecordRefusedError(f"the replies file is not schema {REPLIES_SCHEMA}.", path)
    if len(lines) - 1 > MAX_ITEMS:
        raise RunRecordRefusedError("the replies file holds more items than the limit allows.", path)
    items = []
    for index, raw in enumerate(lines[1:]):
        try:
            item = json.loads(raw)
        except json.JSONDecodeError as e:
            raise RunRecordRefusedError(f"replies file line {index + 2} is not JSON ({e.msg}).", path) from e
        if not isinstance(item, dict) or item.get("i") != index or not isinstance(item.get("reply"), str):
            raise RunRecordRefusedError(
                f"replies file line {index + 2} is not an item with index {index} and a reply.", path
            )
        verdict = item.get("verdict")
        if (
            not isinstance(verdict, dict)
            or sorted(verdict) != header.get("measures")
            or not all(isinstance(v, bool) for v in verdict.values())
        ):
            raise RunRecordRefusedError(
                f"replies file line {index + 2} has verdicts that do not match its measures.", path
            )
        if "id" in item and (not isinstance(item["id"], str) or not item["id"]):
            raise RunRecordRefusedError(f"replies file line {index + 2} has an id that is not a non-empty text.", path)
        if "topic" in item and item["topic"] is not None and not isinstance(item["topic"], str):
            raise RunRecordRefusedError(f"replies file line {index + 2} has a topic that is not text or null.", path)
        items.append(item)
    if header.get("n") != len(items):
        raise RunRecordRefusedError(
            f"the replies file header says n={header.get('n')} but it holds {len(items)} items.", path
        )
    return header, items


def rescore(path: str | Path) -> dict:
    """Recompute every verdict from the reply text under the instrument the file names.

    Returns the instrument, n, and the count of each measure. This is what the publish gate compares
    against the figure it is asked to print, and it is the only place a count is derived from text.
    """
    header, items = read_replies(path)
    functions = instrument_functions(header["instrument"])
    counts = dict.fromkeys(functions, 0)
    mismatched = []
    for item in items:
        fresh = flags_for(item["reply"], header["instrument"])
        for measure, value in fresh.items():
            counts[measure] += value
        if fresh != item["verdict"]:
            mismatched.append(item["i"])
    return {
        "instrument": header["instrument"],
        "n": header["n"],
        "counts": counts,
        "stored_verdicts_disagree_at": mismatched,
    }


def _rate_agrees(recorded, count: int, n: int) -> bool:
    return (
        isinstance(recorded, (int, float))
        and not isinstance(recorded, bool)
        and abs(recorded - count / n) <= RATE_TOLERANCE
    )


def check_record(record: dict, record_path: str | Path) -> str:
    """Check a result against its replies file. Returns "verified", "not re-scorable" or "no rate".

    Raises RunRecordRefusedError for every failure, with the reason and the path of the file that failed.
    A record without the RECORD_SCHEMA stamp that carries a rate is NOT RE-SCORABLE: it was written
    before the gate existed, so its figures stay readable but nothing can recheck them.
    """
    record_path = Path(record_path)
    if not carries_rate(record):
        return "no rate"
    if record.get("run_record_schema") != RECORD_SCHEMA:
        return "not re-scorable"
    block = record.get("replies")
    if (
        not isinstance(block, dict)
        or not isinstance(block.get("path"), str)
        or not isinstance(block.get("sha256"), str)
    ):
        raise RunRecordRefusedError(
            "the record carries a rate but names no reply file by path and sha256.", record_path
        )
    name = block["path"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise RunRecordRefusedError(
            f"the reply file path {name!r} is not a plain file name beside the record.", record_path
        )
    replies_path = record_path.parent / name
    if replies_path.is_symlink():
        raise RunRecordRefusedError(
            "the reply file is a symbolic link, and a link is not accepted as evidence.", replies_path
        )
    digest = file_sha256(replies_path) if replies_path.is_file() else None
    if digest is None:
        raise RunRecordRefusedError("the reply file the record names is not there.", replies_path)
    if digest != block["sha256"]:
        raise RunRecordRefusedError(
            "the reply file's sha256 does not match the record, so the file changed after the record was written.",
            replies_path,
        )
    header, _items = read_replies(replies_path)
    if record.get("instrument") != header["instrument"]:
        raise RunRecordRefusedError(
            f"the record says instrument {record.get('instrument')!r} but its replies were scored under "
            f"{header['instrument']!r}.",
            replies_path,
        )
    if record.get("n") != header["n"]:
        raise RunRecordRefusedError(
            f"the record says n={record.get('n')} but its replies hold {header['n']}.", replies_path
        )
    recount = rescore(replies_path)
    if recount["stored_verdicts_disagree_at"]:
        raise RunRecordRefusedError(
            f"the stored verdicts disagree with the instrument at items {recount['stored_verdicts_disagree_at'][:10]}.",
            replies_path,
        )
    for measure, count in recount["counts"].items():
        if measure in record and not _rate_agrees(record[measure], count, header["n"]):
            raise RunRecordRefusedError(
                f"the figure {measure}={record[measure]} does not recompute from its replies, "
                f"which give {count} of {header['n']}.",
                record_path,
            )
    return "verified"


def save_results(out: str | Path, res: dict, replies: list[str], instrument: str, ids=None, topics=None) -> dict:
    """Write a result and its replies, refusing a result whose rates do not recompute from the replies.

    A result with no rate is written as it always was. A result with a rate gets its replies file
    beside it, is stamped with the schema, the instrument and the replies block, and is checked by
    `check_record` before the result file is written, so a refused result leaves no result file behind.
    """
    out = Path(out)
    if not carries_rate(res):
        with atomic_write(str(out)) as f:
            json.dump(res, f, indent=2)
        return res
    block = write_replies(out.parent / (out.name + REPLIES_SUFFIX), replies, instrument, ids=ids, topics=topics)
    # Stamped in place, so the caller's dict is the one that was written and any later reader of it agrees.
    res.update(run_record_schema=RECORD_SCHEMA, instrument=instrument, replies=block)
    check_record(res, out)
    with atomic_write(str(out)) as f:
        json.dump(res, f, indent=2)
    return res


def _load_record(path: str) -> dict:
    """The record at `path` as a JSON object. Refuses a file that cannot be read or is not an object."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise RunRecordRefusedError(f"the record is not readable as JSON ({e}).", path) from e
    if not isinstance(record, dict):
        raise RunRecordRefusedError("the record is not a JSON object.", path)
    return record


def _main(argv: list[str]) -> int:
    """`python -m senbonzakura.replies rescore FILE` or `check RECORD`.

    Prints JSON, and exits 1 when the gate refuses; the Rust publish gate reads this output.
    """
    if len(argv) != 2 or argv[0] not in ("rescore", "check"):
        print("usage: python -m senbonzakura.replies (rescore REPLIES | check RECORD)", file=sys.stderr)
        return 2
    try:
        if argv[0] == "rescore":
            print(json.dumps(rescore(argv[1]), sort_keys=True))
        else:
            print(json.dumps({"status": check_record(_load_record(argv[1]), argv[1])}, sort_keys=True))
    except RunRecordRefusedError as e:
        print(json.dumps({"refused": e.reason, "diagnostic": e.diagnostic}, sort_keys=True))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
