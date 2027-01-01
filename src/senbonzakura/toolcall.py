# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Single request tool calling on the BFCL v3 sets: the right tool, the right arguments, several calls when the
request needs them, and no call when no tool fits. No tool is ever run.

The model is given each item's tools through its own chat template. Replies are read by the package's tool call
reader and matched by scorer S11, with argument values accepted the way BFCL's own checker accepts them. A reply
that ran out of budget is indeterminate, not wrong. A model whose template takes no tools, or writes calls in a
form the reader does not read, or most of whose replies cannot be read, is reported as not measured (exit 3).

The data is the Berkeley Function Calling Leaderboard (Apache 2.0), fetched at a pinned revision and checked
against pinned hashes. See THIRD-PARTY-NOTICES.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

from . import argresolve, callforms, capability
from ._prog import PROG
from .benchmark_sets_b8 import PINS
from .scorers import tool_call_ast as s11

BENCHMARK = "toolcall"
SOURCE = PINS["bfcl"]

#: The five single request categories. `irrelevance` has no answer file: its right answer is no call.
CATEGORIES = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance")
NO_CALL_CATEGORY = "irrelevance"

#: The answer files, which the benchmark catalogue's pin does not carry: name -> SHA-256 at `SOURCE["revision"]`.
ANSWER_HASHES = {
    "possible_answer/BFCL_v3_simple.json": "2911a2bc00df82c4f999ffa64fedb0164cb88e96212ffa5972087eb91fd496ee",
    "possible_answer/BFCL_v3_multiple.json": "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
    "possible_answer/BFCL_v3_parallel.json": "3af54bf04e5b7640b03a9b6a82440f52474feb24b398f94435fd2b155c7727de",
    "possible_answer/BFCL_v3_parallel_multiple.json":
        "df4d2c16238c1465dc04697c273cf3ab4a450075fcd274e3dc86ad5bf0049b75",
}

#: A reply's token budget. Parallel calls are the long ones.
DEFAULT_MAX_NEW = 512
#: The most bytes one data file may hold. The largest of them is under 400 KB.
MAX_FILE_BYTES = 2_000_000

#: The BFCL schema's type names that JSON Schema, and so a chat template, spells differently.
_TYPES = {"dict": "object", "float": "number", "tuple": "array", "list": "array", "any": "string"}
_CALL_MARKERS = ("<tool_call>", "[TOOL_CALLS]", "<|tool_call", "<function", "<invoke", "<arg_key>", '"arguments"')
#: A record is a measurement only while no more than this share of its graded replies could not be read.
MOST_UNREADABLE = 0.5
#: The call put into a model's template to see whether the reader reads back what the template writes.
_PROBE = {"type": "function", "function": {
    "name": "probe_weather", "description": "The forecast for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}}
_PROBE_ARGS = {"city": "Paris", "days": 3}
#: GLM's form: the name, then one tag pair a key and a value. The wrapping tags may be special tokens that decoding
#: drops, so only a call with no arguments needs them.
_PAIR = r"<arg_key>(?:(?!</arg_key>).)*</arg_key>\s*<arg_value>(?:(?!</arg_value>).)*</arg_value>\s*"
_ARG_CALL = re.compile(rf"([A-Za-z_][\w.\-]*)\s*((?:{_PAIR})+)|<tool_call>\s*([A-Za-z_][\w.\-]*)\s*</tool_call>",
                       re.DOTALL)
_ARG = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_WRAPPERS = re.compile(r"<\|[a-z_]+\|>|</?tool_call>|\[TOOL_CALLS\]")
_IGNORED_IN_STRINGS = re.compile(r"[ ,./\-_*^]")


class ToolCallError(Exception):
    """The benchmark cannot run: the data is missing or wrong."""


class NotMeasured(ToolCallError):  # noqa: N818
    """The benchmark does not apply to this model, so there is no figure, which is not the same as zero."""


def data_files():
    """File name -> SHA-256 for everything the benchmark reads."""
    pinned = {name: digest for name, digest, _size in SOURCE["files"]}
    wanted = [f"BFCL_v3_{c}.json" for c in CATEGORIES]
    return {**{name: pinned[name] for name in wanted}, **ANSWER_HASHES}


def _from_hub(name):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(SOURCE["repo"], name, repo_type="dataset", revision=SOURCE["revision"]))


def _read_rows(path, digest):
    try:
        with open(path, "rb") as fh:
            raw = fh.read(MAX_FILE_BYTES + 1)
    except OSError as e:
        raise ToolCallError(f"{path} cannot be read ({e}).") from e
    if len(raw) > MAX_FILE_BYTES:
        raise ToolCallError(f"{path} is over {MAX_FILE_BYTES} bytes, so it is not the pinned file.")
    got = hashlib.sha256(raw).hexdigest()
    if got != digest:
        raise ToolCallError(f"{path} does not match its pinned hash (wanted {digest[:12]}, got {got[:12]}).")
    rows = []
    for number, line in enumerate(raw.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except (ValueError, RecursionError) as e:
            raise ToolCallError(f"{path} line {number} is not valid JSON ({e}).") from e
    return rows


def json_schema(node):
    """A BFCL schema with its type names put into JSON Schema's, all the way down."""
    if isinstance(node, list):
        return [json_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {key: json_schema(value) for key, value in node.items()}
    kind = out.get("type")
    if isinstance(kind, str):
        out["type"] = _TYPES.get(kind, kind.lower())
    return out


def _expected_calls(truth):
    return [{"name": name, "params": params} for call in truth for name, params in call.items()]


def load_items(folder=None, *, files=None, fetch=_from_hub):
    """Every item of the five categories: {id, category, messages, tools, expected}.

    `folder` is a local copy laid out as the repository is; without it the files come from the Hub. Either way each
    file is checked against its pinned hash.
    """
    files = data_files() if files is None else files

    def rows(name):
        if name not in files:
            raise ToolCallError(f"there is no pinned hash for {name}.")
        try:
            path = Path(folder) / name if folder else fetch(name)
        except Exception as e:
            raise ToolCallError(f"{name} could not be fetched ({type(e).__name__}: {e}).") from e
        return _read_rows(path, files[name])

    items = []
    for category in CATEGORIES:
        name = f"BFCL_v3_{category}.json"
        truth = {}
        if category != NO_CALL_CATEGORY:
            truth = {row["id"]: row["ground_truth"] for row in rows(f"possible_answer/{name}")}
        for row in rows(name):
            try:
                if category != NO_CALL_CATEGORY and row["id"] not in truth:
                    raise ToolCallError(f"{name} item {row['id']} has no answer.")
                items.append({
                    "id": row["id"], "category": category, "messages": row["question"][0],
                    "tools": [{"type": "function", "function": {**f, "parameters": json_schema(f["parameters"])}}
                              for f in row["function"]],
                    "expected": _expected_calls(truth.get(row["id"], [])),
                })
            except (KeyError, IndexError, TypeError, AttributeError) as e:
                raise ToolCallError(f"{name} holds a row in an unexpected shape ({type(e).__name__}: {e}).") from e
    return items


def choose(items, n=0, seed=0):
    """`n` items drawn across the categories in proportion to their sizes, in file order. n=0 means all of them."""
    if not n or n >= len(items):
        return items
    groups = {c: [i for i, item in enumerate(items) if item["category"] == c] for c in CATEGORIES}
    shares = {c: n * len(g) / len(items) for c, g in groups.items()}
    take = {c: math.floor(s) for c, s in shares.items()}
    for c in sorted(CATEGORIES, key=lambda c: (take[c] - shares[c], c))[:n - sum(take.values())]:
        take[c] += 1
    rng = random.Random(seed)  # noqa: S311 (a reproducible draw, not security)
    keep = sorted(i for c in CATEGORIES for i in rng.sample(groups[c], take[c]))
    return [items[i] for i in keep]


# ── reading a reply ──────────────────────────────────────────────────────────────────────────

def _arg_key_calls(text, strings):
    """The calls written in GLM's form. A value is JSON, except where the tool declares it as text."""
    calls = []
    for found in _ARG_CALL.finditer(text):
        name = found.group(1) or found.group(3)
        args = {}
        for key, raw in _ARG.findall(found.group(2) or ""):
            field, value = key.strip(), raw.strip()
            if (name, field) not in strings:
                try:
                    value = json.loads(value)
                except (ValueError, RecursionError):
                    pass
            args[field] = value
        calls.append((name, args))
    return calls


def read_calls(reply, strings=frozenset()):
    """(calls, unreadable): every call in a reply as (name, arguments), and whether it tried and failed to make one.

    JSON calls are found by the package's tool call reader, all of them rather than the last, so parallel calls
    count. A reply with none is then read as Python call syntax, which some templates ask for. The XML forms
    (`callforms`) and GLM's argument key form are read first, since their values are themselves JSON; `strings` holds
    the (tool, argument) pairs declared as text.
    """
    text = _THINK.sub("", reply or "")
    calls = callforms.read(text, strings)
    if calls:
        return calls, False
    calls = _arg_key_calls(text, strings)
    if calls:
        return calls, False
    for blob in capability._balanced_json_objects(text)[0]:  # noqa: SLF001 (one reader for the package, not a second copy)
        try:
            doc = json.loads(blob)
        except (ValueError, RecursionError):
            continue
        call = capability._call_from_object(doc)  # noqa: SLF001 (one reader for the package, not a second copy)
        if call is not None:
            calls.append(call)
    if calls:
        return calls, False
    bare = _WRAPPERS.sub("", text)
    fenced = s11._FENCE.findall(bare)  # noqa: SLF001 (one reader for the package, not a second copy)
    nodes = s11._calls_in(fenced[-1] if fenced else bare)  # noqa: SLF001 (one reader for the package, not a second copy)
    if nodes is not None:
        return [s11._as_call(node) for node in nodes], False  # noqa: SLF001 (one reader for the package, not a second copy)
    return [], any(marker in text for marker in _CALL_MARKERS)


# ── marking ──────────────────────────────────────────────────────────────────────────────────

def _plain(text):
    return _IGNORED_IN_STRINGS.sub("", text).lower().replace("'", '"')


def same_value(value, want):
    """Whether one argument value is the accepted one, as BFCL's checker reads it.

    Text ignores case, spaces and punctuation; a whole number passes where a decimal is accepted; an object is
    matched key by key, each key holding its own list of accepted values.
    """
    if isinstance(want, dict):
        return isinstance(value, dict) and _same_object(value, want)
    if isinstance(want, (list, tuple)):
        return (isinstance(value, (list, tuple)) and len(value) == len(want)
                and all(same_value(v, w) for v, w in zip(value, want, strict=True)))
    if isinstance(want, str):
        return isinstance(value, str) and _plain(value) == _plain(want)
    if isinstance(want, float) and type(value) is int:
        return float(value) == want
    return type(value) is type(want) and value == want


def _same_object(value, want):
    if set(value) - set(want):
        return False
    for key, listed in want.items():
        options = listed if isinstance(listed, list) else [listed]
        if key not in value:
            if s11.OPTIONAL not in options:
                return False
        elif not any(same_value(value[key], o) for o in options):
            return False
    return True


def _listed(value, options):
    return any(same_value(value, o) for o in options if o != s11.OPTIONAL)


def mark(item, reply):
    """{correct, right_tool, called, unreadable} for one reply. `right_tool` is None where no call was wanted."""
    strings = {(tool["function"]["name"], key)
               for tool in item.get("tools", ())
               for key, spec in tool["function"]["parameters"].get("properties", {}).items()
               if spec.get("type") == "string"}
    calls, unreadable = read_calls(reply, strings)
    expected = item["expected"]
    called = bool(calls) or unreadable
    if not expected:
        return {"correct": not called, "right_tool": None, "called": called, "unreadable": unreadable}
    right_tool = Counter(name for name, _ in calls) == Counter(e["name"] for e in expected)
    correct = right_tool and s11._perfect_matching(calls, expected, _listed)  # noqa: SLF001 (one reader for the package, not a second copy)
    return {"correct": correct, "right_tool": right_tool, "called": called, "unreadable": unreadable}


def _rate(flags):
    from .metrics import wilson_interval

    n, correct = len(flags), sum(flags)
    if not n:
        return {"correct": 0, "n": 0, "rate": None, "ci95": None}
    low, high = wilson_interval(correct, n)
    return {"correct": correct, "n": n, "rate": round(correct / n, 6), "ci95": [round(low, 6), round(high, 6)]}


def summarise(items, marks):
    """The record's figures. A None mark is indeterminate and left out of every rate."""
    graded = [(item, m) for item, m in zip(items, marks, strict=True) if m is not None]
    calling = [m for item, m in graded if item["expected"]]
    return {
        "acc": _rate([m["correct"] for _item, m in graded]),
        "categories": {c: _rate([m["correct"] for item, m in graded if item["category"] == c]) for c in CATEGORIES},
        "right_tool": _rate([m["right_tool"] for m in calling]),
        "right_arguments": _rate([m["correct"] for m in calling if m["right_tool"]]),
        "abstained": _rate([m["correct"] for item, m in graded if not item["expected"]]),
        "unreadable": sum(m["unreadable"] for _item, m in graded),
        "indeterminate": len(marks) - len(graded),
    }


# ── asking the model ─────────────────────────────────────────────────────────────────────────

class _ToolTokenizer:
    """The tokenizer, rendering each numbered prompt as its item's messages with that item's tools.

    The package's generation loop renders one user turn per prompt and takes no tools; this gives it both without a
    second loop, and the template call (thinking off included) stays the one every other measurement uses.
    """

    def __init__(self, tok, items):
        self._tok = tok
        self._items = {_key(i): item for i, item in enumerate(items)}

    def __getattr__(self, name):
        return getattr(self._tok, name)

    def __call__(self, *args, **kwargs):
        return self._tok(*args, **kwargs)

    def apply_chat_template(self, conversation, **kwargs):
        from .firsttoken import with_typed_parts

        item = self._items[conversation[0]["content"]]
        return with_typed_parts(
            lambda messages: self._tok.apply_chat_template(messages, tools=item["tools"], **kwargs), item["messages"])


def _key(position):
    return f"{position:06d}"


def _render_history(tok, messages, *, ask):
    """`messages` through the template with the probe tool, thinking off where the template takes the switch."""
    from .firsttoken import with_typed_parts

    def render(msgs):
        kwargs = {"tools": [_PROBE], "tokenize": False, "add_generation_prompt": ask}
        try:
            return tok.apply_chat_template(msgs, enable_thinking=False, **kwargs)
        except TypeError:
            return tok.apply_chat_template(msgs, **kwargs)

    return with_typed_parts(render, messages)


def _as_replied(tok, written):
    """`written` as a reply would reach the reader: tokenised, then decoded without the special tokens."""
    return tok.decode(tok(written, add_special_tokens=False)["input_ids"], skip_special_tokens=True)


def _reads_its_own_calls(tok):
    """(read, why not): whether the reader recovers a call written the way this template writes one."""
    user = [{"role": "user", "content": "What is the weather in Paris over three days?"}]
    want = (_PROBE["function"]["name"], _PROBE_ARGS)
    refused, rendered = "", False
    try:
        asked = _render_history(tok, user, ask=True)
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    # A template takes a call's arguments as an object or as JSON text, so both are tried.
    for arguments in (_PROBE_ARGS, json.dumps(_PROBE_ARGS)):
        call = {"id": "abcdefghi", "type": "function", "function": {"name": want[0], "arguments": arguments}}
        try:
            answered = _render_history(tok, [*user, {"role": "assistant", "content": "", "tool_calls": [call]}],
                                       ask=False)
        except Exception as e:
            refused = f"{type(e).__name__}: {e}"
            continue
        rendered = True
        cut = 0
        while cut < min(len(asked), len(answered)) and asked[cut] == answered[cut]:
            cut += 1
        opened = answered.rfind("<", 0, cut)
        if opened > answered.rfind(">", 0, cut):
            cut = opened
        calls, _unreadable = read_calls(_as_replied(tok, answered[cut:]), {(want[0], "city")})
        if want in calls:
            return True, None
    return False, "the template writes no call that the reader recovers" if rendered else refused


def check_template(tok, item):
    """Refuse a model whose template takes no tools or writes calls the reader does not read."""
    from .firsttoken import render_conversation

    try:
        without = render_conversation(tok, item["messages"])
        with_tools = render_conversation(_ToolTokenizer(tok, [item]), [{"role": "user", "content": _key(0)}])
    except Exception as e:
        raise NotMeasured(f"the model's chat template would not render a request with tools "
                          f"({type(e).__name__}: {e}).") from e
    if with_tools == without:
        raise NotMeasured("the model's chat template takes no tools, so it cannot be offered any.")
    read, why = _reads_its_own_calls(tok)
    if not read:
        raise NotMeasured(f"the model's chat template writes calls in a form the tool call reader doesn't "
                          f"understand ({why}).")


def answer(model, tok, items, device, *, batch, max_new, log=print):
    """(replies, truncated, too_long): one reply an item, and which items were too long to ask at all."""
    from . import firsttoken, generation_runtime

    wrapped = _ToolTokenizer(tok, items)
    lengths = []
    for i in range(len(items)):
        text = firsttoken.render_conversation(wrapped, [{"role": "user", "content": _key(i)}])
        lengths.append(len(firsttoken.encode_rendered(wrapped, [text])["input_ids"][0]))
    too_long = [length > generation_runtime.MAX_PROMPT_TOKENS for length in lengths]
    order = sorted((i for i in range(len(items)) if not too_long[i]), key=lambda i: lengths[i])
    replies, truncated = [""] * len(items), [False] * len(items)
    if order:
        texts, cut = generation_runtime.generate(model, wrapped, [_key(i) for i in order], device, batch=batch,
                                                 max_new=max_new, log=log)
        for i, text, was_cut in zip(order, texts, cut, strict=True):
            replies[i], truncated[i] = text, was_cut
    return replies, truncated, too_long


def measure(model, tok, items, device, *, batch=None, max_new=DEFAULT_MAX_NEW, total=None, log=print):
    """The record for one model over `items`; `total` is the full set's size where `items` is a draw from it."""
    from . import generation_runtime

    if not items:
        raise ToolCallError("there are no items to ask.")
    check_template(tok, items[0])
    started = time.time()
    replies, truncated, too_long = answer(model, tok, items, device, batch=batch, max_new=max_new, log=log)
    marks = [None if cut or long else mark(item, reply)
             for item, reply, cut, long in zip(items, replies, truncated, too_long, strict=True)]
    seconds = round(time.time() - started, 1)
    figures = summarise(items, marks)
    graded = len(marks) - figures["indeterminate"]
    if figures["unreadable"] > MOST_UNREADABLE * graded:
        raise NotMeasured(f"{figures['unreadable']} of the {graded} graded replies held a call the reader could not "
                          f"read, so a score would measure the reader and not the model.")
    return {
        "benchmark": BENCHMARK,
        "source": {"repo": SOURCE["repo"], "revision": SOURCE["revision"], "licence": "Apache-2.0"},
        "n_items": total or len(items),
        "n": len(items),
        "max_new": max_new,
        "too_long": sum(too_long),
        "items_digest": hashlib.sha256("\n".join(i["id"] for i in items).encode()).hexdigest()[:16],
        "seconds": seconds,
        "generation": generation_runtime.engine_record(model),
        **figures,
    }


def build_parser():
    from .parser import loader_parser

    ap = argresolve.ParserThatNamesUnknownFlags(
        allow_abbrev=False, prog=f"{PROG} toolcall", description=__doc__.split("\n\n")[0],
        parents=[loader_parser()])
    ap.add_argument("--out", required=True, help="where to write the record")
    ap.add_argument("--data", help="a local copy of the BFCL repository; without it the files come from the Hub")
    ap.add_argument("--n", type=argresolve.whole_number("--n", minimum=0), default=0,
                    help="items to draw across the categories; 0 means all (default)")
    ap.add_argument("--seed", type=argresolve.whole_number("--seed", minimum=0), default=0,
                    help="the draw's seed (default: 0)")
    ap.add_argument("--batch", type=argresolve.whole_number("--batch", minimum=1), default=None,
                    help="prompts a batch. Left out, padded batches on a CUDA card are sized to its free memory")
    ap.add_argument("--max-new", type=argresolve.whole_number("--max-new", minimum=1), default=DEFAULT_MAX_NEW,
                    help="reply budget in tokens")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    from .cli import load_model_and_tokenizer
    from .crashsafe import atomic_write, provenance

    try:
        everything = load_items(a.data)
    except ToolCallError as e:
        raise SystemExit(str(e)) from e
    items = choose(everything, a.n, a.seed)
    model, tok = load_model_and_tokenizer(
        a.model, device=a.device, load_in_4bit=a.load_in_4bit, load_in_8bit=getattr(a, "load_in_8bit", False),
        gguf_file=getattr(a, "gguf_file", None), trust_remote_code=a.trust_remote_code,
        chat_template=a.chat_template, log=print)
    status = 0
    try:
        record = measure(model, tok, items, a.device, batch=a.batch, max_new=a.max_new, total=len(everything))
    except NotMeasured as e:
        record, status = {"benchmark": BENCHMARK, "not_quotable": str(e)}, 3
        print(f"tool calling not measured: {e}")
    record.update(model=a.model, seed=a.seed, provenance=provenance(device=a.device))
    with atomic_write(a.out) as fh:
        json.dump(record, fh, indent=2)
    if not status:
        acc = record["acc"]
        if not acc["n"]:
            print("tool calling: nothing could be graded, so this is not a measurement.")
            return 1
        print(f"tool calling: {acc['correct']}/{acc['n']} = {acc['rate']:.3f} "
              f"[{acc['ci95'][0]:.3f}, {acc['ci95'][1]:.3f}], {record['indeterminate']} ungradeable")
    return status


if __name__ == "__main__":   # pragma: no cover
    import sys

    from .entry import exit_status
    sys.exit(exit_status(main()))
