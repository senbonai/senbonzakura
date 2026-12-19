# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Writes the verdicts the workbench's Python frame reader and egress contract give for a fixed set of bodies.

This is the parity fixture for rust/src/cage/ipc.rs and rust/src/cage/egress.rs. Each row is one body:
kind (decode or egress), name, the body as hex, and the Python verdict (ok or refused). The Rust tests read
wire_goldens.tsv and must reach the same verdict for every row. A row whose name starts with divergence-
is one where Python accepts and Rust refuses on purpose; the Rust test lists those names and says why.

Run: python3 -I gen_wire_goldens.py <workbench src folder> > wire_goldens.tsv
The folder is an argument because -I ignores PYTHONPATH. The two modules are loaded by their folders, not
through the package __init__, which imports the compiled engine and so needs a built wheel. Both modules use
only the standard library. Python's own errors other than FrameError or ValueError are not verdicts; they stop
the run, so a crash never becomes a golden row.
"""

import json
import sys
import types
from pathlib import Path

WORKBENCH_SRC = Path(sys.argv[1])
SANDBOX = WORKBENCH_SRC / "senbonzakura_workbench" / "sandbox"
for _name, _folder in (("senbonzakura_workbench", WORKBENCH_SRC / "senbonzakura_workbench"),
                       ("senbonzakura_workbench.sandbox", SANDBOX)):
    _package = types.ModuleType(_name)
    _package.__path__ = [str(_folder)]
    sys.modules[_name] = _package

from senbonzakura_workbench.sandbox import egress, ipc  # noqa: E402


def decode_rows():
    deep_ok = '{"a":' + "[" * 63 + "0" + "]" * 63 + "}"
    deep_over = '{"a":' + "[" * 64 + "0" + "]" * 64 + "}"
    rows = [
        ("plain-object", '{"type":"token","ids":[1,2,3],"ok":true,"none":null,"x":-0.5e3}'),
        ("empty-object", "{}"),
        ("whitespace-around", ' \t\r\n{"a":1} \n'),
        ("repeated-name-last-wins", '{"a":1,"a":"two"}'),
        ("largest-finite-float", '{"a":1.7976931348623157e308}'),
        ("integer-at-digit-limit", '{"n":' + "9" * 4300 + "}"),
        ("integer-one-digit-over", '{"n":' + "9" * 4301 + "}"),
        ("float-overflows", '{"a":1e400}'),
        ("negative-float-overflows", '{"a":-1e400}'),
        ("nan-constant", '{"a":NaN}'),
        ("infinity-constant", '{"a":Infinity}'),
        ("negative-infinity-constant", '{"a":-Infinity}'),
        ("nan-inside-list", '{"a":[1,NaN]}'),
        ("leading-zero", '{"a":01}'),
        ("bare-minus", '{"a":-}'),
        ("point-without-digits", '{"a":1.}'),
        ("exponent-without-digits", '{"a":1e}'),
        ("unknown-escape", '{"a":"\\x41"}'),
        ("short-unicode-escape", '{"a":"\\u12"}'),
        ("control-newline-in-string", '{"a":"x\ny"}'),
        ("unterminated-string", '{"a":"open'),
        ("unicode-escapes-all-read", '{"a":"\\u00e9 \\ud83d\\ude00 \\" \\\\ \\/ \\b \\f \\n \\r \\t"}'),
        ("raw-utf8-text", '{"a":"héllo \U0001F600"}'),
        ("string-at-character-cap", '{"a":"' + "x" * 4096 + '"}'),
        ("string-over-character-cap", '{"a":"' + "x" * 4097 + '"}'),
        ("accented-string-at-character-cap", '{"a":"' + "é" * 4096 + '"}'),
        ("field-name-over-character-cap", '{"' + "k" * 4097 + '":1}'),
        ("field-name-at-character-cap", '{"' + "k" * 4096 + '":1}'),
        ("nesting-at-depth-cap", deep_ok),
        ("nesting-one-over-depth-cap", deep_over),
        ("list-of-numbers", "{\"a\":[" + ",".join(str(i) for i in range(1000)) + "]}"),
        ("empty-body", ""),
        ("top-level-list", "[1]"),
        ("top-level-string", '"text"'),
        ("top-level-number", "3"),
        ("top-level-null", "null"),
        ("truncated-after-colon", '{"a":'),
        ("truncated-after-name", '{"a"'),
        ("truncated-mid-number", '{"a":1'),
        ("trailing-comma-object", '{"a":1,}'),
        ("trailing-comma-list", '{"a":[1,]}'),
        ("missing-colon", '{"a" 1}'),
        ("name-is-a-number", "{1:2}"),
        ("missing-comma-between-fields", '{"a":1 "b":2}'),
        ("unknown-word", '{"a":tru}'),
        ("second-document", '{} {"b":2}'),
        ("byte-order-mark", "\ufeff{}"),
        ("invalid-utf8-byte", b'{"a":"\xff"}'),
        ("divergence-lone-high-surrogate-escape", '{"a":"\\ud800"}'),
        ("divergence-lone-low-surrogate-escape", '{"a":"\\udc00"}'),
    ]
    out = []
    for name, body in rows:
        raw = body if isinstance(body, bytes) else body.encode("utf-8")
        out.append(("decode", name, raw))
    return out


def egress_rows():
    def event(kind="connect", target="example.org:443", count="1", extra=""):
        return (
            '{"type":"egress","kind":' + json.dumps(kind) + ',"target":' + json.dumps(target)
            + ',"count":' + count + extra + "}"
        )

    rows = [
        ("connect-ok", event()),
        ("every-kind-lookup", event(kind="lookup")),
        ("every-kind-spawn", event(kind="spawn")),
        ("every-kind-fork", event(kind="fork")),
        ("every-kind-write", event(kind="write", target="report.txt")),
        ("target-at-character-cap", event(target="t" * 256)),
        ("target-over-character-cap", event(target="t" * 257)),
        ("target-accented-at-cap", event(target="é" * 256)),
        ("count-very-wide", event(count="1" + "0" * 30)),
        ("unknown-kind", event(kind="send")),
        ("kind-not-text", '{"type":"egress","kind":3,"target":"x","count":1}'),
        ("target-not-text", '{"type":"egress","kind":"connect","target":5,"count":1}'),
        ("count-zero", event(count="0")),
        ("count-negative", event(count="-1")),
        ("count-float", event(count="1.0")),
        ("count-exponent", event(count="1e2")),
        ("count-string", event(count='"1"')),
        ("count-true", event(count="true")),
        ("count-null", event(count="null")),
        ("count-list", event(count="[1]")),
        ("extra-field", event(extra=',"pid":2')),
        ("missing-target", '{"type":"egress","kind":"lookup","count":1}'),
        ("repeated-type-last-wins", '{"type":"egress","type":"egress","kind":"lookup","target":"x","count":1}'),
        ("repeated-kind-bad-last", '{"type":"egress","kind":"fork","target":"x","count":1,"kind":"nope"}'),
        ("frame-type-stdout", '{"type":"stdout","count":1}'),
        ("frame-type-number", '{"type":7,"count":1}'),
        ("frame-type-missing", '{"count":1}'),
        ("not-an-object", "[]"),
        ("empty-text", ""),
        ("more-ok", '{"type":"egress_more","count":5}'),
        ("more-count-zero", '{"type":"egress_more","count":0}'),
        ("more-extra-field", '{"type":"egress_more","count":5,"kind":"fork"}'),
        ("more-missing-count", '{"type":"egress_more"}'),
        ("more-count-float", '{"type":"egress_more","count":2.5}'),
        ("nan-count", '{"type":"egress","kind":"connect","target":"x","count":NaN}'),
    ]
    return [("egress", name, text.encode("utf-8")) for name, text in rows]


def python_verdict(kind, body):
    try:
        if kind == "decode":
            ipc.decode(body)
        else:
            egress.validate_egress(json.loads(body.decode("utf-8"), parse_constant=_no_constants))
    except (ipc.FrameError, ValueError):
        return "refused"
    return "ok"


def _no_constants(name):
    raise ValueError(f"{name} is not a finite number")


def main():
    print(f"python {sys.version.split()[0]}", file=sys.stderr)
    for kind, name, body in decode_rows() + egress_rows():
        verdict = python_verdict(kind, body)
        print("\t".join((kind, name, body.hex(), verdict)))


if __name__ == "__main__":
    main()
