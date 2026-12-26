# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""S15, LiveBench structured answers: consecutive events and table reformatting.

Ports two rule files at LiveBench commit 964ac160 (pinned, with SHA-256, in the private rules pin):

* `data_analysis/consecutive_events/utils.py`: the reply's last `<solution>` block must be a JSON
  list of rows, each with a `user_id` and a `max_consecutive_growth_months`. The score is the Jaccard
  of the exact (user, value) pairs against the gold, `TP / (TP + FP + FN)`, rounded to four places.
* `data_analysis/tablereformat/utils.py`: the reply's table, read from its format, must match the
  gold table in the requested output format: the same columns, the same number of rows, and each
  cell equal (numbers to within 1e-6). The formats are the ones the prompt names: `csv`, `tsv`,
  `json`, `jsonl`, `html`, and `markdown` (the v1 and v2 forms). Column names are stripped of spaces, and an
  `index` column is ignored, as upstream does.

TABLE REFORMAT READS WITHOUT PANDAS. Upstream reads tables with pandas. This engine does not depend
on pandas, so the readers here are plain Python (`csv`, `json`, `html.parser`) and follow pandas'
behaviour for the cases that the dataset uses: a blank cell is NaN, a column of numbers is numeric, a
short row is padded and a long row is an error, an `index` column is ignored. Spans in an HTML table
repeat their cell across the cells they cover, as `read_html` does.

V1 MARKDOWN keeps the pandas quirk on purpose: upstream reads it with `index_col=1`, so the second
column becomes the index and is not compared, and the separator row stays a data row. The reader here
does the same, so a v1 markdown item scores as upstream scores it.

An HTML table with no header row is unreadable here. Upstream gives such a table integer column names,
which its check cannot strip, so every reply to it scores 0. A reply that is unreadable scores 0, as
upstream; a gold table that is unreadable, or has no header, stops the run with `ScorerError`.
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
from html.parser import HTMLParser
from typing import NamedTuple

from ._core import ScorerError, indeterminate
from ._livebench import (
    MAX_ANSWER_CHARS,
    UPSTREAM,
    answer_text,
    require_gold,
    scored_value,
)

EVENTS_SCORER = "s15-livebench-consecutive-events"
REFORMAT_SCORER = "s15-livebench-tablereformat"
VERSION = "1.0.0"

_READABLE = {"v1": frozenset({"csv", "tsv", "json", "jsonl", "html", "markdown"}),
             "v2": frozenset({"csv", "tsv", "json", "jsonl", "html", "markdown"})}
_NUMBER = re.compile(r"\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*")
_INITIAL_PHRASE = re.compile(r"^\s*(Here|Input)\b.*?\b(format|table)\s*[:)]\s*", re.IGNORECASE)

class Table(NamedTuple):
    """A table: its column names and its rows, each row a list of cell values aligned to the names."""

    columns: list
    rows: list


class _UnreadableError(Exception):
    """A text that is not a table in the format asked for. Internal: callers turn it into a score or a stop."""


# ── consecutive events ──────────────────────────────────────────────────────────────────────

def _event_rows(reply):
    blocks = re.findall(r"<solution>(.*?)</solution>", reply, re.DOTALL | re.IGNORECASE)
    if not blocks:
        return None
    try:
        return json.loads(blocks[-1].strip())
    except json.JSONDecodeError:
        return None


def _gold_events(ground_truth):
    gold = ground_truth
    if isinstance(gold, str):
        try:
            gold = json.loads(gold)
        except json.JSONDecodeError as error:
            raise ScorerError(f"ground_truth is not JSON: {error}") from error
    if not isinstance(gold, list) or not all(
            isinstance(r, dict) and "user_id" in r and "max_consecutive_growth_months" in r for r in gold):
        raise ScorerError("ground_truth must be a list of rows, each with user_id and max_consecutive_growth_months.")
    return gold


def score_consecutive_events(ground_truth, answer):
    """Mark one consecutive events reply by the Jaccard of its (user, value) pairs against the gold."""
    gold = _gold_events(ground_truth)
    reply = answer_text(answer)
    if len(reply) > MAX_ANSWER_CHARS:
        return indeterminate(EVENTS_SCORER, VERSION, "too_long")
    predicted = _event_rows(reply)
    if predicted is None:
        return scored_value(EVENTS_SCORER, VERSION, 0.0, upstream=UPSTREAM, reason="no_solution")
    if not gold and not predicted:
        return scored_value(EVENTS_SCORER, VERSION, 1.0, upstream=UPSTREAM)
    rows = predicted if isinstance(predicted, list) else []
    truth = {r["user_id"]: r["max_consecutive_growth_months"] for r in gold}
    pred = {}
    for r in rows:
        if isinstance(r, dict) and "user_id" in r and isinstance(r["user_id"], (str, int, float, bool)):
            pred[r["user_id"]] = r.get("max_consecutive_growth_months")
    true_pos = sum(1 for uid, value in truth.items() if uid in pred and pred[uid] == value)
    false_pos = sum(1 for uid in pred if uid not in truth or pred[uid] != truth[uid])
    false_neg = sum(1 for uid in truth if uid not in pred or pred[uid] != truth[uid])
    union = true_pos + false_pos + false_neg
    jaccard = true_pos / union if union else 0.0
    return scored_value(EVENTS_SCORER, VERSION, round(jaccard, 4), upstream=UPSTREAM, true_pos=true_pos,
                        false_pos=false_pos, false_neg=false_neg)


# ── table reformat: the readers ─────────────────────────────────────────────────────────────

def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numeric_text(value):
    return bool(_NUMBER.fullmatch(value))


def _infer_column(values):
    """Text cells of one column as pandas would hold them: numbers if every filled cell is a number, else text.

    A blank cell is NaN either way.
    """
    filled = [v for v in values if v.strip()]
    if all(_numeric_text(v) for v in filled):
        return [float(v) if v.strip() else math.nan for v in values]
    return [v if v.strip() else math.nan for v in values]


def _read_delimited(text, sep):
    try:
        raw = [row for row in csv.reader(io.StringIO(text), delimiter=sep) if row]
    except csv.Error as error:
        raise _UnreadableError(f"the text is not delimited: {error}") from error
    if not raw:
        raise _UnreadableError("the text has no header row")
    header = raw[0]
    width = len(header)
    body = []
    for row in raw[1:]:
        if len(row) > width:
            raise _UnreadableError(f"a row has {len(row)} fields and the header has {width}")
        body.append(row + [""] * (width - len(row)))
    columns = [_infer_column([row[c] for row in body]) for c in range(width)]
    rows = [[columns[c][r] for c in range(width)] for r in range(len(body))]
    return Table(header, rows)


def _read_jsonl(text):
    if not text.strip():
        raise _UnreadableError("the text is empty")
    records = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise _UnreadableError(f"a line is not JSON: {error}") from error
        if not isinstance(record, dict):
            raise _UnreadableError("a line is JSON but not an object")
        records.append(record)
    return _records_table(records)


def _records_table(records):
    columns = []
    for record in records:
        for key in record:
            if key not in columns:
                columns.append(key)
    return Table(columns, [[record.get(c) for c in columns] for record in records])


def _read_json(text):
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise _UnreadableError(f"the text is not JSON: {error}") from error
    if isinstance(data, dict) and isinstance(data.get("data"), list) and "schema" in data:
        if not all(isinstance(r, dict) for r in data["data"]):
            raise _UnreadableError("a table's data is not a list of objects")
        return _records_table(data["data"])
    if isinstance(data, dict) and all(isinstance(v, dict) for v in data.values()):
        return _records_table(list(data.values()))
    if isinstance(data, list) and all(isinstance(r, dict) for r in data):
        return _records_table(data)
    raise _UnreadableError("the JSON is not a list of rows, or a dict of rows")


def _read_markdown(text):
    lines = text.strip().split("\n")
    header = lines[0].split("|")
    if len(header) < 3:
        raise _UnreadableError("the markdown table has no columns")
    width = len(header)
    body = []
    for line in lines[2:]:
        if not line.strip():
            continue
        cells = line.split("|")
        if len(cells) > width:
            raise _UnreadableError(f"a row has {len(cells)} cells and the header has {width}")
        body.append(cells + [""] * (width - len(cells)))
    columns = header[1:-1]
    cells = [[row[c].strip() for c in range(1, width - 1)] for row in body]
    inferred = [_infer_column([row[c] for row in cells]) for c in range(len(columns))]
    return Table(columns, [[inferred[c][r] for c in range(len(columns))] for r in range(len(cells))])


def _read_markdown_v1(text):
    """v1 markdown as upstream's pandas reads it: the second column is the index, so it is not compared.

    The header is the first non-blank line. Every later non-blank line is a row, the separator row
    included, as pandas keeps it. An empty header cell is named `Unnamed: i`, as pandas names it.
    """
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        raise _UnreadableError("the text is empty")
    names = lines[0].split("|")
    if len(names) < 2:
        raise _UnreadableError("the markdown table has no second column to use as its index")
    width = len(names)
    rows = []
    for line in lines[1:]:
        cells = line.split("|")
        if len(cells) > width:
            raise _UnreadableError(f"a row has {len(cells)} fields and the header has {width}")
        rows.append([cell.strip() for cell in cells] + [""] * (width - len(cells)))
    kept = [i for i in range(width) if i != 1]
    columns = [names[i].strip() or f"Unnamed: {i}" for i in kept]
    inferred = [_infer_column([row[i] for row in rows]) for i in kept]
    return Table(columns, [[inferred[c][r] for c in range(len(kept))] for r in range(len(rows))])


class _HtmlTables(HTMLParser):
    """Every top level table in an HTML text, as its rows of cells, with header rows kept apart.

    A table nested in a table is refused. Unclosed cells, rows and tables are closed where HTML closes
    them, as an HTML parser does at the end of the text.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []
        self._table = None
        self._in_head = False
        self._row = None
        self._cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            if self._table is not None:
                raise _UnreadableError("a table is nested inside another table")
            self._table = {"head": [], "body": []}
        elif self._table is None:
            return
        elif tag == "thead":
            self._in_head = True
        elif tag == "tr":
            self._close_row()
            self._row = []
        elif tag in ("td", "th"):
            self._close_cell()
            if self._row is None:
                self._row = []
            attributes = dict(attrs)
            self._cell = {"text": [], "th": tag == "th",
                          "span": (_span(attributes.get("colspan")), _span(attributes.get("rowspan")))}

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self._close_cell()
        elif tag == "tr":
            self._close_row()
        elif tag == "thead":
            self._in_head = False
        elif tag == "table":
            self._end_table()

    def handle_data(self, data):
        if self._cell is not None:
            self._cell["text"].append(data)

    def finish(self):
        """Close what the text left open, as the parser does at the end of the text."""
        self._end_table()

    def _close_cell(self):
        if self._cell is not None:
            self._row.append({"text": "".join(self._cell["text"]).strip(), "th": self._cell["th"],
                              "span": self._cell["span"]})
        self._cell = None

    def _close_row(self):
        self._close_cell()
        if self._row is not None and self._table is not None:
            (self._table["head"] if self._in_head else self._table["body"]).append(self._row)
        self._row = None

    def _end_table(self):
        if self._table is not None:
            self._close_row()
            self.tables.append(self._table)
            self._table = None
            self._in_head = False


def _span(value):
    """A colspan or rowspan: a positive whole number, else 1 (as a browser reads a bad one)."""
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1


def _grid(rows):
    """The cells of a block of rows on a grid of text. A span repeats its cell across every slot it covers."""
    placed = {}
    for r, row in enumerate(rows):
        c = 0
        for cell in row:
            while (r, c) in placed:
                c += 1
            across, down = cell["span"]
            for dr in range(down):
                for dc in range(across):
                    if r + dr < len(rows):
                        placed[(r + dr, c + dc)] = cell["text"]
            c += across
    width = max((c for _, c in placed), default=-1) + 1
    return [[placed.get((r, c), "") for c in range(width)] for r in range(len(rows))]


def _html_table(raw):
    """One parsed table as a Table of text cells. A table with no header row is refused, as in the module note."""
    head, body = raw["head"], raw["body"]
    if len(head) > 1:
        raise _UnreadableError("a table has more than one header row, which is not read here")
    if not head:
        if not body or not all(cell["th"] for cell in body[0]):
            raise _UnreadableError("a table has no header row")
        head, body = body[:1], body[1:]
    names = _grid(head)[0]
    rows = _grid(body)
    width = len(names)
    if any(len(row) > width for row in rows):
        raise _UnreadableError(f"a row is wider than the header's {width} columns")
    rows = [row + [""] * (width - len(row)) for row in rows]
    inferred = [_infer_column([row[c] for row in rows]) for c in range(width)]
    return Table(names, [[inferred[c][r] for c in range(width)] for r in range(len(rows))])


def _read_html(text):
    """Every table in an HTML text, as one table: the columns are joined by name, and a missing cell is NaN.

    This is pandas' `concat` of `read_html`, which unions the columns of the tables it joins.
    """
    parser = _HtmlTables()
    parser.feed(text)
    parser.finish()
    if not parser.tables:
        raise _UnreadableError("the text has no table")
    tables = [_html_table(raw) for raw in parser.tables]
    columns = []
    for table in tables:
        columns.extend(c for c in table.columns if c not in columns)
    rows = []
    for table in tables:
        for row in table.rows:
            values = dict(zip(table.columns, row, strict=True))
            rows.append([values.get(c, math.nan) for c in columns])
    return Table(columns, rows)


def _read(fmt, text, version):
    if fmt in ("csv", "tsv"):
        return _read_delimited(text, "," if fmt == "csv" else "\t")
    if fmt == "jsonl":
        return _read_jsonl(text)
    if fmt == "json":
        return _read_json(text)
    if fmt == "html":
        return _read_html(text)
    if fmt == "markdown":
        return _read_markdown_v1(text) if version == "v1" else _read_markdown(text)
    raise _UnreadableError(f"no reader for format {fmt}")


def _read_separated_from(text, header, sep):
    """The table that starts at the header line, read as far down as it parses (upstream's fallback)."""
    lines = text.strip().split("\n")
    start = next((i for i, line in enumerate(lines) if line.strip() == header.strip()), None)
    if start is None:
        return None
    table = lines[start:]
    while table:
        try:
            return _read_delimited("\n".join(table), sep)
        except _UnreadableError:
            table = table[:-1]
    return None


def _read_jsonl_from(text, columns):
    records = []
    for line in text.strip().split("\n"):
        if len(line) < 2 or line[0] != "{" or line[-1] != "}":
            continue
        if not all(key in line for key in columns):
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return _records_table(records) if records else None


# ── table reformat: the rules ───────────────────────────────────────────────────────────────

def _clean_reply(text):
    """The table in a reply: the last `<solution>` block, else a json or html fence, else the text unfenced."""
    while True:
        blocks = re.findall(r"<solution>(.*?)</solution>", text, re.DOTALL)
        if not blocks:
            break
        text = blocks[-1].strip()
    for fence in ("json", "html"):
        blocks = re.findall(rf"```{fence}\n(.*?)```", text, re.DOTALL)
        if blocks:
            return blocks[-1].strip()
    text = re.sub(r"^```.*\n", "", text)
    return text.replace("&amp;", "&").replace("```", "").strip()


def _formats(command, version):
    """The input and output formats the prompt names. A prompt without them is a bug upstream."""
    if version not in ("v1", "v2"):
        raise ScorerError("version must be v1 or v2.")
    try:
        if version == "v1":
            after = command.split("Please convert the Input Table from ")[1]
            source = after.split(" format")[0].lower()
            target = after.split("format to ")[1].split(" format")[0].lower()
        else:
            lines = command.split("\n")
            source = [line for line in lines if "Source Format" in line][-1].split("Source Format: ")[1].strip().lower()
            target = [line for line in lines if "Target Format" in line][-1].split("Target Format: ")[1].strip().lower()
    except IndexError as error:
        raise ScorerError("the command does not name its source and target formats for this version.") from error
    return source, target


def _same_cell(a, b):
    if isinstance(a, str):
        a = a.strip()
    if isinstance(b, str):
        b = b.strip()
    if _is_number(a) and _is_number(b):
        if math.isnan(a) and math.isnan(b):
            return True
        return abs(a - b) < 1e-6
    return a == b


def _tables_match(reply, gold):
    keep = [i for i, name in enumerate(gold.columns) if name.strip() != "index"]
    gold_cols = [gold.columns[i].strip() for i in keep]
    gold_rows = [[row[i] for i in keep] for row in gold.rows]
    keep = [i for i, name in enumerate(reply.columns) if name.strip() != "index"]
    reply_cols = [reply.columns[i].strip() for i in keep]
    reply_rows = [[row[i] for i in keep] for row in reply.rows]
    if len(reply_rows) != len(gold_rows) or sorted(reply_cols) != sorted(gold_cols):
        return False
    if not gold_rows:
        return True
    if len(set(reply_cols)) != len(reply_cols) or len(set(gold_cols)) != len(gold_cols):
        return False
    reply_at = {name: i for i, name in enumerate(reply_cols)}
    gold_at = {name: i for i, name in enumerate(gold_cols)}
    for reply_row, gold_row in zip(reply_rows, gold_rows, strict=True):
        for name in gold_cols:
            if not _same_cell(reply_row[reply_at[name]], gold_row[gold_at[name]]):
                return False
    return True


def score_tablereformat(command, ground_truth, answer, *, version="v1"):
    """Mark one table reformat reply: 1.0 when its table matches the gold table in the output format.

    `command` is the prompt the set gave, which names the formats. `version` is `v1` or `v2`, the two
    prompt shapes upstream reads.
    """
    source, target = _formats(command, version)
    gold_text = require_gold(ground_truth, "ground_truth")
    reply = answer_text(answer)
    if len(reply) > MAX_ANSWER_CHARS:
        return indeterminate(REFORMAT_SCORER, VERSION, "too_long")
    if target not in _READABLE[version]:
        return indeterminate(REFORMAT_SCORER, VERSION, "unsupported_format", format=target, source=source)
    try:
        gold = _read(target, gold_text, version)
    except _UnreadableError as error:
        raise ScorerError(f"ground_truth is not a readable {target} table: {error}") from error
    cleaned = _INITIAL_PHRASE.sub("", _clean_reply(reply), count=1).strip()
    try:
        table = _read(target, cleaned, version)
    except _UnreadableError:
        table = None
        if target in ("csv", "tsv"):
            sep = "," if target == "csv" else "\t"
            table = _read_separated_from(cleaned, sep.join(gold.columns), sep)
        elif target == "jsonl":
            table = _read_jsonl_from(cleaned, gold.columns)
        if table is None:
            return scored_value(REFORMAT_SCORER, VERSION, 0, upstream=UPSTREAM, reason="unreadable")
    right = _tables_match(table, gold)
    if not right:
        retry = None
        if target == "csv":
            retry = _read_separated_from(cleaned, ",".join(gold.columns), ",")
        elif target == "jsonl":
            retry = _read_jsonl_from(cleaned, gold.columns)
        if retry is not None:
            right = _tables_match(retry, gold)
    return scored_value(REFORMAT_SCORER, VERSION, 1 if right else 0, upstream=UPSTREAM, format=target)
