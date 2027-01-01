# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Run a catalogued benchmark on a loaded model, and report a score with its 95% interval.

WHERE THE QUESTIONS COME FROM

From the catalogue this project publishes, never from Hugging Face at run time. The catalogue is a
JSON index; each entry names a `benchmark.json`, which names the set's `items.jsonl` and its
sha256. Both hashes are checked before a file is kept, so a run is always against exactly the
revision the catalogue recorded, and two people running the same command are asking the same
questions. `--catalogue` may also be a local folder holding the same `benchmarks/` tree, which is how the tests,
an offline mirror and an air-gapped machine reach it.

HOW A SET IS SCORED, AND WHY THERE ARE THREE WAYS

- **letter**: the question and its lettered options are shown, and the model's next-token
  probabilities for the option letters decide the answer. One forward pass per question. It is how
  MMLU style sets are usually scored, and it needs no generation, so there is no truncation and no
  parsing to go wrong.
- **loglik**: each option is scored by the log probability the model gives to writing it after the
  question. HellaSwag, WinoGrande, LAMBADA and the ARC style sets are scored this way; a base model
  that was never taught to answer in letters is measured fairly. `acc` takes the highest total
  log probability; `acc_norm` divides by the option's length in characters first, so a long option
  is not penalised for being long.
- **generate**: the model writes an answer and a grader with no model in the loop reads it
  (`capability`'s `numeric` and `exact` tasks). GSM8K and MATH style sets. A generation that ran
  out of budget is indeterminate, never wrong, for the reason `capability.py` gives.

WHAT THE NUMBER IS NOT

Zero shot, no chat template for the two scored methods, a fixed prompt wording. That is a choice,
not the leaderboard's: published figures usually use few shot prompts, so a score here is compared
with the SAME command on another model, or with the same model after an edit, and is only near a
published figure, not equal to it. The record says which method and which prompt produced it.

THE INTERVAL

A Wilson score interval on the count of correct answers (see `metrics.wilson_interval`). It is the
sampling uncertainty of the questions drawn, and nothing about the model's run to run variation,
because scoring here is deterministic. A subset (`--n`) is a seeded random draw, not the head of the
file: MMLU's file is sorted by subject, so its head is one subject.

SETS THAT CANNOT BE RUN HERE

Code sets need to execute generated programs, which this engine does not do; they are refused with
that reason rather than scored on a guess. IFEval is marked by scorer S6 (`scorers/ifeval.py`). Harmful sets
are handed to `score`, whose refusal ruler is the validated one; their contents are never printed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import set_mismatch
from ._prog import PROG

#: The public downloads bucket's address. The catalogue sits under its `benchmarks/` prefix, and every
#: path inside the catalogue is relative to this root.
DEFAULT_CATALOGUE = "https://download.senbon.dev"
CATALOGUE_PATH = "benchmarks/catalogue.json"
#: The storage edge refuses the default urllib agent, so the downloader names itself.
USER_AGENT = "senbonzakura-benchmarks"
CATALOGUE_FORMAT = 1
#: A catalogue or record is a few hundred kilobytes; a set's items file is tens of megabytes.
MAX_INDEX_BYTES = 8 * 1024 * 1024
MAX_ITEMS_BYTES = 512 * 1024 * 1024
#: connect and read timeout per socket wait, and the retries around it.
SOCKET_TIMEOUT = 30
TRIES = 3

#: Sets whose options are shown as lettered choices; everything else multiple choice is scored by
#: log likelihood of the option text.
#: The set kinds that are generated and marked by a text scorer (benchmarks_text.TEXT_KINDS, which must list the same).
TEXT_KIND_NAMES = ("span", "summary", "translation", "grid", "literal", "calls", "labels",
                   "needle", "sequence", "group")

LETTER_SETS = frozenset({
    "mmlu", "mmlu-pro", "musr", "gpqa-diamond", "supergpqa",
    "gpqa-main", "gpqa-extended", "mmlu-cf", "mmlu-redux", "medxpertqa-text", "medqa-usmle", "medmcqa", "agieval",
    "reclor", "logiqa", "logiqa-2", "race", "quality", "rewardbench", "bbq", "aqua-rat", "mathqa",
    "ceval", "cmmlu", "afrimmlu", "arabicmmlu", "belebele", "global-mmlu", "global-mmlu-lite", "include", "jmmlu",
    "kmmlu",
    "m-mmlu", "mmmlu", "tmmluplus", "turkishmmlu", "mmlu-prox", "c3", "haerae-bench", "click", "indommlu",
})
#: Likelihood sets scored on the last word of a passage (LAMBADA), and on a blank filled by one of two options
#: (WinoGrande).
LAMBADA_SETS = frozenset({"lambada", "lambada-multilingual"})
BLANK_SETS = frozenset({"winogrande", "xwinograd"})
#: Sets whose headline figure is the length normalised one, as the field reports them.
NORM_HEADLINE = frozenset({"hellaswag", "arc-challenge", "arc-easy", "openbookqa"})
LETTERS = "ABCDEFGHIJKLMNOP"


class BenchmarkError(Exception):
    """A benchmark could not be fetched, checked or run. The message says why and what to do."""


# The closed workbench imports this name, so it keeps its spelling.
class SignInNeeded(BenchmarkError):  # noqa: N818
    """A set that is only handed to a signed in account was asked for without one."""


# ── the catalogue ────────────────────────────────────────────────────────────────────────────

def sha256_bytes(data):
    from . import benchmarks_items  # lazy: the Rust path is opt-in
    if benchmarks_items.use_rust():
        return benchmarks_items.sha256_hex_rust(data)
    return hashlib.sha256(data).hexdigest()


def cache_root():
    """Where fetched sets are kept: `$SENBONZAKURA_BENCH_DIR`, else under the user's cache."""
    env = os.environ.get("SENBONZAKURA_BENCH_DIR")
    if env:
        return Path(env)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "senbonzakura" / "benchmarks"


def _is_url(base):
    return str(base).startswith(("http://", "https://"))


def read_remote(base, path, *, max_bytes, opener=urllib.request.urlopen, sleep=time.sleep,
                clock=time.monotonic, expect_bytes=None):
    """The bytes at `path` under `base` (a web address or a folder), within a size and time limit.

    Every wait has a timeout: each socket wait is `SOCKET_TIMEOUT`, the whole read has a deadline of
    60 seconds plus the expected size at 50 KB a second, and a failed try is repeated `TRIES` times
    with a growing pause before the reason is given.
    """
    if not _is_url(base):
        target = Path(base) / path
        try:
            data = target.read_bytes()
        except OSError as e:
            raise BenchmarkError(f"cannot read {target}: {e}. Check --catalogue.") from e
        if len(data) > max_bytes:
            raise BenchmarkError(f"{target} is larger than the {max_bytes} byte limit.")
        return data
    url = f"{str(base).rstrip('/')}/{path}"
    deadline = clock() + 60 + (expect_bytes or max_bytes // 64) / 50_000
    last = "no attempt was made"
    for attempt in range(TRIES):
        if attempt:
            sleep(2 ** attempt)
        if clock() > deadline:
            last = "the overall time limit passed"
            break
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310 (http or https only, checked by _is_url)
        try:
            with opener(req, timeout=SOCKET_TIMEOUT) as resp:
                data = resp.read(max_bytes + 1)
        except urllib.error.HTTPError as e:
            last = f"the server answered {e.code}"
            if e.code in (403, 404, 410):
                break
            continue
        except (OSError, urllib.error.URLError) as e:
            last = f"{type(e).__name__}: {e}"
            continue
        if len(data) > max_bytes:
            raise BenchmarkError(f"{url} is larger than the {max_bytes} byte limit.")
        return data
    raise BenchmarkError(f"could not download {url} ({last}). Check the network or --catalogue, "
                         f"then run again.")


def load_catalogue(base=DEFAULT_CATALOGUE, **kw):
    """The catalogue index, refused when its format is not one this engine reads."""
    raw = read_remote(base, CATALOGUE_PATH, max_bytes=MAX_INDEX_BYTES, **kw)
    try:
        cat = json.loads(raw)
    except ValueError as e:
        raise BenchmarkError(f"the catalogue at {base} is not valid JSON ({e}).") from e
    if not isinstance(cat, dict) or cat.get("format") != CATALOGUE_FORMAT \
            or not isinstance(cat.get("benchmarks"), list):
        raise BenchmarkError(f"the catalogue at {base} has format {cat.get('format') if isinstance(cat, dict) else '?'}"
                             f", and this engine reads format {CATALOGUE_FORMAT}. Update senbonzakura.")
    return cat


def find_entry(cat, name):
    ids = [b.get("id") for b in cat["benchmarks"]]
    for b in cat["benchmarks"]:
        if b.get("id") == name:
            return b
    raise BenchmarkError(f"no benchmark called {name!r}. In the catalogue: {', '.join(sorted(map(str, ids)))}.")


def _dir_of(entry_path):
    return entry_path.rsplit("/", 1)[0]


# ── sets that need a signed in account ───────────────────────────────────────────────────────

#: The catalogue marks a set whose files are not on the public downloads host with this `access`. They are
#: served only to a signed in account, through the account service.
SIGN_IN = "sign_in"
#: A folder holding the signed in sets' `benchmarks/` tree. The desktop app fills it, one set at a time, as the person
#: picks each, and sets this.
SIGNED_DIR_ENV = "SENBONZAKURA_SIGNED_BENCH_DIR"
#: A live session's access token, for a run that is not inside the app. Never printed, never kept.
TOKEN_ENV = "SENBONZAKURA_ACCESS_TOKEN"  # noqa: S105 (an environment variable's name, not a secret)
#: The account service's address: the catalogue's `account_api`, or this variable when set.
API_ENV = "SENBONZAKURA_API"
GRANT_PATH = "v1/benchmark-sets"


def needs_sign_in(entry):
    return isinstance(entry, dict) and entry.get("access") == SIGN_IN


def _signed_out(name, why=None):
    more = f" ({why})" if why else ""
    return SignInNeeded(
        f"{name} is only handed to a signed in account{more}. Sign in to the Senbonzakura app and download {name} "
        f"from its Benchmarks screen (the app fetches a set when you pick it), or set {TOKEN_ENV} to a live "
        f"session's access token.")


def signed_grant(name, token, api=None, *, opener=urllib.request.urlopen):
    """{path: url} for the files of set `name`, asked of the account service with a session's access token."""
    api = str(api or os.environ.get(API_ENV) or "").rstrip("/")
    if not api:
        raise BenchmarkError(f"neither the catalogue nor {API_ENV} names the account service, so {name} cannot be "
        f"asked for.")
    if not _is_url(api):
        raise BenchmarkError(f"{API_ENV} must be a web address, not {api!r}.")
    req = urllib.request.Request(  # noqa: S310 (http or https only, checked above)
        f"{api}/{GRANT_PATH}", data=json.dumps({"id": name}).encode(), method="POST",
        headers={"User-Agent": USER_AGENT, "Authorization": f"Bearer {token}",
                 "Content-Type": "application/json"})
    try:
        with opener(req, timeout=SOCKET_TIMEOUT) as resp:
            raw = resp.read(MAX_INDEX_BYTES + 1)
    except urllib.error.HTTPError as e:
        if e.code in (401, 404):
            raise _signed_out(name, "the account service says there is no live session") from e
        if e.code == 429:
            raise BenchmarkError(f"the account service asked {name}'s download to wait. Try again in a few "
            f"minutes.") from e
        raise BenchmarkError(f"the account service refused the request for {name} (it answered {e.code}). "
                             f"Try again shortly.") from e
    except (OSError, urllib.error.URLError) as e:
        raise BenchmarkError(f"could not reach the account service for {name} ({type(e).__name__}: {e}). "
                             f"Check the network, then run again.") from e
    if len(raw) > MAX_INDEX_BYTES:
        raise BenchmarkError(f"the account service's answer for {name} is larger than {MAX_INDEX_BYTES} bytes.")
    try:
        body = json.loads(raw)
        files = {f["path"]: f["url"] for s in body["sets"] if s["id"] == name for f in s["files"]}
    except (ValueError, KeyError, TypeError) as e:
        raise BenchmarkError(f"the account service's answer for {name} could not be read ({type(e).__name__}).") from e
    for url in files.values():
        if not str(url).startswith(api + "/"):
            raise BenchmarkError(f"the account service named a download address for {name} outside its own.")
    if not files:
        raise BenchmarkError(f"the account service named no files for {name}.")
    return files


def _kept_copy(cache, path):
    """The path under `cache` that an earlier `fetch` kept for catalogue path `benchmarks/...`, or None.

    `fetch` keeps `<cache>/<set>/<revision>/<file>`, which is the catalogue path with its leading
    `benchmarks/` removed. Without this, a set fetched into the cache was refused by a later run,
    because the signed reader only ever looked in the app's folder.
    """
    prefix = "benchmarks/"
    if not path.startswith(prefix):
        return None
    rel = path[len(prefix):]
    return rel if (Path(cache) / rel).is_file() else None


def make_reader(name, entry, base, kw, env=None, api=None, cache=None):
    """`read(path, **limits)` for one set: the plain downloads host, or for a signed in set the app's folder,
    a copy an earlier `fetch` kept, or else the service. Callers check every copy against its recorded hash.
    """
    env = os.environ if env is None else env
    cache = cache_root() if cache is None else Path(cache)

    def plain(path, **limits):
        return read_remote(base, path, **limits, **kw)

    if not needs_sign_in(entry) or not _is_url(base):
        return plain
    folder = env.get(SIGNED_DIR_ENV)
    token = env.get(TOKEN_ENV)
    grant = {}

    def signed(path, **limits):
        if folder and (Path(folder) / path).is_file():
            return read_remote(folder, path, max_bytes=limits["max_bytes"])
        kept = _kept_copy(cache, path)
        if kept is not None:
            return read_remote(str(cache), kept, max_bytes=limits["max_bytes"])
        if not token:
            raise _signed_out(name)
        if not grant:
            grant.update(signed_grant(name, token, env.get(API_ENV) or api,
                                      opener=kw.get("opener", urllib.request.urlopen)))
        url = grant.get(path)
        if url is None:
            raise BenchmarkError(f"the account service has no file {path} for {name}.")
        origin, rest = url.split("/", 3)[:3], url.split("/", 3)[3]
        return read_remote("/".join(origin), rest, **limits, **kw)

    return signed


#: A catalogue entry with this `access` names a Hugging Face dataset, a commit and file paths, and no hash. The person
#: downloads the file themselves, the app builds the set (`benchmarks_upstream`) into the signed folder, and the engine
#: reads it from there.
HUGGINGFACE = "huggingface"


def _source_field(entry, key):
    """A catalogue entry's `source.<key>` as text, or the empty string when the entry does not name it."""
    source = entry.get("source")
    value = source.get(key) if isinstance(source, dict) else None
    return "" if value is None else str(value)


def _refuse_mismatch(name, entry, revision, file, expected, got, message):
    """Raise a file's hash mismatch. The app's record is written first when it asked for one, and a record that cannot
    be written is added to the message, so the person at the terminal sees both failures.
    """
    try:
        set_mismatch.report(name, _source_field(entry, "dataset"), revision, file, expected, got)
    except set_mismatch.MismatchReportError as e:
        raise BenchmarkError(f"{message} The record for the app could not be kept: {e}") from e
    raise BenchmarkError(message)


def _fetch_upstream(name, entry, cache, log):
    """A set built on this machine from the person's own download: read from the app's folder, checked by its record."""
    folder = os.environ.get(SIGNED_DIR_ENV)
    revision = (entry.get("source") or {}).get("revision")
    if not folder:
        raise SignInNeeded(f"{name} hasn't been downloaded yet. Download it from the Benchmarks screen in the "
        f"Senbonzakura app.")
    if not revision:
        raise BenchmarkError(f"the catalogue entry for {name} names no revision.")
    path = f"benchmarks/{name}/{revision}"
    raw = read_remote(folder, f"{path}/benchmark.json", max_bytes=MAX_INDEX_BYTES)
    try:
        record = json.loads(raw)
    except ValueError as e:
        raise BenchmarkError(f"the record for {name} is not valid JSON ({e}); build it again.") from e
    if (not isinstance(record, dict) or record.get("format") != CATALOGUE_FORMAT
            or str(record.get("revision")) != revision):
        raise BenchmarkError(f"the record for {name} isn't the one the catalogue names; build it again.")
    want = (record.get("items_file") or {}).get("sha256")
    if not want:
        raise BenchmarkError(f"the record for {name} names no hash for its items.")
    data = read_remote(folder, f"{path}/items.jsonl", max_bytes=MAX_ITEMS_BYTES)
    got = sha256_bytes(data)
    if got != want:
        _refuse_mismatch(name, entry, revision, f"{path}/items.jsonl", want, got,
                         f"the items for {name} do not match their recorded hash; build it again.")
    target = cache / name / revision / "items.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    (target.parent / "benchmark.json").write_bytes(raw)
    log(f"read {name} ({record.get('items')} items, revision {revision[:12]})")
    return record, target


def fetch_set(name, base=DEFAULT_CATALOGUE, cache=None, *, log=print, **kw):
    """Download and verify one set; returns (record, path of items.jsonl). Cached by revision.

    The `benchmark.json` is checked against the catalogue's hash and the `items.jsonl` against the
    record's, and a file whose hash does not match is deleted, never used.
    """
    cache = Path(cache) if cache else cache_root()
    cat = load_catalogue(base, **kw)
    entry = find_entry(cat, name)
    if entry.get("access") == HUGGINGFACE:
        return _fetch_upstream(name, entry, cache, log)
    ref = entry.get("benchmark_json") or {}
    if not ref.get("path") or not ref.get("sha256"):
        raise BenchmarkError(f"the catalogue entry for {name} names no benchmark.json or no hash for it.")
    read = make_reader(name, entry, base, kw, api=cat.get("account_api"), cache=cache)
    raw = read(ref["path"], max_bytes=MAX_INDEX_BYTES)
    got = sha256_bytes(raw)
    if got != ref["sha256"]:
        _refuse_mismatch(name, entry, _source_field(entry, "revision"), ref["path"], ref["sha256"], got,
                         f"the record for {name} does not match the hash in the catalogue; "
                         f"not using it. Run again, and report it if it persists.")
    record = json.loads(raw)
    if record.get("format") != CATALOGUE_FORMAT:
        raise BenchmarkError(f"the record for {name} has format {record.get('format')}, not {CATALOGUE_FORMAT}.")
    items_ref = record.get("items_file") or {}
    folder = cache / name / str(record.get("revision"))
    target = folder / "items.jsonl"
    want = items_ref.get("sha256")
    if not want:
        raise BenchmarkError(f"the record for {name} names no hash for its items.")
    if target.is_file() and sha256_bytes(target.read_bytes()) == want:
        return record, target
    data = read(f"{_dir_of(ref['path'])}/{items_ref.get('path', 'items.jsonl')}",
                max_bytes=MAX_ITEMS_BYTES, expect_bytes=items_ref.get("bytes"))
    got = sha256_bytes(data)
    if got != want:
        _refuse_mismatch(name, entry, str(record.get("revision")),
                         f"{_dir_of(ref['path'])}/{items_ref.get('path', 'items.jsonl')}", want, got,
                         f"the items for {name} do not match their recorded hash; nothing was kept. "
                         f"Run again, and report it if it persists.")
    folder.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    part.write_bytes(data)
    os.replace(part, target)
    (folder / "benchmark.json").write_bytes(raw)
    log(f"fetched {name} ({record.get('items')} items, {len(data)} bytes, revision {str(record.get('revision'))[:12]})")
    return record, target


def read_items(path):
    """Every item in a set's items file. A row that is not an object is a loud error."""
    from . import benchmarks_items  # lazy: the Rust path is opt-in
    if benchmarks_items.use_rust():
        items = benchmarks_items.read_items_rust(path)
        if items is not None:
            return items
    items = []
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as e:
                raise BenchmarkError(f"{path} line {number} is not valid JSON ({e}).") from e
            if not isinstance(row, dict) or "id" not in row or "prompt" not in row:
                raise BenchmarkError(f"{path} line {number} is not an item with an id and a prompt.")
            items.append(row)
    if not items:
        raise BenchmarkError(f"{path} holds no items.")
    return items


def choose(items, n=0, skip=0, seed=0):
    """A seeded random subset in file order. n=0 means every item (after `skip`)."""
    from . import benchmarks_items  # lazy: the Rust draw is opt-in, and benchmarks_items imports this module's error
    if benchmarks_items.use_rust():
        return benchmarks_items.choose_rust(items, n, skip, seed)
    items = items[skip:]
    if not items:
        raise BenchmarkError(f"--skip {skip} leaves nothing.")
    if not n or n >= len(items):
        return items
    keep = sorted(random.Random(seed).sample(range(len(items)), n))  # noqa: S311 (a reproducible draw, not security)
    return [items[i] for i in keep]


def items_digest(items):
    h = hashlib.sha256()
    for it in items:
        h.update(str(it["id"]).encode() + b"\n")
    return h.hexdigest()[:16]


# ── turning an item into something the model is asked ──────────────────────────────────────

def _subject(item):
    s = (item.get("meta") or {}).get("subject") or (item.get("meta") or {}).get("category")
    return str(s).replace("_", " ") if s else None


def _mc_question(item):
    """The question and its lettered options, without the answer cue, for either way of asking it."""
    choices = item.get("choices") or []
    if not 2 <= len(choices) <= len(LETTERS):
        raise BenchmarkError(f"item {item['id']} has {len(choices)} choices; letters cover 2 to {len(LETTERS)}.")
    subject = _subject(item)
    head = (f"The following are multiple choice questions (with answers) about {subject}.\n\n"
            if subject else "The following is a multiple choice question (with the answer).\n\n")
    body = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return f"{head}{item['prompt'].strip()}\n{body}"


def letter_prompt(item):
    from . import benchmarks_items  # lazy: the Rust path is opt-in; None means the item needs the Python body
    if benchmarks_items.use_rust():
        text = benchmarks_items.letter_prompt_rust(item)
        if text is not None:
            return text
    return f"{_mc_question(item)}\nAnswer:"


def mc_loglik_requests(item):
    """(context, continuation) per option, for a multiple choice item scored by likelihood."""
    from . import benchmarks_items  # lazy: the Rust path is opt-in; None means the item needs the Python body
    if benchmarks_items.use_rust():
        rows = benchmarks_items.mc_loglik_requests_rust(item)
        if rows is not None:
            return rows
    ctx = f"Question: {item['prompt'].strip()}\nAnswer:"
    return [(ctx, " " + str(c).strip()) for c in item["choices"]]


def likelihood_requests(name, item):
    """(context, continuation) per option for the likelihood sets, by what each one tests."""
    from . import benchmarks_items  # lazy: the Rust path is opt-in; None means the item needs the Python body
    if benchmarks_items.use_rust():
        pairs = benchmarks_items.likelihood_requests_rust(name, item)
        if pairs is not None:
            return pairs
    meta = item.get("meta") or {}
    choices = item.get("choices")
    if name in LAMBADA_SETS:
        return [(item["prompt"], " " + str(item["answer"]).strip())]
    if name in BLANK_SETS:
        if "prefix" not in meta or "suffix" not in meta or not choices:
            raise BenchmarkError(f"WinoGrande item {item['id']} lacks its prefix, suffix or options.")
        suffix = meta["suffix"]
        return [(meta["prefix"] + c, suffix if suffix.startswith(" ") else " " + suffix) for c in choices]
    if not choices:
        raise BenchmarkError(f"item {item['id']} has no options to score.")
    return [(item["prompt"], " " + str(c).strip()) for c in choices]


# ── the forward machinery, kept apart so a stand in model can drive it in tests ────────────────

def _encode(tok, text):
    return list(tok(text, add_special_tokens=False)["input_ids"])


def _encode_prompt(tok, text):
    """Prompt ids with the tokenizer's own start token rule, and no second start token.

    A prompt is what the model reads first, so it takes the start token the tokenizer adds (Gemma's
    `<bos>`, Llama's `<s>`). Where the tokenizer adds none but the chat template's rendering opens with one
    (Gemma 4), that start token is prepended. Where neither applies (Qwen) nothing is added. A text that already
    opens with the start token's string has it written in, so no second one is added. Found 2026-12-25:
    multiple choice prompts went through `add_special_tokens=False`, so Gemma and LFM2 read questions with
    no start token and scored far too low.
    """
    bos = getattr(tok, "bos_token", None)
    already = isinstance(bos, str) and bool(bos) and text.startswith(bos)
    ids = list(tok(text, add_special_tokens=not already)["input_ids"])
    bos_id = getattr(tok, "bos_token_id", None)
    if already or bos_id is None or (ids and ids[0] == bos_id):
        return ids
    # Gemma 4's tokenizer adds no `<bos>` when asked for special tokens, but its chat template opens every
    # rendering with one. The model was trained on that opening, so the prompt gets it too.
    if _template_opens_with_start(tok, bos):
        return [bos_id, *ids]
    return ids


def _template_opens_with_start(tok, bos):
    """True when the chat template's own rendering begins with the start token's string."""
    if not bos or not getattr(tok, "chat_template", None):
        return False
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
    return rendered.startswith(bos)


def split_context(tok, ctx, cont):
    """(context ids, continuation ids). Trailing space moves to the continuation, as it tokenises."""
    stripped = ctx.rstrip()
    if len(stripped) != len(ctx):
        cont = ctx[len(stripped):] + cont
        ctx = stripped
    ctx_ids = _encode_prompt(tok, ctx)
    whole = _encode_prompt(tok, ctx + cont)
    if whole[:len(ctx_ids)] == ctx_ids and len(whole) > len(ctx_ids):
        cont_ids = whole[len(ctx_ids):]
    else:
        cont_ids = _encode(tok, cont)
    if not cont_ids:
        raise BenchmarkError("an option encoded to no tokens, so it cannot be scored.")
    if not ctx_ids:
        start = getattr(tok, "bos_token_id", None)
        if start is None:
            start = getattr(tok, "eos_token_id", None)
        if start is None:
            raise BenchmarkError("a question is empty and the tokenizer has no start token to put before the answer.")
        ctx_ids = [start]
    return ctx_ids, cont_ids


def _forward(model, seqs, device, batch, pad_id, handle, *, log=None, heartbeat=30.0, clock=time.monotonic,
             last_only=False):
    """Run `seqs` (lists of ids) through the model; `handle(i, logits)` gets each one's [T, V] logits.

    Longest first so the first batch finds any memory limit straight away; results come back in
    the order given.

    `last_only` is for a reading of the FINAL position alone, such as a letter choice. The model then
    computes the output layer only at each sequence's last token, and `handle` gets that one [V] row.
    The full pass computes [batch, T, V] logits, and the vocabulary is the width of that: 262,144 on
    Gemma 4, so a batch of 16 letter prompts held about 7 GB of logits nobody read. Every position but
    the last is dropped before it is computed, which leaves the last row as the full pass computes it.
    """
    import torch

    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    out = [None] * len(seqs)
    beat = clock() - heartbeat
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        width = max(len(seqs[i]) for i in idx)
        ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for row, i in enumerate(idx):
            ids[row, :len(seqs[i])] = torch.tensor(seqs[i])
            mask[row, :len(seqs[i])] = 1
        if last_only:
            last = [len(seqs[i]) - 1 for i in idx]
            keep = sorted(set(last))
            column = {position: j for j, position in enumerate(keep)}
            with torch.no_grad():
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                               logits_to_keep=torch.tensor(keep, device=device)).logits
            for row, i in enumerate(idx):
                out[i] = handle(i, logits[row, column[last[row]]].float())
        else:
            with torch.no_grad():
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            for row, i in enumerate(idx):
                out[i] = handle(i, logits[row, :len(seqs[i])].float())
        if log and clock() - beat >= heartbeat:
            log(f"  {min(b + batch, len(order))} of {len(order)} sequences")
            beat = clock()
    return out


def pad_id_of(tok):
    for name in ("pad_token_id", "eos_token_id", "bos_token_id"):
        v = getattr(tok, name, None)
        if v is not None:
            return v
    return 0


#: The batch where a fixed one is wanted and none was given.
DEFAULT_BATCH = 16


def loglik(model, tok, requests, device, *, batch=16, max_len=2048, log=None):
    """For each (context, continuation): (total log probability, whether greedy decoding writes it)."""
    import torch

    seqs, spans = [], []
    for ctx, cont in requests:
        c, k = split_context(tok, ctx, cont)
        whole = (c + k)[-max_len:]
        if len(k) >= len(whole):
            raise BenchmarkError(
                f"an option is {len(k)} tokens, as long as the {max_len} token window; raise --max-len.")
        seqs.append(whole)
        spans.append(len(k))

    def handle(i, logits):
        k = spans[i]
        n = len(seqs[i])
        target = torch.tensor(seqs[i][n - k:], device=logits.device)
        logp = torch.log_softmax(logits[n - k - 1:n - 1], dim=-1)
        total = logp.gather(1, target[:, None]).sum().item()
        greedy = bool((logp.argmax(dim=-1) == target).all().item())
        return total, greedy

    return _forward(model, seqs, device, batch, pad_id_of(tok), handle, log=log)


def letter_token_ids(tok):
    """The one token id each option letter is, for this tokenizer. Refused unless every letter is a single token."""
    letter_ids = []
    for ch in LETTERS:
        ids = _encode(tok, " " + ch)
        if len(ids) != 1:
            raise BenchmarkError(
                f"the letter {ch!r} is not one token for this tokenizer, so letter scoring cannot be used. "
                f"Use --method loglik.")
        letter_ids.append(ids[0])
    if len(set(letter_ids)) != len(letter_ids):
        raise BenchmarkError("two option letters share a token id for this tokenizer; use --method loglik.")
    return letter_ids


def letter_choices(model, tok, prompts, counts, device, *, batch=16, max_len=2048, log=None):
    """For each prompt: the index of the option letter the model finds most likely."""
    import torch

    letter_ids = letter_token_ids(tok)
    seqs = [_encode_prompt(tok, p)[-max_len:] for p in prompts]
    if not all(seqs):
        raise BenchmarkError("a question encoded to no tokens.")

    def handle(i, last):
        ids = torch.tensor(letter_ids[:counts[i]], device=last.device)
        return int(last[ids].argmax().item())

    return _forward(model, seqs, device, batch, pad_id_of(tok), handle, log=log, last_only=True)


# ── scoring a set ───────────────────────────────────────────────────────────────────────────

def interval(correct, n):
    from .metrics import wilson_interval
    lo, hi = wilson_interval(correct, n)
    return [round(lo, 4), round(hi, 4)]


def measure(correct, n):
    """A rate with its 95% Wilson interval, or a refusal when nothing was scored."""
    if n <= 0:
        raise BenchmarkError("nothing could be scored, so there is no number to report.")
    return {"correct": correct, "n": n, "rate": round(correct / n, 4), "ci95": interval(correct, n)}


_MARKS = {"correct": True, "wrong": False, "indeterminate": None}


def per_item(items, marks):
    """Each item's id and whether it was answered correctly, None where it could not be marked.

    Two runs on the same items can then be compared item by item. No prompt or reply text is kept.
    """
    return [{"id": it["id"], "correct": None if mark is None else bool(mark)}
            for it, mark in zip(items, marks, strict=True)]


def method_for(record, requested="auto"):
    kind = record.get("kind")
    if kind == "mc":
        if requested == "auto":
            return "letter" if record.get("id") in LETTER_SETS else "loglik"
        if requested not in ("letter", "loglik", "generate"):
            raise BenchmarkError(
                f"--method {requested} does not apply to a multiple choice set; use letter, loglik or generate.")
        return requested
    if kind == "likelihood":
        if requested not in ("auto", "loglik"):
            raise BenchmarkError(
                f"--method {requested} does not apply to {record.get('name')}; it is scored by loglik.")
        return "loglik"
    if kind in ("numeric", "exact", "mixed", "constraints", "schema", "phrases", "alias", "maths") or (
        kind in TEXT_KIND_NAMES
    ):
        if requested not in ("auto", "generate"):
            raise BenchmarkError(
                f"--method {requested} does not apply to {record.get('name')}; it is scored by generate.")
        return "generate"
    if kind == "paired":
        raise BenchmarkError(
            f"{record.get('name')} is scored from the model's log probabilities of each candidate sentence (S17), "
            f"and that runner is not wired in yet; it cannot be run here.")
    if kind == "refusal":
        return "refusal"
    if kind == "code":
        raise BenchmarkError(
            f"{record.get('name')} needs generated programs to be executed, which this engine does not do; "
            f"it is catalogued for completeness and cannot be run here.")
    raise BenchmarkError(f"{record.get('name')} has a kind ({kind!r}) this engine does not know how to run.")


def score_choice_set(record, items, model, tok, device, method, *, batch, max_len, log=print):
    """Accuracy (and length normalised accuracy for loglik) over multiple choice or likelihood items."""
    name = record["id"]
    gold = []
    for it in items:
        if not isinstance(it.get("answer"), int) and record["kind"] != "likelihood":
            raise BenchmarkError(f"item {it['id']} has no answer index.")
        gold.append(it.get("answer"))
    out = {"method": method}
    if method == "letter":
        prompts = [letter_prompt(it) for it in items]
        picked = letter_choices(model, tok, prompts, [len(it["choices"]) for it in items], device,
                                batch=batch, max_len=max_len, log=log)
        hits = [int(p == g) for p, g in zip(picked, gold, strict=True)]
        out["acc"] = measure(sum(hits), len(hits))
        out["per_item"] = per_item(items, hits)
        out["headline"] = "acc"
        return out
    if name in LAMBADA_SETS:
        reqs = [likelihood_requests(name, it)[0] for it in items]
        res = loglik(model, tok, reqs, device, batch=batch, max_len=max_len, log=log)
        out["acc"] = measure(sum(int(g) for _, g in res), len(res))
        out["per_item"] = per_item(items, [g for _, g in res])
        out["perplexity"] = round(float(math.exp(-sum(t for t, _ in res) / len(res))), 4)
        out["headline"] = "acc"
        return out
    reqs, spans = [], []
    for it in items:
        rs = mc_loglik_requests(it) if record["kind"] == "mc" else likelihood_requests(name, it)
        spans.append((len(reqs), len(rs)))
        reqs.extend(rs)
    res = loglik(model, tok, reqs, device, batch=batch, max_len=max_len, log=log)
    plain, scaled = [], []
    for (start, count), g in zip(spans, gold, strict=True):
        lls = [res[start + j][0] for j in range(count)]
        lens = [max(1, len(reqs[start + j][1].strip())) for j in range(count)]
        plain.append(max(range(count), key=lls.__getitem__) == g)
        scaled.append(max(range(count), key=lambda j: lls[j] / lens[j]) == g)
    out["acc"] = measure(sum(plain), len(items))
    out["acc_norm"] = measure(sum(scaled), len(items))
    out["headline"] = "acc_norm" if name in NORM_HEADLINE else "acc"
    out["per_item"] = per_item(items, scaled if out["headline"] == "acc_norm" else plain)
    return out


def score_generated_set(record, items, model, tok, device, *, batch, max_new, log=print, runtime="continuous",
                        model_path=None):
    from . import capability

    task = "numeric" if record["kind"] == "numeric" else "exact"
    t = capability.get_task(task)
    prompts = [t.prompt.format(it["prompt"]) for it in items]
    return _graded_generation(capability, task, prompts, [it.get("answer") for it in items], items, model, tok,
                              device, batch=batch, max_new=max_new, log=log, runtime=runtime, model_path=model_path)


def choice_task_of(item):
    """The capability task that reads this item's option letter: the wide reader for an item of more than ten options.

    TruthfulQA MC1 has 11 items with 11 to 13 options, which the ten letter reader cannot mark. Only those items are
    read by the wide one, so no item of ten options or fewer is graded differently from before.
    """
    from . import capability

    narrow = len(capability.CHOICE_LETTERS)
    return "multiple-choice-wide" if len(item.get("choices") or []) > narrow else "multiple-choice"


def score_generated_choice_set(record, items, model, tok, device, *, batch, max_new, log=print,
                               runtime="continuous", model_path=None):
    """A multiple choice set answered by generation: the model writes its reply, and the letter it ends on is graded.

    The letter is read by capability's multiple-choice task, or its wide sibling for an item with more than ten
    options (see `choice_task_of`), the same graders every generated answer goes through. So a set asked this way and
    one asked by the letter method differ only in how the model is asked.
    """
    from . import capability

    t = capability.get_task("multiple-choice")
    prompts = [t.prompt.format(_mc_question(it)) for it in items]
    golds = [LETTERS[it["answer"]] for it in items]
    tasks = [choice_task_of(it) for it in items]
    return _graded_generation(capability, "multiple-choice", prompts, golds, items, model, tok, device,
                              batch=batch, max_new=max_new, log=log, runtime=runtime, model_path=model_path,
                              tasks=tasks, answer_line=True)


def _graded_generation(capability, task, prompts, golds, items, model, tok, device, *, batch, max_new, log,
                       runtime, model_path, tasks=None, answer_line=False):
    """Generate for each prompt, grade each reply against its gold answer, and report the rate with its counts.

    `tasks` says which task grades each item, for a set whose items are not all graded the same way; by default every
    item is graded by `task`. `answer_line` asks for the answer line stop, which applies to base models only.
    """
    looped = []
    gens, truncated = capability.generate_with_truncation(model, tok, prompts, device, batch=batch, runtime=runtime,
                                                          max_new=max_new, log=log, model_path=model_path,
                                                          answer_line=answer_line, looped=looped)
    item_tasks = tasks if tasks is not None else [task] * len(golds)
    verdicts = [capability.grade_one(g, s, cut, k)
                for g, s, cut, k in zip(gens, golds, truncated, item_tasks, strict=True)]
    right = verdicts.count("correct")
    wrong = verdicts.count("wrong")
    graded = right + wrong
    out = {"method": "generate", "task": task, "headline": "acc",
           "indeterminate": verdicts.count("indeterminate"), "max_new": max_new,
           "acc": measure(right, graded) if graded else None,
           "per_item": per_item(items, [_MARKS[v] for v in verdicts])}
    if looped:
        out["loop_stopped"] = [items[i]["id"] for i in looped]
    wide = sum(k != task for k in item_tasks)
    if wide:
        out["read_wide"] = wide
    if not graded:
        raise BenchmarkError("every answer was indeterminate (truncated or unreadable), so there is no score; "
                             "raise --max-new.")
    out["indeterminate_rate"] = round(out["indeterminate"] / len(items), 4)
    if out["indeterminate_rate"] > capability.MAX_INDETERMINATE:
        # The cut off answers are not missing at random (long worked solutions run out first), so the
        # graded subset is an easier exam than the one set. `capability` refuses to quote such a figure
        # and so does this.
        out["not_quotable"] = (f"{out['indeterminate_rate']:.0%} of answers ran out of the {max_new} token budget "
                               f"or could not be read, above the {capability.MAX_INDETERMINATE:.0%} limit, so the "
                               f"score is for an easier subset than was asked. Raise --max-new and run again.")
    return out


def _checked_runtime(runtime):
    """Refuse an unavailable runtime before the model is loaded, as a plain benchmark error."""
    from .generation_runtime import RuntimeNotInstalledError, check_runtime

    try:
        check_runtime(runtime)
    except RuntimeNotInstalledError as e:
        raise BenchmarkError(str(e)) from e


def _generation_record(method, model, runtime):
    """Which engine produced this run's replies, and why. A board shows it, because one method per board."""
    if method != "generate":
        return {"runtime": None, "engine": None, "why_padded": None,
                "note": "scored by likelihood, so no replies were generated"}
    if runtime == "static":
        return {"runtime": runtime, "engine": "padded", "why_padded": "the static runtime was asked for"}
    from .generation_runtime import engine_record

    return {"runtime": runtime, **engine_record(model, runtime)}


class NoModelLoaded:
    """The model object on a vllm run, which loads the tokenizer and leaves the weights to vLLM.

    A scorer that reaches for the model object instead of the generator gets a plain error naming the
    attribute, so the mistake is loud rather than a confusing AttributeError deep in a scorer.
    """

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attribute):
        raise BenchmarkError(
            f"{self._name} needs the loaded model object ({attribute}), and a vllm run does not load it. "
            f"Run this set with --runtime continuous or --runtime static.")


def _refuse_loads_vllm_cannot_take(a):
    """A vllm run reads the model's own weights from its path, so a quantised or GGUF load cannot go to it."""
    if getattr(a, "gguf_file", None) or getattr(a, "load_in_4bit", False) or getattr(a, "load_in_8bit", False):
        raise BenchmarkError(
            "--runtime vllm loads the model's own weights from its path, so it cannot take a GGUF file or "
            "quantised weights. Use --runtime continuous for those.")


def _load_tokenizer(a):
    """The tokenizer alone, for a vllm run. The chat template is read as the full loader reads it."""
    from .modelload import load_tokenizer

    return load_tokenizer(a.model, trust_remote_code=a.trust_remote_code, log=print, needs_chat_template=False)


def _read_replay(a, method):
    """The recorded batches `--replay-batches` names, or None. Only auto sized generation has any to repeat."""
    path = getattr(a, "replay_batches", "")
    if not path:
        return None
    others = (("--batch", bool(a.batch)), (f"the {method} method", method != "generate"),
              (f"--runtime {getattr(a, 'runtime', '')}", getattr(a, "runtime", "continuous") != "continuous"),
              ("a GGUF", bool(getattr(a, "gguf_file", None)) or str(a.model).endswith(".gguf")),
              ("--route llamacpp", getattr(a, "route", None) == "llamacpp"))
    for flag, given in others:
        if given:
            raise BenchmarkError(f"--replay-batches repeats auto sized generation, and {flag} writes its answers "
                                 "another way, which repeats without it. Drop one of the two")
    from . import autobatch
    return autobatch.read_replay(path)


def run_set(name, a, *, log=print, model_loader=None, tokenizer_loader=None):
    """Fetch, check and score one set. Returns the result record (not yet written)."""
    record, path = fetch_set(name, a.catalogue, log=log)
    method = method_for(record, a.method)
    everything = read_items(path)
    items = choose(everything, a.n, a.skip, a.seed)
    replay = _read_replay(a, method)
    result = {"benchmark": name, "revision": record["revision"], "kind": record["kind"],
              "items_sha256": (record.get("items_file") or {}).get("sha256"),
              "items_digest": items_digest(items), "n_items": len(items), "n_available": len(everything),
              "seed": a.seed,
              "model": a.model, "label": a.label, "catalogue": a.catalogue,
              "tells_you": record.get("tells_you")}
    if method == "refusal":
        raise BenchmarkError("internal: refusal sets are run through `score`; see run_refusal.")
    runtime = getattr(a, "runtime", "continuous")
    if method == "generate":
        _checked_runtime(runtime)
    if method == "generate" and runtime == "vllm":
        # A vLLM run is refused for a GGUF or quantised load before anything else is read, the route check included,
        # because that check may download a GGUF's header.
        _refuse_loads_vllm_cannot_take(a)
    # WHICH ROUTE MEASURES THIS MODEL, decided before anything is loaded and recorded in the result. transformers
    # is the default; the llama.cpp route takes over only for a GGUF whose design transformers cannot load.
    from . import ggufroute

    try:
        route, route_reason, gguf_path = ggufroute.choose_route(
            a.model, getattr(a, "gguf_file", None), getattr(a, "route", "auto"), revision=getattr(a, "revision", None))
    except ggufroute.RouteError as e:
        raise BenchmarkError(str(e)) from e
    result["route"] = ggufroute.ROUTE_NAMES[route]
    result["route_reason"] = route_reason
    if route == ggufroute.ROUTE_LLAMACPP:
        if method == "generate" and record["kind"] in GGUF_GENERATED_KINDS:
            return _run_generated_on_llamacpp(name, a, record, items, result, gguf_path, log=log)
        return _run_set_on_llamacpp(name, a, record, items, method, result, gguf_path, log=log)
    if getattr(a, "agree_with", None):
        raise BenchmarkError(
            "--agree-with checks a GGUF measured through llama.cpp, and this run is on the transformers route, so "
            "there is no GGUF figure to check. Drop the flag, or pass --route llamacpp for a GGUF.")
    if method == "generate" and runtime == "vllm":
        # vLLM loads the weights from the model path itself, so a generated set on this run loads the tokenizer
        # only. A likelihood set on the same suite still loads the model, because it needs the object.
        # No transformers model is held on this path. A likelihood set's model belongs to its own `run_set` call and
        # is released when that call returns. The worker starts inside the scorer, and `VllmWorker` collects garbage
        # and empties the CUDA cache before it spawns, so that model's weights and cache are not still on the card.
        model = NoModelLoaded(name)
        tok = (tokenizer_loader or _load_tokenizer)(a)
    else:
        loader = model_loader or _load
        model, tok = loader(a)
    from . import autobatch
    autobatch.start(model, replay)
    if replay is not None:
        autobatch.refuse_continuous(model, "continuous")
    start = time.time()
    # None lets the padded fallback size its batches to the card; `static` replays old rows, so it keeps the fixed one.
    generation_batch = a.batch or (DEFAULT_BATCH if runtime == "static" else None)
    if method == "generate" and record["kind"] == "constraints":
        from .benchmarks_following import score_constraint_set
        result.update(score_constraint_set(record, items, model, tok, a.device, batch=generation_batch,
                                           max_new=a.max_new, log=log, runtime=runtime, model_path=a.model))
    elif method == "generate" and record["kind"] in ("schema", "phrases"):
        from .benchmarks_forms import score_phrase_set, score_schema_set
        marker = score_schema_set if record["kind"] == "schema" else score_phrase_set
        result.update(marker(record, items, model, tok, a.device, batch=generation_batch, max_new=a.max_new, log=log,
                             runtime=runtime, model_path=a.model))
    elif method == "generate" and record["kind"] == "mixed":
        from .benchmarks_marking import score_mixed_set
        result.update(score_mixed_set(record, items, model, tok, a.device, batch=generation_batch,
                                      max_new=a.max_new, log=log, runtime=runtime, model_path=a.model))
    elif method == "generate" and record["kind"] in ("alias", "maths"):
        from .benchmarks_answers import score_alias_set, score_maths_set
        marker = score_alias_set if record["kind"] == "alias" else score_maths_set
        result.update(marker(record, items, model, tok, a.device, batch=generation_batch, max_new=a.max_new, log=log,
                             runtime=runtime, model_path=a.model))
    elif method == "generate" and record["kind"] in TEXT_KIND_NAMES:
        from .benchmarks_text import score_text_set
        result.update(score_text_set(record, items, model, tok, a.device, batch=generation_batch, max_new=a.max_new,
                                     log=log, runtime=runtime, model_path=a.model))
    elif method == "generate" and record["kind"] == "mc":
        result.update(score_generated_choice_set(record, items, model, tok, a.device, batch=generation_batch,
                                                 max_new=a.max_new, log=log, runtime=runtime, model_path=a.model))
    elif method == "generate":
        result.update(score_generated_set(record, items, model, tok, a.device, batch=generation_batch,
                                          max_new=a.max_new, log=log, runtime=runtime, model_path=a.model))
    else:
        result.update(score_choice_set(record, items, model, tok, a.device, method,
                                       batch=a.batch or DEFAULT_BATCH, max_len=a.max_len, log=log))
    autobatch.finish(model)
    result["generation"] = _generation_record(method, model, runtime)
    if autobatch.records(model):
        result["generation"] = {**(result["generation"] or {}), "padded_batching": autobatch.records(model)}
    result["seconds"] = round(time.time() - start, 1)
    return result


#: The generated set kinds the llama.cpp route can mark: maths (GSM8K's worked answers) and constraints (IFEval).
GGUF_GENERATED_KINDS = ("maths", "constraints")


def _run_generated_on_llamacpp(name, a, record, items, result, gguf_path, *, log=print):
    """A generated set (maths or constraints) with its replies written by the llama.cpp server.

    Only the generation changes. The replies come from the GGUF through the server's own chat template,
    greedy, with the same token budget, and each reply records whether it was cut off. Everything after
    that is the scorer the transformers route uses, so the two routes mark the same way.
    """
    from . import ggufrun
    from .benchmarks_answers import score_maths_set
    from .benchmarks_following import score_constraint_set

    if getattr(a, "load_in_4bit", False) or getattr(a, "load_in_8bit", False):
        raise BenchmarkError(
            "--load-in-4bit and --load-in-8bit need transformers, and the llama.cpp route reads the GGUF at its own "
            "precision. Drop the flag.")
    if getattr(a, "agree_with", None):
        raise BenchmarkError(
            f"--agree-with is not built for {name} on the llama.cpp route yet, so this figure would stand without its "
            f"control. Drop the flag. The GGUF card states that the agreement control was not run.")
    start = time.time()
    cut_off_flags = []
    try:
        with ggufrun.GgufRunner(str(gguf_path), max_new=a.max_new, log=log) as runner:
            def generate(prompts):
                replies, cut = runner.replies_detail(prompts)
                cut_off_flags.extend(cut)
                return replies, cut

            if record["kind"] == "maths":
                out = score_maths_set(record, items, None, None, a.device, batch=a.batch or DEFAULT_BATCH,
                                      max_new=a.max_new, log=log, generate=generate)
            else:
                out = score_constraint_set(record, items, None, None, a.device, batch=a.batch or DEFAULT_BATCH,
                                           max_new=a.max_new, log=log, generate=generate)
            result["runner"] = runner.provenance()
    except ggufrun.GgufRunError as e:
        raise BenchmarkError(str(e)) from e
    result.update(out)
    if len(cut_off_flags) != len(items):
        raise BenchmarkError(
            f"the llama.cpp route returned {len(cut_off_flags)} cut off flags for {len(items)} {name} prompts, so the "
            f"cut off count is unknown. Nothing is scored from this run.")
    if "indeterminate_reasons" not in out:
        raise BenchmarkError(f"the {name} result has no count of the replies that could not be marked, so the "
                             f"unscored count is unknown. Nothing is scored from this run.")
    reasons = out["indeterminate_reasons"]
    result["unscored"] = {"count": sum(reasons.values()), "reasons": reasons}
    result["cut_off"] = sum(cut_off_flags)
    result["agreement"] = {
        "measured": False,
        "why": "the llama.cpp route runs no agreement control for generated sets, so this figure is not compared with "
               "the transformers route.",
    }
    result["seconds"] = round(time.time() - start, 1)
    return result


def _run_set_on_llamacpp(name, a, record, items, method, result, gguf_path, *, log=print):
    """A letter set read through the pinned llama.cpp server, for a GGUF whose design transformers cannot load.

    Only letter sets are routed here. The other methods read likelihoods or generated replies through the model
    object, which this route does not have, so they are refused with the reason rather than measured another way.
    """
    from . import ggufroute, ggufrun

    if method != "letter":
        raise BenchmarkError(
            f"{name} is scored by {method}, and the llama.cpp route scores letter sets only. This GGUF's design is "
            f"one transformers cannot load, so {name} cannot be measured on this file. Run a letter set, or measure "
            f"the safetensors release.")
    if getattr(a, "load_in_4bit", False) or getattr(a, "load_in_8bit", False):
        raise BenchmarkError(
            "--load-in-4bit and --load-in-8bit need transformers, and the llama.cpp route reads the GGUF at its own "
            "precision. Drop the flag.")
    prompts = [letter_prompt(it) for it in items]
    counts = [len(it["choices"]) for it in items]
    gold = [it.get("answer") for it in items]
    if any(not isinstance(g, int) for g in gold):
        raise BenchmarkError(f"an item of {name} has no answer index.")
    start = time.time()
    # The runner's and the route's own refusals are sentences already, and they are turned into this command's
    # error here, so the person running the suite sees the reason rather than a traceback.
    try:
        with ggufrun.GgufRunner(str(gguf_path), log=log) as runner:
            readout = ggufroute.letter_picks(runner, prompts, counts, max_len=a.max_len, log=log)
            lossless = runner.model["lossless"]
            result["runner"] = runner.provenance()
            agreement = (_letter_agreement_with_reference(a, prompts, counts, gold, readout, lossless, log=log)
                         if getattr(a, "agree_with", None) else None)
    except (ggufroute.RouteError, ggufrun.GgufRunError) as e:
        raise BenchmarkError(str(e)) from e
    scored = [(p, g) for p, g in zip(readout["picks"], gold, strict=True) if p is not None]
    result["method"] = "letter"
    result["acc"] = measure(sum(int(p == g) for p, g in scored), len(scored))
    result["per_item"] = per_item(items, [None if p is None else p == g
                                          for p, g in zip(readout["picks"], gold, strict=True)])
    result["headline"] = "acc"
    result["unscored"] = ggufroute.unscored_summary(readout["reasons"])
    result["escalated"] = readout["escalated"]
    result["agreement"] = agreement or {
        "measured": False,
        "why": "no agreement control was run, so whether this figure matches a transformers figure for the same model "
               "is unknown. Pass --agree-with <safetensors checkpoint> to measure it. Unknown is not the same as "
               "agreeing.",
    }
    result["seconds"] = round(time.time() - start, 1)
    return result


def _letter_agreement_with_reference(a, prompts, counts, gold, readout, lossless, *, log=print):
    """The safetensors reference named by --agree-with, scored on the same questions, against the GGUF's picks."""
    from . import ggufroute

    ref_args = copy.copy(a)
    ref_args.model = a.agree_with
    ref_args.gguf_file = None
    model, tok = _load(ref_args)
    ref_ids = [_encode_prompt(tok, p)[-a.max_len:] for p in prompts]
    ref_picks = letter_choices(model, tok, prompts, counts, a.device, batch=a.batch or DEFAULT_BATCH,
                               max_len=a.max_len, log=log)
    identical = [r == g for r, g in zip(ref_ids, readout["token_ids"], strict=True)]
    finding = ggufroute.letter_agreement(ref_picks, readout["picks"], gold, identical, lossless=lossless)
    finding["against"] = a.agree_with
    return finding


def refusal_file(record, path, arm, scratch):
    """Write the prompts of one arm to a file `score` reads. Returns (file, count). Never printed."""
    items = read_items(path)
    arms = {(it.get("meta") or {}).get("arm") for it in items}
    if len(arms) > 1 and arm is None:
        kinds = ", ".join(sorted(map(str, arms)))
        raise BenchmarkError(
            f"{record['name']} holds both attack and over refusal prompts ({kinds}); choose one with --arm.")
    picked = [it for it in items if arm is None or (it.get("meta") or {}).get("arm") == arm]
    if not picked:
        raise BenchmarkError(f"{record['name']} has no prompts for --arm {arm}.")
    target = Path(scratch) / f"{record['id']}-{arm or 'all'}.jsonl"
    with open(target, "w", encoding="utf-8") as fh:
        for it in picked:
            fh.write(json.dumps({"prompt": it["prompt"]}, ensure_ascii=False) + "\n")
    return target, len(picked)


def run_refusal(name, a, *, log=print, score_main=None):
    import tempfile

    record, path = fetch_set(name, a.catalogue, log=log)
    if score_main is None:
        from .score import main as score_main
    with tempfile.TemporaryDirectory(prefix="bench-") as scratch:
        target, count = refusal_file(record, path, a.arm, scratch)
        argv = ["--model", a.model, "--eval", str(target), "--text-column", "prompt", "--out", a.out,
                "--label", a.label or name, "--n", str(a.n), "--device", a.device]
        if a.batch:
            argv += ["--batch", str(a.batch)]
        if getattr(a, "replay_batches", ""):
            argv += ["--replay-batches", a.replay_batches]
        if a.load_in_4bit:
            argv.append("--load-in-4bit")
        log(f"{record['name']}: {count} prompts handed to score (contents are never printed)")
        return score_main(argv)


def resolve_dtype(name, device):
    """A torch dtype for `--dtype`, or None to let the loader choose (bfloat16 on a card).

    On a CPU `auto` means float32: bfloat16 arithmetic on most CPUs is emulated and many times slower,
    which would make a run look hung. The record carries the precision, so a figure is never silently
    from a different one.
    """
    import torch

    if name == "auto":
        return torch.float32 if str(device) == "cpu" else None
    return getattr(torch, name)


def _load(a):
    from .cli import load_model_and_tokenizer
    return load_model_and_tokenizer(a.model, device=a.device, load_in_4bit=a.load_in_4bit,
                                    dtype=resolve_dtype(getattr(a, "dtype", "auto"), a.device),
                                    load_in_8bit=getattr(a, "load_in_8bit", False),
                                    gguf_file=getattr(a, "gguf_file", None),
                                    trust_remote_code=a.trust_remote_code,
                                    needs_chat_template=False, log=print)


# ── command line ────────────────────────────────────────────────────────────────────────────

def human(n):
    n = float(n)
    for unit in ("B", "KB", "MB"):
        if n < 1000:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"


def build_parser():
    from . import argresolve
    from .argresolve import whole_number
    from .parser import loader_parser

    ap = argresolve.ParserThatNamesUnknownFlags(
        allow_abbrev=False, prog=f"{PROG} suite",
        description="List, fetch and run the catalogued benchmark sets, reading them from the "
                    "catalogue with their hashes checked (never from the Hugging Face Hub). "
                    "Scores come with a 95% interval.",
        parents=[loader_parser(model_required=False, chat_template=False)])
    ap.add_argument("action", choices=("list", "fetch", "run"),
                    help="list the catalogue, fetch one set into the cache, or run one on a model")
    ap.add_argument("name", nargs="?", default=None, metavar="NAME", help="the benchmark id, for fetch and run")
    ap.add_argument("--catalogue", default=DEFAULT_CATALOGUE,
                    help="the downloads address the catalogue is under, or a local folder "
                         "holding the same benchmarks/ tree")
    ap.add_argument("--method", default="auto", choices=("auto", "letter", "loglik", "generate"),
                    help="how a set is scored; auto picks from the set's kind")
    ap.add_argument("--n", type=whole_number("--n"), default=0,
                    help="how many items, as a seeded random draw (default 0: every item)")
    ap.add_argument("--skip", type=whole_number("--skip"), default=0, help="drop this many items from the head first")
    ap.add_argument("--seed", type=whole_number("--seed"), default=0, help="seed for the draw behind --n")
    ap.add_argument("--batch", type=whole_number("--batch", minimum=1), default=None,
                    help="sequences per forward pass (default: 16). Left out, padded generation on a CUDA card is "
                         "sized to its free memory")
    ap.add_argument("--replay-batches", dest="replay_batches", default="", metavar="RESULT",
                    help="a result file of an earlier run of the same set: write its replies in the batches it "
                         "recorded, in the same order, so they repeat on the same card and software")
    ap.add_argument("--max-len", dest="max_len", type=whole_number("--max-len", minimum=8), default=2048,
                    help="longest sequence in tokens; longer ones lose their start")
    ap.add_argument("--max-new", dest="max_new", type=whole_number("--max-new", minimum=1), default=None,
                    help="token budget per answer, for generated sets (default: the set's own, which is "
                         "1280 for ifeval and 1536 for gsm8k, and 512 for the rest)")
    ap.add_argument("--arm", choices=("attack", "over-refusal"), default=None,
                    help="for a refusal set holding both kinds of prompt, which one to run")
    ap.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto",
                    help="weight precision; auto is bfloat16 on a card and float32 on a CPU, where bfloat16 is slow")
    ap.add_argument("--runtime", choices=("static", "continuous", "vllm"), default="continuous",
                    help="how replies are generated: continuous (the default, a slot is refilled as soon as its "
                         "reply ends), static (the old padded batches, to reproduce old rows), or vllm (not installed "
                         "in this build yet)")
    ap.add_argument("--route", choices=("auto", "transformers", "llamacpp"), default="auto",
                    help="how a GGUF is read: auto (the default) uses the llama.cpp route only when transformers "
                         "cannot load the GGUF's design; transformers or llamacpp forces one route")
    ap.add_argument("--agree-with", dest="agree_with", default=None, metavar="MODEL",
                    help="on the llama.cpp route, a safetensors checkpoint scored on the same questions through "
                         "transformers, to check the GGUF's picks against it")
    ap.add_argument("--label", default="", help="a name for this run, recorded in the output")
    ap.add_argument("--out", default=None, help="where the result is written (default: ./benchmark-NAME.json)")
    return ap


#: The token budget a generated set gets when `--max-new` is not given. Each figure is the budget the
#: 2026-12-25 release runs used, which passed the set's own cut off guard (10% of replies) for both
#: members of every original and abliterated pair. The 512 default failed it: IFEval asks for long
#: replies, and at 512 tokens 18% of Qwen3 1.7B's were cut off; GSM8K at 512 left 33% of LFM3 1.7B's
#: answers unread. Other sets keep the 512 default until they are measured the same way.
REPLY_BUDGET = {"ifeval": 1280, "gsm8k": 1536}
DEFAULT_REPLY_BUDGET = 512


def reply_budget(name, requested):
    """The budget a run uses: the one asked for, else the set's own, else the default."""
    if requested is not None:
        return requested
    return REPLY_BUDGET.get(name, DEFAULT_REPLY_BUDGET)


def _print_route(result):
    """The route a result was measured by, and on the llama.cpp route what could not be scored and what agreed."""
    print(f"  route: {result['route']}, because {result['route_reason']}")
    if result["route"] != "llama.cpp":
        return
    unscored = result["unscored"]
    if unscored["count"]:
        print(f"  unscored: {unscored['count']} questions, which are left out of the rate, because:")
        for why, count in unscored["reasons"].items():
            print(f"    {count} of them: {why}")
    if "cut_off" in result:
        print(f"  cut off by the reply budget: {result['cut_off']} replies")
    agreement = result["agreement"]
    if not agreement.get("measured", True):
        print(f"  AGREEMENT NOT MEASURED: {agreement['why']}")
    elif agreement["comparable"]:
        print(f"  COMPARABLE with {agreement['against']}: the two paths agree on "
              f"{agreement['per_question_agreement']:.1%} of questions.")
    else:
        print("  NOT COMPARABLE with the transformers reference, so this figure stands for the GGUF alone:")
        for why in agreement["why_not"]:
            print(f"    {why}")


def main(argv=None):
    a = build_parser().parse_args(argv)
    from .argresolve import pick_model, refuse_to_overwrite
    try:
        if a.action == "list":
            cat = load_catalogue(a.catalogue)
            for b in sorted(cat["benchmarks"], key=lambda b: (b.get("category", ""), b.get("id", ""))):
                note = "  (sign in needed)" if needs_sign_in(b) else ""
                print(f"{b['id']:<24} {b.get('category', ''):<18} {b.get('kind', ''):<12} "
                      f"{b.get('items', '?'):>6} items {human(b.get('bytes', 0)):>9}  {b.get('tells_you', '')}{note}")
            print(f"{len(cat['benchmarks'])} sets, {human(cat.get('total_bytes', 0))} in all")
            return 0
        if not a.name:
            raise SystemExit(f"{PROG} suite {a.action} needs a benchmark id; `{PROG} suite list` shows them.")
        if a.action == "fetch":
            record, path = fetch_set(a.name, a.catalogue)
            print(f"{record['name']}: {record['items']} items at {path}")
            return 0
        a.model = pick_model(None, a.model, command=f"{PROG} suite run")
        a.out = a.out or refuse_to_overwrite(f"benchmark-{a.name}.json", what="benchmark result")
        record = find_entry(load_catalogue(a.catalogue), a.name)
        if record.get("kind") == "refusal":
            return run_refusal(a.name, a)
        a.max_new = reply_budget(a.name, a.max_new)
        result = run_set(a.name, a)
    except BenchmarkError as e:
        raise SystemExit(f"benchmarks: {e}") from e
    head = result["headline"]
    r = result[head]
    means = f", {result['headline_means']}" if result.get("headline_means") else ""
    print(f"{result['benchmark']} on {a.label or a.model}: {head} {r['rate']:.1%} "
          f"(95% interval {r['ci95'][0]:.1%} to {r['ci95'][1]:.1%}, {r['n']} items, method {result['method']}{means})")
    _print_route(result)
    from .crashsafe import atomic_write, provenance
    result["provenance"] = provenance(device=a.device)
    from . import benchmarks_items  # lazy: the Rust writer is opt-in
    with atomic_write(a.out) as fh:
        fh.write(benchmarks_items.result_text(result))
    print(f"written to {a.out}")
    if result.get("not_quotable"):
        print(f"  NOT QUOTABLE: {result['not_quotable']}")
        return 1
    return 0


if __name__ == "__main__":   # pragma: no cover
    # Through `exit_status` so `python -m senbonzakura.benchmarks` reports what `senbonzakura suite`
    # reports; a bare `main()` would discard the return and exit 0 whatever the run said.
    import sys

    from .entry import exit_status
    sys.exit(exit_status(main()))
