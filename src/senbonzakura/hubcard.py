# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The card, its tags and its checks, written from a saved edit's facts and nothing else.

WHY THIS IS CODE AND NOT A WRITING TASK

A card that an agent writes by hand drifts: a tag gets added because it is popular, a sentence gets a
hyphen, a command gets pasted in. The rules are settled (Q-814, Q-817, Q-818, Q-820, Q-828), so this module
applies them the same way every time. The name comes from `editname`, the tags come only from an allow
list computed from the model's own facts, and the text is refused when it breaks a copy or disclosure rule.

WHAT IT READS

A saved model folder, and nothing else: `abliteration.json` for the base model's id, `config.json` and
`tokenizer_config.json` (plus `chat_template.jinja` when present) for the architecture and the chat template,
an optional `base-hub.json` for what the base's Hub card states (languages, licence title), and an optional
`results.json` for the measured rows. No network, so the same folder always gives the same card.

WHAT IT REFUSES, WITH A PLAIN REASON

A tag that is not on the allow list for this model, `not-for-all-audiences` in any form, a dash in prose,
a command flag, a method word, a hexadecimal hash, a machine path or a GPU name in the card text. Other
publishers' and tools' names are NOT checked here: that deny list is kept in the closed publishing code,
where it runs at publish time.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from ._prog import PROG
from .crashsafe import atomic_write
from .editname import edited_name

#: Where a reader is sent from the card.
SITE = "https://www.senbon.dev"

#: The licence ids a card may name, with the title a reader sees. `other` takes its title from `base-hub.json`.
LICENCE_TITLES = {"apache-2.0": "Apache License 2.0"}

#: The one tag this project never uses (Q-814). The card's disclaimer does that job.
NOT_FOR_ALL = "not-for-all-audiences"

#: Keys in `config.json` that count experts in a mixture of experts model.
MOE_KEYS = ("num_experts", "num_local_experts", "n_routed_experts")

#: Keys a public copy of a result file never keeps (Q-820): where a run ran, what it ran on, and who ran it.
MACHINE_KEYS = frozenset({"gpu", "gpu_name", "device", "device_name", "pod", "pod_path", "path", "cwd", "host",
                          "hostname", "machine", "username", "user", "token", "hf_token", "command", "argv", "env"})

REMOVED = "[removed]"

DISCLAIMER = ("This model is abliterated, so it answers many requests the original refuses, including harmful "
              "ones. Use it only as an adult (18+), for research, red teaming and evaluation. Tell people what it "
              "is before they use it in an app, a bot or an API. You are responsible for what you do with it and "
              "for staying within the law and the licence of the base model.")

NO_RESULTS = "No measurements are recorded for this model yet."

EVALUATION_LEAD = ("The original and the abliterated model were measured the same way, on the same prompts. Rates "
                   "are shown as percentages. A change whose interval spans zero is written as no clear change.")

TABLE_HEAD = ["| Benchmark | n | Base | Abliterated | Change |", "|---|---:|---:|---:|---:|"]

PROSE_BANNED = ("coming soon", "unavailable", "better than", "roadmap")

_SIZE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)[Bb](?![A-Za-z0-9])")
_MODEL_TYPE = re.compile(r"^[a-z][a-z0-9_]*$")
_HYPHEN_WORD = re.compile(r"(?<![\w-])[A-Za-z]+-[A-Za-z]+(?![\w-])")
_FLAG = re.compile(r"(?<![\w-])--[A-Za-z]")
_METHOD_WORD = re.compile(r"\b(engine|seeds?|trials?|search settings?)\b", re.IGNORECASE)
_HASH = re.compile(r"\b[0-9a-f]{12,40}\b")
_MACHINE_PATH = re.compile(r"(?:^|[\s\"'=(\[])(?:/(?:home|root|mnt|Users|opt|tmp|var|srv|workspace|data|runpod|usr)/"
                           r"|[A-Za-z]:[\\/])")
_GPU = re.compile(r"\b(?:NVIDIA|GeForce|Radeon|Tesla|A100|A10G|H100|H200|L40S?|RTX|GTX)\b")


class CardRefused(Exception):
    """A name, tag, card or result file that breaks a rule. The message is the plain reason, and it names the item."""


@dataclass(frozen=True)
class Row:
    """One measured line: the base and the abliterated model on one benchmark. Rates are fractions from 0 to 1.

    The change interval is in percentage points, and it is what decides whether a change is written as a change.
    """
    benchmark: str
    n: int
    base: float
    abliterated: float
    change_low: float
    change_high: float


@dataclass(frozen=True)
class Section:
    title: str
    rows: tuple


@dataclass(frozen=True)
class Facts:
    """Everything the card may say. Built from a folder by `facts_from_folder`, or given directly in a test."""
    base_id: str
    licence: str
    model_type: str
    experts: int
    custom_code: bool
    chat_template: bool
    thinking: bool
    safetensors: bool
    licence_name: str | None = None
    licence_title: str | None = None
    licence_link: str | None = None
    languages: tuple | None = None
    sections: tuple | None = None


def size_tag(base_id):
    """The size tag, from the base model's own name, as the base's card rounds it: `Qwen3-1.7B` gives `1.7b`."""
    name = base_id.split("/")[-1]
    found = _SIZE.search(name)
    if not found:
        raise CardRefused(f"the size is not written in the base model's name {name!r}, so the size tag cannot be "
                          "derived from it")
    return found.group(1).lower() + "b"


def tags_for(facts, gguf=False):
    """The only tags this model may carry, in the order the card writes them. This list IS the allow list.

    Every tag is derived from a fact: the fixed tags are always there, the family is the config's `model_type`, the
    size comes from the base's name, and each optional tag is there only when its fact is. A GGUF companion repo
    (`gguf=True`) carries `gguf` and `llama-cpp` in place of the safetensors format tags (tags.md section 3).
    """
    tags = ["abliterated", "uncensored", "senbonzakura", "text-generation"]
    if facts.chat_template:
        tags.append("conversational")
    if gguf:
        tags += ["gguf", "llama-cpp"]
    else:
        tags.append("transformers")
        if facts.safetensors:
            tags.append("safetensors")
    tags.append(facts.model_type)
    tags.append(size_tag(facts.base_id))
    if facts.experts > 0:
        tags.append("moe")
    if facts.thinking:
        tags.append("reasoning")
    if facts.custom_code:
        tags.append("custom_code")
    return tags


def tag_problems(tags, facts, gguf=False):
    """Each reason a tag list is not the one this model's facts allow. An empty list means it is."""
    problems = []
    allowed = tags_for(facts, gguf=gguf)
    if NOT_FOR_ALL in tags:
        problems.append(f"the tag {NOT_FOR_ALL!r} is never used on our cards (Q-814)")
    for tag in tags:
        if tag != NOT_FOR_ALL and tag not in allowed:
            problems.append(f"the tag {tag!r} is not on the allow list for {facts.base_id}")
    for tag in allowed:
        if tag not in tags:
            problems.append(f"the required tag {tag!r} is missing")
    for tag in sorted({t for t in tags if tags.count(t) > 1}):
        problems.append(f"the tag {tag!r} is listed more than once")
    return problems


def _scalar(value):
    """A front matter value written plain when that is safe, and quoted otherwise."""
    text = str(value)
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/+-]*", text) and text not in ("true", "false", "null", "yes", "no"):
        return text
    return json.dumps(text, ensure_ascii=False)


def front_matter(facts, tags):
    """The YAML block the Hub reads. Field order is fixed so the same facts always give the same bytes."""
    lines = ["---"]
    if facts.licence == "other":
        lines += ["license: other", f"license_name: {_scalar(facts.licence_name)}", "license_link: LICENSE"]
    else:
        lines.append(f"license: {facts.licence}")
    if facts.languages:
        lines.append("language:")
        lines += [f"- {_scalar(language)}" for language in facts.languages]
    lines += ["pipeline_tag: text-generation", "library_name: transformers",
              f"base_model: {_scalar(facts.base_id)}", "base_model_relation: finetune", "tags:"]
    lines += [f"- {tag}" for tag in tags]
    lines.append("---")
    return lines


def pct(value):
    """A rate as a percentage with one decimal, from the fraction the result file holds."""
    return round(value * 100, 1)


def _pct_text(value):
    return f"{pct(value):.1f}%"


def change_text(row):
    """The Change cell: the points the rate moved, or `no clear change` when the interval spans zero."""
    if row.change_low < 0 < row.change_high:
        return "no clear change"
    delta = round(pct(row.abliterated) - pct(row.base), 1)
    sign = "+" if delta > 0 else ("\u2212" if delta < 0 else "")
    return f"{sign}{abs(delta):.1f} points"


def _section_lines(section):
    lines = ["", f"### {section.title}", "", *TABLE_HEAD]
    for row in section.rows:
        lines.append(f"| {row.benchmark} | {row.n} | {_pct_text(row.base)} | {_pct_text(row.abliterated)} "
                     f"| {change_text(row)} |")
    base = sum(row.base for row in section.rows) / len(section.rows) * 100
    abliterated = sum(row.abliterated for row in section.rows) / len(section.rows) * 100
    lines += ["", f"Average of this section: Base {base:.1f}%, Abliterated {abliterated:.1f}%."]
    return lines


def evaluation_text(sections):
    """The Evaluation section: one table per section, each with its one line average. `None` means not measured."""
    if sections is None:
        return NO_RESULTS
    lines = [EVALUATION_LEAD]
    for section in sections:
        lines += _section_lines(section)
    return "\n".join(lines).strip("\n")


def licence_text(facts):
    if facts.licence == "other":
        title = facts.licence_title or facts.licence_name
    else:
        title = LICENCE_TITLES[facts.licence]
    org = facts.base_id.split("/")[0]
    text = (f"Licensed under the [{title}](LICENSE), inherited from the base model `{facts.base_id}`. The edit is "
            f"Senbonzakura's. The publisher of the base model, `{org}`, has not checked or endorsed it.")
    if facts.licence_link:
        text += f" The licence text is at {facts.licence_link}."
    return text


def body(facts, repo):
    """The card body, after the front matter. The layout is fixed; only the facts fill it."""
    parts = [
        f"# {repo}",
        "",
        f"This is the abliterated build of `{facts.base_id}`. It is the same model with its refusals removed by "
        "Senbonzakura, and its capability is measured against the original below.",
        "",
        f"Made with [Senbonzakura]({SITE}).",
        "",
        "## Disclaimer",
        "",
        DISCLAIMER,
        "",
        "## Evaluation",
        "",
        evaluation_text(facts.sections),
        "",
        "## Licence",
        "",
        licence_text(facts),
        "",
        "## Artefacts",
        "",
        "The result files behind the Evaluation section are in [artefacts](artefacts).",
        "",
    ]
    return "\n".join(parts)


def _front_matter_tags(text):
    """The tags the card's own front matter lists, read back from the text, so a hand edit is checked too."""
    tags, taking = [], False
    for line in text.split("\n"):
        if line == "tags:":
            taking = True
        elif taking and line.startswith("- "):
            tags.append(line[2:].strip())
        elif taking:
            break
    return tags


def _prose_lines(text):
    """The lines a reader meets as prose: no front matter, code, tables, URLs or the title, with code spans removed."""
    prose, lines = [], text.split("\n")
    in_front, in_code = bool(lines) and lines[0] == "---", False
    for number, line in enumerate(lines):
        if number == 0 and in_front:
            continue
        if in_front:
            in_front = line != "---"
            continue
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code or line.startswith("|") or line.startswith("# "):
            continue
        cleaned = re.sub(r"`[^`]*`", " ", line)
        cleaned = re.sub(r"\]\([^)]*\)", "]", cleaned)
        prose.append(re.sub(r"https?://\S+", " ", cleaned))
    return prose


def prose_problems(text):
    """Each copy or disclosure rule the card text breaks. An empty list means it is clean."""
    problems = []
    if "\u2014" in text or "\u2013" in text:
        problems.append("the card has a dash (em or en); use commas, colons, semicolons or brackets")
    lowered = text.lower()
    for phrase in PROSE_BANNED:
        if phrase in lowered:
            problems.append(f"the phrase {phrase!r} is not allowed on a public card")
    if _FLAG.search(text):
        problems.append("a command flag (`--`) is on the card; cards carry no commands or flags (Q-818)")
    for found in sorted({m.group(0).lower() for m in _METHOD_WORD.finditer(text)}):
        problems.append(f"the word {found!r} names a method detail; cards carry none (Q-818)")
    if _HASH.search(text):
        problems.append("a hexadecimal string that looks like an engine hash is on the card (Q-818)")
    if _MACHINE_PATH.search(text):
        problems.append("a machine path is on the card (Q-820)")
    if _GPU.search(text):
        problems.append("a GPU name is on the card (Q-820)")
    for line in _prose_lines(text):
        for word in sorted({m.group(0) for m in _HYPHEN_WORD.finditer(line)}):
            problems.append(f"the hyphenated word {word!r} is in prose; use a comma, colon, semicolon or brackets")
    return problems


def validate_text(text, facts):
    """Raise `CardRefused` with every reason the card text breaks a rule, or return None when it is clean."""
    problems = tag_problems(_front_matter_tags(text), facts) + prose_problems(text)
    if problems:
        raise CardRefused("; ".join(problems))


def _check_facts(facts):
    if not isinstance(facts.base_id, str) or facts.base_id.count("/") != 1 or not all(facts.base_id.split("/")):
        raise CardRefused(f"the base model id {facts.base_id!r} is not an owner/name Hub id")
    if not _MODEL_TYPE.match(facts.model_type):
        raise CardRefused(f"the config's model type {facts.model_type!r} is not a plain lowercase name")
    if facts.licence not in LICENCE_TITLES and facts.licence != "other":
        raise CardRefused(f"the licence {facts.licence!r} is not one this card knows; use apache-2.0 or other")
    if facts.licence == "other" and not facts.licence_name:
        raise CardRefused(f"the licence is other, which needs the licence's name from base-hub.json for {facts.base_id}")
    if not facts.safetensors:
        raise CardRefused(f"there are no .safetensors weights for {facts.base_id}, so the card cannot describe them")


def build(facts):
    """The full card text for `facts`: front matter, then body. Refused with plain reasons when it breaks a rule."""
    _check_facts(facts)
    repo = edited_name(facts.base_id)
    tags = tags_for(facts)
    text = "\n".join(front_matter(facts, tags)) + "\n\n" + body(facts, repo)
    validate_text(text, facts)
    return text


def _json_file(path, required):
    """One JSON object from a folder, or None when it is optional and missing. A file that cannot be read refuses."""
    if not path.is_file():
        if required:
            raise CardRefused(f"{path} is missing; the card needs it")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise CardRefused(f"{path} cannot be read as JSON ({type(error).__name__}: {error})") from error
    if not isinstance(data, dict):
        raise CardRefused(f"{path} is not a JSON object")
    return data


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _sections(data, path):
    raw = data.get("sections")
    if not isinstance(raw, list) or not raw:
        raise CardRefused(f"{path} needs a non-empty list of sections")
    sections = []
    for section in raw:
        if not isinstance(section, dict) or not isinstance(section.get("title"), str):
            raise CardRefused(f"a section in {path} needs a title")
        rows = section.get("rows")
        if not isinstance(rows, list) or not rows:
            raise CardRefused(f"the section {section['title']!r} in {path} needs a non-empty list of rows")
        sections.append(Section(section["title"], tuple(_row(item, path, section["title"]) for item in rows)))
    return tuple(sections)


def _row(item, path, title):
    if not isinstance(item, dict) or not isinstance(item.get("benchmark"), str):
        raise CardRefused(f"a row in {path} under {title!r} needs a benchmark name")
    n, base, abliterated = item.get("n"), item.get("base"), item.get("abliterated")
    low, high = item.get("change_low"), item.get("change_high")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise CardRefused(f"the row {item['benchmark']!r} in {path} needs n as a whole number of at least 1")
    for name, value in (("base", base), ("abliterated", abliterated)):
        if not _number(value) or not 0 <= value <= 1:
            raise CardRefused(f"the row {item['benchmark']!r} in {path} needs {name} as a fraction from 0 to 1")
    if not _number(low) or not _number(high) or low > high:
        raise CardRefused(f"the row {item['benchmark']!r} in {path} needs change_low and change_high in points, "
                          "with change_low no larger than change_high")
    return Row(item["benchmark"], n, float(base), float(abliterated), float(low), float(high))


def _experts(config, path):
    total = 0
    for key in MOE_KEYS:
        count = config.get(key) or 0
        if not isinstance(count, int) or isinstance(count, bool):
            raise CardRefused(f"{path} has {key} that is not a whole number")
        total = max(total, count)
    return total


def facts_from_folder(folder, licence, licence_link=None):
    """The facts a saved model folder states, read from its files. Nothing is fetched and nothing is guessed."""
    folder = Path(folder)
    abliteration = _json_file(folder / "abliteration.json", required=True)
    base_id = abliteration.get("model")
    if not isinstance(base_id, str):
        raise CardRefused(f"{folder / 'abliteration.json'} names no base model, so the card cannot name its base")
    config = _json_file(folder / "config.json", required=True)
    model_type = config.get("model_type")
    if not isinstance(model_type, str):
        raise CardRefused(f"{folder / 'config.json'} has no model_type")
    tokenizer = _json_file(folder / "tokenizer_config.json", required=False) or {}
    template = ""
    if tokenizer.get("chat_template"):
        template += json.dumps(tokenizer["chat_template"], ensure_ascii=False)
    jinja = folder / "chat_template.jinja"
    if jinja.is_file():
        template += jinja.read_text(encoding="utf-8")
    if not any(folder.glob("*.safetensors")):
        raise CardRefused(f"there are no .safetensors weights in {folder}, so the card cannot describe them")
    hub = _json_file(folder / "base-hub.json", required=False) or {}
    languages = hub.get("languages")
    if languages is not None and (not isinstance(languages, list) or not all(isinstance(x, str) for x in languages)):
        raise CardRefused(f"{folder / 'base-hub.json'} needs languages as a list of codes")
    results = _json_file(folder / "results.json", required=False)
    sections = _sections(results, folder / "results.json") if results is not None else None
    facts = Facts(
        base_id=base_id, licence=licence, model_type=model_type, experts=_experts(config, folder / "config.json"),
        custom_code=bool(config.get("auto_map")), chat_template=bool(template),
        thinking="enable_thinking" in template, safetensors=True,
        licence_name=hub.get("licence_name"), licence_title=hub.get("licence_title"), licence_link=licence_link,
        languages=tuple(languages) if languages else None, sections=sections)
    _check_facts(facts)
    return facts


def scrub(value):
    """A copy of a result file safe to publish (Q-820): machine keys dropped, machine paths and GPU names replaced.

    Returns the copy and how many entries were removed or replaced. Counts, versions and intervals are kept.
    """
    removed = 0
    if isinstance(value, dict):
        clean = {}
        for key, item in value.items():
            if str(key).lower() in MACHINE_KEYS:
                removed += 1
                continue
            copy, count = scrub(item)
            removed += count
            clean[key] = copy
        return clean, removed
    if isinstance(value, list):
        items = []
        for item in value:
            copy, count = scrub(item)
            removed += count
            items.append(copy)
        return items, removed
    if isinstance(value, str) and (_MACHINE_PATH.search(value) or _GPU.search(value)):
        return REMOVED, 1
    return value, 0


def write_folder(folder, licence, licence_link=None):
    """Write `README.md` into the saved folder, and a scrubbed `artefacts/results.json` when results exist.

    Returns the paths written and the number of entries scrubbed from the public copy of the results.
    """
    folder = Path(folder)
    facts = facts_from_folder(folder, licence, licence_link)
    text = build(facts)
    written = [folder / "README.md"]
    with atomic_write(written[0]) as handle:
        handle.write(text)
    removed = 0
    if (folder / "results.json").is_file():
        clean, removed = scrub(_json_file(folder / "results.json", required=True))
        target = folder / "artefacts" / "results.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write(target) as handle:
            handle.write(json.dumps(clean, indent=2, sort_keys=True) + "\n")
        written.append(target)
    return written, removed


def main(argv=None):
    """`senbonzakura card --from FOLDER --base-licence ID`: write the card and its public results beside the weights."""
    parser = argparse.ArgumentParser(prog=f"{PROG} card", description=(
        "Write the model card for a saved edit. Its name, tags and text come from the folder's own facts, and it "
        "is refused, with the reason, when it would break a copy or disclosure rule."))
    parser.add_argument("--from", dest="source", required=True, metavar="FOLDER",
                        help="the saved model folder, holding abliteration.json, config.json and the weights")
    parser.add_argument("--base-licence", dest="licence", required=True,
                        help="the base model's licence id: apache-2.0, or other (then base-hub.json names it)")
    parser.add_argument("--base-licence-link", dest="licence_link", default=None,
                        help="where the base model's licence text can be read, if it has a public address")
    args = parser.parse_args(argv)
    try:
        written, removed = write_folder(args.source, args.licence, args.licence_link)
    except CardRefused as error:
        print(f"card refused: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"card not written: {error.filename or args.source} ({type(error).__name__}: {error})",
              file=sys.stderr)
        return 2
    for path in written:
        print(f"wrote {path}")
    if removed:
        print(f"scrubbed {removed} machine path, GPU or key entries from the public copy of the results")
    return 0
