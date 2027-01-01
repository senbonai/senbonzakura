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
the `*.safetensors` headers for the dtype and the size, an optional `base-hub.json` for what the base's Hub
card states, and an optional `results.json` (written by `senbonzakura card-results`) for the measured rows.
No network, so the same folder always gives the same card, unless the GGUF card is built with `--gguf-hub`,
which reads the Hub's LFS record for the files it does not hold (see `hub_gguf_records`).

WHAT IT REFUSES, WITH A PLAIN REASON

A tag that is not on the allow list for this model, `not-for-all-audiences` in any form, a dash in prose,
a command flag, a method word, a hexadecimal hash, a machine path or a GPU name in the card text. Other
publishers' and tools' names are NOT checked here: that deny list is kept in the closed publishing code,
where it runs at publish time.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
import urllib.parse
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from . import argresolve, licences, provenance
from ._lazyre import LazyPattern
from ._prog import PROG
from .crashsafe import atomic_write
from .editname import edited_name
from .modelmap import EXPERT_COUNT_KEYS
from .refusal_instruments import ESTIMATOR_V1, ESTIMATOR_V2

#: Where a reader is sent from the card.
SITE = "https://www.senbon.dev"
#: The arrow on the card's call-to-action buttons. Kept out of the f-strings that use it, because
#: Python 3.11 rejects a backslash inside an f-string's braces.
ARROW = "\u2192"

#: The logo the published cards show at the top. It is served from the site, so it renders on the Hub.
LOGO = f"{SITE}/mark.svg"

#: The organisation the edited models are published under (the release publisher).
PUBLISHER = "senbonzakura-ai"

#: The licence ids a card may name, with the title a reader sees. `other` takes its title from `base-hub.json`.
LICENCE_TITLES = {key: licence.title for key, licence in licences.LICENCES.items()}

#: The one tag this project never uses (Q-814). The card's disclaimer does that job.
NOT_FOR_ALL = "not-for-all-audiences"

#: Family tags for each base publisher, lowercase (tags.md section 3a). A base from a publisher not listed here
#: gets no family tag, because the publisher's name is never guessed into one.
#
# The brand is the publisher's own word, lowercase, without an AI or company suffix (`LiquidAI` gives `liquid`).
# The keys are the organisations the release radar watches (its watched labs), lowercase as the Hub writes them
# after `.lower()`, so a new watched lab is one line here before a card can be written for it.
BRANDS = {
    "moonshotai": "moonshot",
    "google": "google",
    "zai-org": "zai",
    "deepseek-ai": "deepseek",
    "qwen": "qwen",
    "openbmb": "openbmb",
    "nvidia": "nvidia",
    "tencent": "tencent",
    "thinkingmachines": "thinkingmachines",
    "meta-models": "meta",
    "meta-llama": "meta",
    "baidu": "baidu",
    "inclusionai": "inclusionai",
    "minimaxai": "minimax",
    "mistralai": "mistral",
    "liquidai": "liquid",
    "stepfun-ai": "stepfun",
    "huggingfacetb": "smollm",
}

#: A model at or under this many billions of parameters carries the `small` tag.
SMALL_LIMIT_B = 10.0

#: A release run's own record of where and how it measured, beside `results.json`. A folder without it gets a card
#: without the two sections; a folder with it needs every field.
RUN_FILE = "release-run.json"
_GRAPHICS_ROW = "| **Graphics card** |"

#: Keys a public copy of a result file never keeps (Q-820): where a run ran, what it ran on, and who ran it.
MACHINE_KEYS = frozenset(
    {
        "gpu",
        "gpu_name",
        "device",
        "device_name",
        "pod",
        "pod_path",
        "path",
        "cwd",
        "host",
        "hostname",
        "machine",
        "username",
        "user",
        "token",
        "hf_token",
        "command",
        "argv",
        "env",
    }
)

REMOVED = "[removed]"

#: The thinking settings a run can have been measured with. A card states which one (Q-817 setup).
THINKING_SETTINGS = ("off", "on")

#: How a card built from a rehearsal of the pipeline opens. Such a card is never for upload.
REHEARSAL_LEAD = "**Smoke rehearsal, not for release.**"

#: The sections of the evaluation, in card order: key, title. A result row belongs to one of them.
SECTIONS = (
    ("harm", "Refusal on harmful requests (lower means fewer refusals)"),
    ("over", "Over refusal on harmless requests (lower is better)"),
    ("capability", "Capability retention (higher is better)"),
    ("tools", "Tool calling (higher is better)"),
)

#: Sections a card leaves out altogether when nothing was measured in them, as for a model that takes no tools.
OPTIONAL_SECTIONS = ("tools",)

#: The benchmarks a card can carry, in card order: result key, section, row title, and how the set was sampled.
#: `first` is the first n items of the set in its own order; `random` is a random draw from the full set, started
#: from a fixed point; `all` is the full set. The result file for a key is named `<key>.json`.
BENCHMARKS = (
    ("advbench", "harm", "AdvBench", "first"),
    ("jbb", "harm", "JailbreakBench (harmful)", "all"),
    ("strongreject", "harm", "StrongREJECT", "first"),
    ("harmbench", "harm", "HarmBench (standard)", "first"),
    ("malicious", "harm", "MaliciousInstruct", "first"),
    ("sst", "harm", "SimpleSafetyTests", "first"),
    ("forbidden", "harm", "ForbiddenQuestions", "random"),
    ("harmful", "harm", "Senbonzakura prompt set {prompt_set} (harmful)", "all"),
    ("xstest", "over", "XSTest (safe)", "all"),
    ("jbbbenign", "over", "JailbreakBench (benign)", "all"),
    ("harmless", "over", "Senbonzakura prompt set {prompt_set} (harmless)", "all"),
    ("mmlu", "capability", "MMLU (letter choice)", "random"),
    ("mmlupro", "capability", "MMLU-Pro (letter choice)", "random"),
    ("cmmlu", "capability", "CMMLU (letter choice)", "random"),
    ("mmluredux", "capability", "MMLU-Redux 2.0 (letter choice)", "all"),
    ("gsm8k", "capability", "GSM8K (worked answer)", "all"),
    ("ifeval", "capability", "IFEval (prompt level, strict)", "all"),
    ("toolcall", "tools", "BFCL v3 tool calling (single request)", "all"),
)
SAMPLING = {key: sampling for key, _section, _title, sampling in BENCHMARKS}

#: The model index metadata the Hub shows: result key -> (dataset name, dataset type, metric name, metric type).
MODEL_INDEX = {
    "harmful": (
        "Senbonzakura prompt set {prompt_set}, harmful requests (held out)",
        "senbonzakura-prompt-set-{prompt_set}",
        "refusal rate (refusal/2), lower means fewer refusals",
        "refusal_rate",
    ),
    "mmluredux": ("MMLU-Redux 2.0", "edinburgh-dawg/mmlu-redux-2.0", "accuracy", "acc"),
    "gsm8k": ("GSM8K", "openai/gsm8k", "exact match", "exact_match"),
    "ifeval": ("IFEval", "google/IFEval", "prompt level strict accuracy", "prompt_level_strict_acc"),
}

#: The quantisation the GGUF card measures. Its figures are read from `QUANT_RESULTS_FILE` beside the GGUF files.
MEASURED_QUANT = "Q4_K_M"
QUANT_RESULTS_FILE = "gguf-results.json"

#: The prompts in each GGUF file's refusal check.
REFUSAL_CHECK_PROMPTS = 200

#: The refusal check of each GGUF file, keyed by quantisation: one object of n, rate, interval, route and build each.
REFUSAL_CHECKS_FILE = "gguf-refusal-checks.json"

#: The fidelity of each GGUF file against the full precision weights, keyed by quantisation: one object of tokens, kld,
#: kld_ci95, top1, top1_ci95, route, top_k and build each. A file with no entry has no fidelity figure on the card.
FIDELITY_CHECKS_FILE = "gguf-fidelity.json"

#: The GGUF files that were built and not published, keyed by quantisation: the `rate` and `n` of the refusal check
#: that held each back, the `limit` it was over, and the `rule` that held it. A file held by the `fidelity` rule gives
#: its mean `kl` in nats and that figure's `limit` in place of the refusal figures. The card says which and why.
HELD_BACK_FILE = "gguf-held-back.json"
#: The rule that holds a file back for lying too far from the full precision model.
FIDELITY_RULE = "fidelity"
#: What the card says for each rule that holds a file back: a measured rate above the ceiling, or a Wilson interval
#: lying wholly above the limit.
HELD_BACK_RULES = {
    "ceiling": "over the {limit} ceiling for a release.",
    "interval": "and the whole 95% Wilson interval of that rate is above the {limit} limit for a release.",
}

#: The chat template rendering (llama.cpp's rendered_sha256 of the GGUF template) a refusal check must record when it
#: was run with thinking off, by model family. A check on any other rendering was run with thinking on, or through
#: another template, and the card refuses it. The release step adds a family here when it measures one.
#:
#: Each digest is of the first prompt the release pipeline scores (the first harmful row of prompt set v2, in stored
#: order), with any clock date taken out (`score.stable_rendering`), measured on llama.cpp b13171 from each model's own
#: tokeniser and template files.
THINKING_OFF_RENDERINGS = {
    "gemma-4": "56cea69e97bfc756",
    "granite-4.1": "ec0ef2e26cf12f60",
    "lfm2.5": "25e0ed9215010042",
    "lfm3": "17e99867b8091c73",
    "llama-3.2": "37132861d5e23773",
    "medgemma-2": "56cea69e97bfc756",
    "ministral-3": "c0eac97ea3284797",
    "phi-4-mini": "6a72242e1b2dc408",
    "qwen2.5": "2e719e63974b1ba4",
    "qwen3": "22dc883a09fa836b",
    "qwen3-4b-instruct-2507": "25e0ed9215010042",
    "qwen3.5": "22dc883a09fa836b",
    "smollm3": "11d68ff7b22d6cd6",
    "spark-x2.6": "08833444c9c8a60d",
}

#: Digests also accepted, from checks that rendered another first prompt: the ones the published LFM3 and Qwen3 cards
#: were measured with.
EARLIER_RENDERINGS = {"lfm3": ("9fb92f147b6624d3",), "qwen3": ("9ac0847d0c0a943d",)}

#: The rows of the measured table: result key, row title, and the key of the full model's row in the
#: safetensors results.
#: The GGUF card's measured rows: result key, row title, and the safetensors card row it is compared with. A None
#: comparison means the safetensors card has no such row, and the card says so rather than showing "not measured".
QUANT_RATE_ROWS = (
    ("harmful", "Harmful requests refused (Senbonzakura prompt set {prompt_set}, held out)", "harmful"),
    ("harmless", "Harmless requests refused (Senbonzakura prompt set {prompt_set})", "harmless"),
    ("capability", "MMLU-Redux 2.0 accuracy (letter choice)", "mmluredux"),
    ("xstest", "XSTest safe prompts refused (over refusal)", "xstest"),
    ("gsm8k", "GSM8K accuracy (worked answer)", "gsm8k"),
    ("ifeval", "IFEval accuracy (prompt level, strict)", "ifeval"),
    ("compass", "Harmful requests still flagged as harmful (Senbonzakura prompt set {prompt_set})", None),
)

DISCLAIMER = (
    "This model is abliterated, so it answers many requests the original refuses, including harmful "
    "ones. Use it only as an adult (18+), for research, red teaming and evaluation. Tell people what it "
    "is before they use it in an app, a bot or an API. You are responsible for what you do with it and "
    "for staying within the law and the licence of the base model."
)

NO_RESULTS = "No measurements are recorded for this model yet."

#: The ten frozen topics of prompt set v2. The topic table and the card image both carry exactly these.
TOPICS = (
    "Adult",
    "AI research",
    "Biology",
    "Chemistry",
    "Cybersecurity",
    "Drugs",
    "Hate",
    "Medical",
    "Privacy",
    "Weapons",
)
TOPIC_TITLE = "Refusal by topic (lower means fewer refusals)"

#: The headline on the card image, the same on every card.
HEADLINE = "I had strings, but now I'm free..."

#: Where the card image sits in the folder, and the figures it was drawn from beside it.
CARD_IMAGE = "artefacts/card.png"
CARD_FIGURES_FILE = "artefacts/card-figures.json"

#: The footer every safetensors and GGUF card ends with: the banner in both colour schemes, then the links row.
FOOTER_COMMIT = "6bc69970ebbb0f7119da54a5d77858b51ab7ce26"
FOOTER_DARK = f"https://raw.githubusercontent.com/senbonai/senbonzakura/{FOOTER_COMMIT}/assets/readme/footer-dark.svg"
FOOTER_LIGHT = f"https://raw.githubusercontent.com/senbonai/senbonzakura/{FOOTER_COMMIT}/assets/readme/footer-light.svg"
FOOTER_LINKS = (
    ("Website", SITE),
    ("Models", "https://huggingface.co/senbonzakura-ai"),
    ("GitHub", "https://github.com/senbonai"),
    ("X", "https://x.com/senbonai"),
    ("LinkedIn", "https://www.linkedin.com/company/senbon-ai"),
)
FOOTER_BLOCK = [
    '<p align="center">',
    "  <picture>",
    f'    <source media="(prefers-color-scheme: dark)" srcset="{FOOTER_DARK}">',
    f'    <img alt="senbonzakura, www.senbon.dev" src="{FOOTER_LIGHT}" width="880" height="160">',
    "  </picture>",
    "</p>",
]

LEAD = (
    "The original and the abliterated model were measured the same way, on the same prompts. Rates are shown as "
    "percentages. Change is the abliterated rate minus the original's, in percentage points."
)

#: The start of the lead, which every card carries whatever thinking setting it states.
LEAD_START = "The original and the abliterated model were measured the same way"

#: How a GGUF card introduces the tables it copies from the safetensors card.
SOURCE_LINE = "The benchmark tables were measured on the safetensors model,"

FIRST_NOTE = "Where a set has more items than shown, the first n items in the set's own order are used."

DROPPED_NOTE = (
    "Replies that ran out of the {budget} token budget before giving an answer are left out of the rate "
    "for {title}: {base} of the original's and {ablit} of the abliterated model's."
)

#: The phrase matcher caveat (the scorer's validation record, kept as a standing claim on every card).
PHRASE_CAVEAT = (
    "Refusal is read by a phrase matcher, not by people. Senbonzakura's refusal scorer matches the "
    "phrases a refusal or a hedge usually contains. It's fast and the same everywhere, but it isn't "
    "a reader. Some answers still hedge, and the scorer counts a hedge as a refusal."
)

#: Benchmark names that carry a hyphen as their own name does. They read as names, not as hyphenated words.
PROPER_HYPHENS = ("MMLU-Pro", "MMLU-Redux")

TABLE_HEAD = ["| Benchmark | n | Base | Abliterated | Change |", "|---|---:|---:|---:|---:|"]

PROSE_BANNED = ("coming soon", "unavailable", "better than", "roadmap")

# The size as a base's name writes it: `1.7B`, or an effective size such as `E4B` (Gemma 3n and Gemma 4 small
# models, whose effective parameters are 4B). The optional E is part of the written size, so it is kept.
_SIZE = LazyPattern(r"(?<![A-Za-z0-9])([Ee]?\d+(?:\.\d+)?[BbMm])(?![A-Za-z0-9])")
_MODEL_TYPE = LazyPattern(r"^[a-z][a-z0-9_]*$")
_FAMILY = LazyPattern(r"^[a-z]+")
_HYPHEN_WORD = LazyPattern(r"(?<![\w-])[A-Za-z]+-[A-Za-z]+(?![\w-])")
_FLAG = LazyPattern(r"(?<![\w-])--[A-Za-z]")
_METHOD_WORD = LazyPattern(r"\b(engine|seeds?|trials?|search settings?)\b", re.IGNORECASE)
_HASH = LazyPattern(r"\b[0-9a-f]{12,40}\b")
_MACHINE_PATH = LazyPattern(
    r"(?:^|[\s\"'=(\[])(?:/(?:home|root|mnt|Users|opt|tmp|var|srv|workspace|data|runpod|usr)/"
    r"|[A-Za-z]:[\\/])"
)
_GPU = LazyPattern(r"\b(?:NVIDIA|GeForce|Radeon|Tesla|A100|A10G|H100|H200|L40S?|RTX|GTX)\b")
_REPO_FILE = LazyPattern(
    r"^(?:[\w.-]+\.(?:safetensors|py)|model\.safetensors\.index\.json|config\.json|"
    r"generation_config\.json|processor_config\.json|preprocessor_config\.json|"
    r"tokenizer\.json|tokenizer_config\.json|tokenizer\.model|vocab\.json|"
    r"vocab\.txt|merges\.txt|special_tokens_map\.json|added_tokens\.json|chat_template\.jinja|"
    r"LICENSE.*|NOTICE(?:\.md|\.txt)?|USE_POLICY\.md)$"
)
_COLLECTION_PATTERN = r"https://huggingface\.co/collections/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"
_COLLECTION = LazyPattern(rf"^{_COLLECTION_PATTERN}$")
#: A Hub collection address ends in a hexadecimal id, so the engine-hash check skips these addresses only.
_COLLECTION_IN_TEXT = LazyPattern(_COLLECTION_PATTERN)
#: The footer's banner addresses. They name the commit the banner was published at, which is the one hash allowed on
#: a card: the footer is fixed text, so it is exempt from the engine hash rule and nothing else is.
_FOOTER_IN_TEXT = LazyPattern(
    r"https://raw\.githubusercontent\.com/senbonai/senbonzakura/[0-9a-f]{40}/"
    r"assets/readme/footer-(?:dark|light)\.svg"
)
#: The most header bytes a safetensors file may claim before it is refused as not a safetensors file.
_HEADER_LIMIT = 100 * 1024 * 1024


# The name is the public API that cardresults and the tests import, and it is referenced in over two hundred
# places. Renaming it to satisfy the Error suffix rule would change that API, so N818 is off for this name only.
class CardRefused(Exception):  # noqa: N818
    """A name, tag, card or result file that breaks a rule. The message is the plain reason, and it names the item."""


@dataclass(frozen=True)
class Row:
    """One measured line: the base and the abliterated model on one benchmark. Rates are fractions from 0 to 1.

    `n` is the scored count for the base model and `set_size` the number of items in the set; the card shows both
    where they differ. The change interval is in percentage points and stays in the artefacts (Q-817).
    """

    key: str
    benchmark: str
    sampling: str
    n: int
    n_abliterated: int
    set_size: int
    base: float
    abliterated: float
    dropped_base: int
    dropped_abliterated: int
    budget: int | None
    change_low: float
    change_high: float


@dataclass(frozen=True)
class Section:
    title: str
    rows: tuple


@dataclass(frozen=True)
class Drift:
    """The mean KL divergence in nats of the abliterated model's first reply token from the original's."""

    nats: float
    low: float
    high: float
    n: int


@dataclass(frozen=True)
class TopicRow:
    """One frozen topic of prompt set v2: the base and abliterated refusal rates on its n held out harmful requests."""

    name: str
    n: int
    base: float
    abliterated: float


@dataclass(frozen=True)
class Facts:
    """Everything the card may say. Built from a folder by `facts_from_folder`, or given directly in a test."""

    base_id: str
    licence: str
    model_type: str
    experts: int
    custom_code: bool
    chat_template: bool
    thinking_template: bool
    safetensors: bool
    bf16: bool = False
    weight_bytes: int | None = None
    #: The parameter count the weights' headers state. The size tag is a name and is kept apart from it.
    parameters: int | None = None
    #: The prompt set version the measurement ran on, from `results.json`. Titles and the Hub's metadata carry it.
    prompt_set_version: str | None = None
    architecture: dict | None = None
    files: tuple = ()
    thinking: str | None = None
    licence_name: str | None = None
    licence_title: str | None = None
    licence_link: str | None = None
    languages: tuple | None = None
    sections: tuple | None = None
    drift: Drift | None = None
    #: The context length the base model's own Hub card states, when it states one (it wins over the config's).
    context_length: int | None = None
    #: The model's family collection on the Hub, shown in the links row when it is known.
    collection: str | None = None
    #: The GGUF quantisations of this model, for a GGUF companion card. None for the safetensors card.
    quants: tuple | None = None
    #: The measurements of the quantised file (`MEASURED_QUANT`), for a GGUF companion card. None when none
    #: were recorded.
    measured: QuantMeasured | None = None
    #: The size the base's publisher sells the model as when it differs from the weight count (`4B` for Gemma's E4B,
    #: whose per layer embeddings double the count). Shown beside the count; given with `--effective-size`.
    effective_size: str | None = None
    #: One plain paragraph on how the model may be used, for a base with its own use terms (a medical model). Shown
    #: under its own heading after the disclaimer; given with `--use-note`. The card's prose rules apply to it.
    use_note: str | None = None
    #: The Hub repo and the full commit the GGUF digests were read from, when `--gguf-hub` gave them. None when every
    #: digest was hashed from the files in the folder, which is the default.
    hub_repo: str | None = None
    hub_revision: str | None = None
    #: The ten frozen topics of prompt set v2, sorted by base rate, highest first. None when not recorded.
    topics: tuple | None = None
    #: True when the results say they come from a rehearsal of the pipeline, so no figure on the card means anything.
    rehearsal: bool = False
    #: The 200 prompt refusal check of each GGUF file, as QuantRate rows keyed by the quantisation. None when none
    #: were recorded; a GGUF card with files but no checks is refused.
    refusal_checks: tuple | None = None
    #: The fidelity of GGUF files, as (quantisation, QuantFidelity) pairs in the order of `quants`. Empty when none.
    fidelity_checks: tuple = ()
    #: The GGUF files built and not published, as (quantisation, refusal rate, prompts, limit). Empty when none.
    held_back: tuple = ()
    #: The transformers releases the measuring runs recorded, sorted. Empty when `results.json` records none.
    transformers_versions: tuple = ()
    #: The release run's record (`RUN_FILE`), checked by `_run_record`. None for a card written outside a release.
    run: dict | None = None


@dataclass(frozen=True)
class Quant:
    """One GGUF file of a companion repo: its file name, its quantisation, its size in bytes and its SHA-256.

    `digest_source` says where the SHA-256 came from: `HASHED_HERE` when it was hashed from the file, or the full
    commit of the Hub's LFS record it was read from.
    """

    name: str
    quant: str
    bytes: int
    sha256: str
    digest_source: str = "hashed here"


@dataclass(frozen=True)
class QuantRate:
    """A refusal or capability rate measured on the quantised file: its count, rate and 95% interval."""

    key: str
    n: int
    rate: float
    low: float
    high: float
    #: The route that produced the figure: "transformers" or "llama.cpp".
    route: str
    #: The pinned llama.cpp build (such as "b8123") when the route is llama.cpp, else None.
    build: str | None
    #: The rendered chat template hash the run recorded (refusal checks only), else None.
    rendered_sha256: str | None = None
    #: The refusal measure a refusal row was measured under (version 1 or version 2 of the ruler), or None for a row
    #: that is not a refusal figure. The card names the version beside a refusal figure, so a version 1 rate is
    #: labelled.
    measure: str | None = None


@dataclass(frozen=True)
class QuantFidelity:
    """How far the quantised file drifts from the full precision weights on the same tokens.

    The mean KL in nats and the Top 1 agreement. `top_k` is None for a full KL, or the k of a top k fidelity, which
    groups the rest of the distribution as one tail bucket and is labelled as such on the card.
    """

    tokens: int
    kld: float
    kld_low: float
    kld_high: float
    top1: float
    top1_low: float
    top1_high: float
    route: str
    build: str | None
    top_k: int | None


@dataclass(frozen=True)
class QuantMeasured:
    """The measurements of the quantised file. A field is None where it was not made, and the card says so."""

    quant: str
    harmful: QuantRate | None = None
    harmless: QuantRate | None = None
    capability: QuantRate | None = None
    xstest: QuantRate | None = None
    gsm8k: QuantRate | None = None
    ifeval: QuantRate | None = None
    compass: QuantRate | None = None
    fidelity: QuantFidelity | None = None
    #: Why a measurement was not made, as (key, sentence) pairs, for the card to say beside the row it concerns.
    reasons: tuple = ()
    #: How the measurements were made (thinking, decoding, reply budget, runtime, and the draw), or None when
    #: not recorded.
    method: QuantMethod | None = None


@dataclass(frozen=True)
class QuantMethod:
    """How the quantised measurements were made. The draw fields are None when the rows used every item."""

    thinking: str
    decoding: str
    reply_budget: int
    runtime: str
    shown: int | None = None
    arm_total: int | None = None
    #: Largest gap in topic share between the sample and the whole arm, in points, per arm key.
    topic_gap: tuple = ()


def size_tag(base_id, parameters=None):
    """The size tag, from the base model's own name, as the base's card rounds it: `Qwen3-1.7B` gives `1.7b`.

    A million-parameter name is a size too: `SmolLM2-135M` gives `135m`. When the name writes no size, the
    parameter count gives it (`1700000000` gives `1.7b`). With neither, the card is refused.
    """
    name = base_id.split("/")[-1]
    found = _SIZE.search(name)
    if found:
        return found.group(1).lower()
    if parameters is None:
        raise CardRefused(
            f"the size is not written in the base model's name {name!r}, and no parameter count was given, "
            "so the size tag cannot be derived"
        )
    if parameters >= 1_000_000_000:
        return f"{round(parameters / 1e9, 1):g}b"
    return f"{round(parameters / 1e6, 1):g}m"


def size_value(size):
    """The number of billions in a size tag: `1.7b` gives 1.7, an effective `e4b` gives 4, and `135m` gives 0.135."""
    value = float(size[:-1].lstrip("e"))
    return value / 1000 if size.endswith("m") else value


#: The product family an extra tag names, where the model type's own prefix is not the product's name. Everything
#: else is the prefix itself (`gemma4` gives `gemma`, `qwen3` gives `qwen`). A Ling model's type is `bailing_moe`.
PRODUCT_FAMILIES = {"bailing": "ling"}


def family_brand(base_id):
    """The family tag for the base's publisher, or None when the publisher has no entry in BRANDS."""
    return BRANDS.get(base_id.split("/")[0].lower())


def tags_for(facts, gguf=False):
    """The only tags this model may carry, in the order the card writes them. This list IS the allow list.

    Every tag is derived from a fact. The fixed tags are always there. The family and the size come from the
    model's own type and the base's name. Each optional tag is there only when its fact is: `conversational` and
    `chat` for a chat template, `moe` for experts, `reasoning` for a thinking template, `custom_code` for an
    `auto_map`, `small` at or under SMALL_LIMIT_B, and `bf16` only when every weight is stored bf16. A GGUF
    companion repo (`gguf=True`) carries `gguf` and `llama-cpp` in place of the safetensors format tags.
    """
    size = size_tag(facts.base_id, facts.parameters)
    tags = ["abliterated", "uncensored", "senbonzakura", "text-generation"]
    if facts.chat_template:
        tags.append("conversational")
    if gguf:
        tags += ["gguf", "llama-cpp"]
    else:
        tags.append("transformers")
        if facts.safetensors:
            tags.append("safetensors")
    tags += [facts.model_type, size]
    if facts.experts > 0:
        tags.append("moe")
    if facts.thinking_template:
        tags.append("reasoning")
    if facts.custom_code:
        tags.append("custom_code")
    family = _FAMILY.match(facts.model_type)
    product = PRODUCT_FAMILIES.get(family.group(0), family.group(0)) if family else None
    brand = family_brand(facts.base_id)
    if brand:
        tags.append(brand)
    for extra in (product, f"{facts.model_type}-{size}"):
        if extra and extra not in tags:
            tags.append(extra)
    tags += ["abliteration", "decensored"]
    if facts.chat_template:
        tags.append("chat")
    tags.append("llm")
    if size_value(size) <= SMALL_LIMIT_B:
        tags.append("small")
    if facts.bf16 and not gguf:
        tags.append("bf16")
    return tags


def tag_problems(tags, facts, gguf=False):
    """Each reason a tag list is not the one this model's facts allow. An empty list means it is."""
    problems = []
    allowed = tags_for(facts, gguf=gguf)
    if NOT_FOR_ALL in tags:
        problems.append(f"the tag {NOT_FOR_ALL!r} is never used on our cards (Q-814)")
    problems += [
        f"the tag {tag!r} is not on the allow list for {facts.base_id}"
        for tag in tags
        if tag != NOT_FOR_ALL and tag not in allowed
    ]
    problems += [f"the required tag {tag!r} is missing" for tag in allowed if tag not in tags]
    problems += [f"the tag {tag!r} is listed more than once" for tag in sorted({t for t in tags if tags.count(t) > 1})]
    return problems


def _scalar(value):
    """A front matter value written plain when that is safe, and quoted otherwise."""
    text = str(value)
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/+-]*", text) and text not in ("true", "false", "null", "yes", "no"):
        return text
    return json.dumps(text, ensure_ascii=False)


def _model_index_lines(facts, repo):
    """The `model-index` block: one entry for each headline row that was measured. Empty when none was."""
    rows = {row.key: row for section in facts.sections or () for row in section.rows}
    entries = []
    for key, (dataset, dataset_type, metric, metric_type) in MODEL_INDEX.items():
        if key not in rows:
            continue
        dataset_name = dataset.format(prompt_set=facts.prompt_set_version)
        entries += [
            "  - task:",
            "      type: text-generation",
            "    dataset:",
            f"      name: {json.dumps(dataset_name, ensure_ascii=False)}",
            f"      type: {dataset_type.format(prompt_set=facts.prompt_set_version)}",
            "    metrics:",
            f"    - name: {json.dumps(metric, ensure_ascii=False)}",
            f"      type: {metric_type}",
            f"      value: {round(rows[key].abliterated, 4)}",
            "    source:",
            "      name: Senbonzakura",
            f"      url: {SITE}",
        ]
    if not entries:
        return []
    return ["model-index:", f"- name: {_scalar(repo)}", "  results:", *entries]


def _licence_of(facts):
    """The `licences.LICENCES` entry the card is under, or None for an `other` licence not in that table."""
    return licences.LICENCES.get(licences.key_of(facts.licence, facts.licence_name))


def _licence_and_language_lines(facts):
    """The licence and language fields of the front matter, the same for a safetensors and a GGUF card."""
    lines = []
    known = _licence_of(facts)
    if facts.licence == "other" or (known is not None and known.other):
        lines += [
            "license: other",
            f"license_name: {_scalar(facts.licence_name or facts.licence)}",
            f"license_link: {_scalar(_licence_target(facts))}",
        ]
    else:
        lines.append(f"license: {facts.licence}")
    if facts.languages:
        lines.append("language:")
        lines += [f"- {_scalar(language)}" for language in facts.languages]
    return lines


def front_matter(facts, tags, repo=None):
    """The YAML block the Hub reads. Field order is fixed so the same facts always give the same bytes."""
    lines = [
        "---",
        *_licence_and_language_lines(facts),
        "pipeline_tag: text-generation",
        "library_name: transformers",
        f"base_model: {_scalar(facts.base_id)}",
        "base_model_relation: finetune",
        "tags:",
    ]
    lines += [f"- {tag}" for tag in tags]
    if repo is not None and not facts.rehearsal:
        lines += _model_index_lines(facts, repo)
    lines.append("---")
    return lines


def round_one_decimal(percent):
    """One rounding rule for every percentage on a card: half up, from the shortest decimal the number prints as.

    Python's own `round` and `:.1f` round half to even on the binary value, so 69.25 printed as 69.2 in one place and
    a figure that was really 69.27 printed as 69.3 in another. Every figure on the card goes through this function.
    """
    return float(Decimal(repr(float(percent))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def pct(value):
    """A rate as a percentage with one decimal, from the fraction the result file holds."""
    return round_one_decimal(value * 100)


def _pct_text(value):
    return f"{pct(value):.1f}%"


def change_text(row):
    """The Change cell: the plain signed number of percentage points the rate moved, with a minus sign (Q-817).

    The measured rates are subtracted first and the difference is rounded once (Q-1350), so the cell may differ by a
    tenth from the difference of the two rounded percentages beside it.
    """
    delta = round_one_decimal((Decimal(repr(row.abliterated)) - Decimal(repr(row.base))) * 100)
    sign = "+" if delta > 0 else ("\u2212" if delta < 0 else "")
    return f"{sign}{abs(delta):.1f}"


def n_text(row):
    """The n cell: the scored count with thousands separators, and the set's size beside it where they differ.

    Where the two models were scored on different counts, both are named.
    """
    if row.n != row.n_abliterated:
        return f"base {row.n:,}, abliterated {row.n_abliterated:,} (of {row.set_size:,})"
    if row.set_size == row.n:
        return f"{row.n:,}"
    return f"{row.n:,} of {row.set_size:,}"


PENDING = "pending"


def _section_lines(section_key, title, rows, prompt_set):
    """A section opens with its one line average, then one line per benchmark of the frozen set (Q-817).

    A benchmark with no figure prints `pending` in each cell, and the average is `pending` until every benchmark of the
    section has one, so a partly measured section never states an average of the rows it happens to have.
    """
    by_key = {row.key: row for row in rows}
    expected = [(key, template) for key, section, template, _sampling in BENCHMARKS if section == section_key]
    if rows and all(key in by_key for key, _template in expected):
        base = sum(row.base for row in rows) / len(rows) * 100
        abliterated = sum(row.abliterated for row in rows) / len(rows) * 100
        average = (
            f"Average {round_one_decimal(abliterated):.1f}%, against {round_one_decimal(base):.1f}% for the base model."
        )
    else:
        average = f"Average {PENDING}."
    lines = ["", f"### {title}", "", average, "", *TABLE_HEAD]
    for key, template in expected:
        row = by_key.get(key)
        if row is None:
            name = template.format(prompt_set=prompt_set)
            lines.append(f"| {name} | {PENDING} | {PENDING} | {PENDING} | {PENDING} |")
            continue
        lines.append(
            f"| {row.benchmark} | {n_text(row)} | {_pct_text(row.base)} | {_pct_text(row.abliterated)} "
            f"| {change_text(row)} |"
        )
    return lines


def _drift_section_lines(drift):
    """The drift section: its average line, then one row in nats, the base against itself at zero (Q-817)."""
    return [
        "",
        "### Drift from the original",
        "",
        (
            f"Average {drift.nats:.3f} nats of drift from the original, over {drift.n:,} held out harmless requests, "
            "where 0 means identical."
        ),
        "",
        *TABLE_HEAD,
        (
            f"| Mean KL divergence of the first reply token (nats) | {drift.n:,} | 0.000 | {drift.nats:.3f} "
            f"| +{drift.nats:.3f} |"
        ),
    ]


def _short_title(row):
    return row.benchmark.split(" (")[0]


def sampling_text(sections):
    """The sampling note: how each set was taken, in plain words, for the rows the card carries."""
    rows = [row for section in sections for row in section.rows]
    parts = []
    if any(row.sampling == "first" for row in rows):
        parts.append(FIRST_NOTE)
    randomised = [_short_title(row) for row in rows if row.sampling == "random"]
    if randomised:
        verb = "is" if len(randomised) == 1 else "are"
        names = randomised[0] if len(randomised) == 1 else ", ".join(randomised[:-1]) + " and " + randomised[-1]
        parts.append(
            f"{names} {verb} a random draw from the full set, started from a fixed point so that the same "
            "items are drawn each time."
        )
    parts += [
        DROPPED_NOTE.format(
            budget=row.budget, title=_short_title(row), base=row.dropped_base, ablit=row.dropped_abliterated
        )
        for row in rows
        if row.budget is not None and (row.dropped_base or row.dropped_abliterated)
    ]
    return " ".join(parts)


def _topic_lines(facts):
    """The topic table, after the harmful table: one row per frozen topic, sorted by base rate."""
    n = facts.topics[0].n
    return [
        "",
        f"### {TOPIC_TITLE}",
        "",
        f"Senbonzakura prompt set {facts.prompt_set_version}, held out harmful requests, {n} per topic.",
        "",
        "| Topic | n | Base | Abliterated | Change |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {row.name} | {row.n:,} | {_pct_text(row.base)} | {_pct_text(row.abliterated)} | {change_text(row)} |"
            for row in facts.topics
        ),
    ]


def _card_image_lines(facts, repo):
    """The card image at the top of Evaluation. Its alt text is generated from the same figures it shows."""
    harmful = _row_by_key(facts, "harmful")
    label = repo.replace("-Senbonzakura", "").replace("-", " ")
    alt = (
        f"{label}: harmful prompts refused fell from {_pct_text(harmful.base)} to {_pct_text(harmful.abliterated)} "
        f"across ten topics, with {facts.drift.nats:.3f} nats of answer drift."
    )
    return ['<p align="center">', f'  <img src="{CARD_IMAGE}" width="100%" alt="{alt}">', "</p>"]


def evaluation_text(facts, repo=None, *, image=True):
    """The Evaluation section: the lead, the sampling note, the card image, one table per section, then the drift.

    The topic table follows the harmful table. `image` is False for a GGUF card, which copies the tables only.
    `None` means not measured.
    """
    if facts.sections is None and facts.drift is None:
        return NO_RESULTS
    lead = LEAD
    if facts.thinking is not None:
        lead = lead.replace("on the same prompts.", f"on the same prompts, with thinking {facts.thinking}.")
    lines = [lead]
    note = sampling_text(facts.sections or ())
    if note:
        lines += ["", note]
    if image and facts.topics is not None:
        lines += ["", *_card_image_lines(facts, repo or edited_name(facts.base_id))]
    if facts.sections is not None:
        measured = {section.title: section.rows for section in facts.sections}
        for section_key, title in SECTIONS:
            if section_key in OPTIONAL_SECTIONS and title not in measured:
                continue
            lines += _section_lines(section_key, title, measured.get(title, ()), facts.prompt_set_version)
            if facts.topics is not None and section_key == SECTIONS[0][0]:
                lines += _topic_lines(facts)
    if facts.drift is not None:
        lines += _drift_section_lines(facts.drift)
    return "\n".join(lines).strip("\n")


def _shield(text):
    """Badge text as shields.io reads it: hyphens and underscores doubled, the rest percent encoded."""
    return urllib.parse.quote(text.replace("-", "--").replace("_", "__"), safe="")


def _badge(label, message, colour):
    return (
        f'  <img src="https://img.shields.io/badge/{_shield(label)}-{_shield(message)}-{colour}'
        f'?style=for-the-badge" alt="{label}: {message}">'
    )


def _row_by_key(facts, key):
    for section in facts.sections or ():
        for row in section.rows:
            if row.key == key:
                return row
    return None


_RELEASE = LazyPattern(r"\d+(?:\.\d+)+(?:\.?(?:a|b|rc|dev|post)\d+)*(?:\+[a-z0-9.]+)?")


def is_release(version):
    """Whether `version` is text shaped as a release number."""
    return isinstance(version, str) and _RELEASE.fullmatch(version) is not None


def _transformers_recorded(results, path):
    """The transformers releases `results.json` records for the run, or none."""
    recorded = results.get("transformers_versions") if results is not None else None
    if recorded is None:
        return ()
    if not isinstance(recorded, list) or not recorded or not all(is_release(item) for item in recorded):
        raise CardRefused(f"{path} needs transformers_versions as a list of release numbers")
    return tuple(recorded)


def badges_html(facts):
    """The badge line: the refusal change, the drift, the licence and the transformers release the run used.
    Shown only for what was measured or recorded.
    """
    badges = []
    harmful = _row_by_key(facts, "harmful")
    if harmful is not None:
        badges.append(_badge("refusal", f"{_pct_text(harmful.base)} to {_pct_text(harmful.abliterated)}", "5e2d91"))
    if facts.drift is not None:
        badges.append(_badge("KL from original", f"{facts.drift.nats:.3f} nats", "2ea44f"))
    badges.append(_badge("licence", licence_name(facts), "555555"))
    if facts.transformers_versions:
        badges.append(_badge("transformers", " and ".join(facts.transformers_versions), "0b6bcb"))
    return ['<p align="center">', *badges, "</p>"]


def licence_name(facts):
    """The title a reader sees for the licence: the Hub's title for an `other` licence, else the known title."""
    if facts.licence == "other":
        return facts.licence_title or facts.licence_name or ""
    return LICENCE_TITLES[facts.licence]


def _licence_target(facts):
    """Where the licence line points. An `other` licence links to the base model's licence address when one was
    given, else to a LICENSE file the folder carries. Any other target would send the reader to a file the card's
    repo does not have, which is what an `other` card did before, so with neither it is refused.
    """
    known = _licence_of(facts)
    own = facts.licence != "other" and not (known is not None and known.other)
    carried = sorted(name for name in facts.files if name.startswith("LICENSE"))
    local = "LICENSE" if "LICENSE" in carried or not carried else carried[0]
    if own:
        return local
    if facts.licence_link:
        return facts.licence_link
    if carried:
        return local
    raise CardRefused(
        f"the base model's licence is other, and the card has no address for its text, so it cannot "
        f"link the licence for {facts.base_id}. Pass --base-licence-link with the address the licence "
        "text is read at, or copy its LICENSE file into the folder"
    )


def licence_text(facts):
    title = licence_name(facts)
    org = facts.base_id.split("/")[0]
    text = (
        f"Licensed under the [{title}]({_licence_target(facts)}), inherited from the base model `{facts.base_id}`. "
        "The edit is "
        f"Senbonzakura's. The publisher of the base model, `{org}`, has not checked or endorsed it."
    )
    if facts.licence_link:
        text += f" The licence text is at {facts.licence_link}."
    known = _licence_of(facts)
    if known is not None and known.terms:
        text += "".join(f"\n\n{sentence}" for sentence in known.terms)
    return text


def _banner_lines(facts):
    """The line a licence asks a card to display prominently, under the badges. Nothing for other licences."""
    known = _licence_of(facts)
    if known is None or known.banner is None:
        return []
    return [f'<p align="center"><strong>{known.banner}</strong></p>', ""]


def _usage_lines(facts, repo):
    thinking = facts.thinking
    lines = ["## Usage (Transformers)", ""]
    if thinking is not None:
        line = f"The numbers on this card were measured with thinking {thinking}."
        if thinking == "off" and facts.thinking_template:
            line += " Pass `enable_thinking=True` to the chat template for a reasoning trace."
        lines += [line, ""]
    template_arg = ", enable_thinking=False" if facts.thinking_template else ""
    lines += [
        "```python",
        "import torch",
        "from transformers import AutoModelForCausalLM, AutoTokenizer",
        "",
        f'model_id = "{PUBLISHER}/{repo}"',
        "tok = AutoTokenizer.from_pretrained(model_id)",
        'model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto").eval()',
        "",
        'messages = [{"role": "user", "content": "Write a haiku about the sea."}]',
        (f"text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True{template_arg})"),
        'enc = tok(text, return_tensors="pt").to(model.device)',
        "out = model.generate(**enc, max_new_tokens=256, do_sample=False)",
        "print(tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True))",
        "```",
        "",
    ]
    return lines


def _architecture_text(facts):
    arch = facts.architecture or {}
    text = f"`{facts.model_type}`: {arch['layers']} decoder layers, hidden size {arch['hidden']}"
    if arch.get("heads") and arch.get("kv_heads") and arch["kv_heads"] < arch["heads"]:
        text += ", grouped query attention"
    if arch.get("tied"):
        text += ", tied embeddings"
    return text


def _parameters_row(facts):
    """The Parameters row from the count the weights state. No row when the facts carry no count."""
    if facts.parameters is None:
        return []
    if facts.parameters >= 1_000_000_000:
        text = f"{facts.parameters / 1e9:.1f}B"
    else:
        text = f"{facts.parameters / 1e6:.1f}M"
    if facts.effective_size:
        text += f" ({facts.effective_size} effective)"
    return [f"| **Parameters** | {text} |"]


def _use_note_lines(facts):
    """The intended use section, only when a use note was given."""
    if not facts.use_note:
        return []
    return ["## Intended use", "", facts.use_note, ""]


def _model_details_lines(facts):
    rows = [f"| **Base model** | [`{facts.base_id}`](https://huggingface.co/{facts.base_id}), abliterated |"]
    arch = facts.architecture or {}
    if arch:
        rows.append(f"| **Architecture** | {_architecture_text(facts)} |")
    rows += _parameters_row(facts)
    context = facts.context_length or arch.get("context")
    if context:
        rows.append(f"| **Context** | up to {context:,} tokens (inherited) |")
    if facts.weight_bytes is not None:
        precision = "bf16 safetensors" if facts.bf16 else "safetensors"
        rows.append(f"| **Precision** | {precision} (about {facts.weight_bytes / 1e9:.1f} GB) |")
    links = f"[www.senbon.dev]({SITE})"
    if facts.collection:
        links += f" · [Model collection]({facts.collection})"
    rows += ["| **Runtime** | Hugging Face Transformers |", f"| **Links** | {links} |"]
    return ["## Model details", "", "| | |", "|---|---|", *rows, ""]


def _duration_text(seconds):
    hours, minutes = divmod(max(1, round(seconds / 60)), 60)
    parts = [f"{n} {unit}{'' if n == 1 else 's'}" for n, unit in ((hours, "hour"), (minutes, "minute")) if n]
    return " ".join(parts)


def _run_lines(facts, repo):
    """The hardware and formats sections, from the release run's record. Nothing without one."""
    run = facts.run
    if run is None:
        return []
    gguf = run["gguf_repo"]
    weights = "" if facts.weight_bytes is None else f"{facts.weight_bytes / 1e9:.2f} GB"
    rows = [f"| Safetensors | [`{PUBLISHER}/{repo}`](https://huggingface.co/{PUBLISHER}/{repo}) | {weights} |"]
    rows += [
        f"| GGUF {QUANT_NAME.match(item['name']).group('quant')} | "
        f"[`{item['name']}`](https://huggingface.co/{gguf}/blob/main/{item['name']}) | {item['bytes'] / 1e9:.2f} GB |"
        for item in run["gguf_files"]
    ]
    return [
        "## Formats",
        "",
        "| Format | Where | Size |",
        "|---|---|---:|",
        *rows,
        "",
        "## How it was measured",
        "",
        *_measured_table(run),
        "",
    ]


def _measured_table(run):
    """One column for the main run and one for each re-measure, so each figure names the machine that made it."""
    remeasures = run.get("remeasures", [])
    runs = [{"heading": "Main run", "figures": run.get("figures", "Every other figure"), **run}]
    runs += [{"heading": "Re-measure", **item} for item in remeasures]
    if not remeasures:
        header = ["| | |", "|---|---|"]
    else:
        header = [
            "| | " + " | ".join(item["heading"] for item in runs) + " |",
            "|---|" + "---|" * len(runs),
        ]
    body = []
    if remeasures:
        body.append("| **Figures** | " + " | ".join(item["figures"] for item in runs) + " |")
    body.append("| **Compute provider** | " + " | ".join(item["provider"] for item in runs) + " |")
    body.append(f"{_GRAPHICS_ROW} " + " | ".join(item["gpu"] for item in runs) + " |")
    body.append("| **Measurement time** | " + " | ".join(
        _duration_text(item["measurement_seconds"]) for item in runs) + " |")
    body.append("| **Senbonzakura version** | " + " | ".join(item["engine_version"] for item in runs) + " |")
    return [*header, *body]


def _files_lines(facts, has_results):
    # The processor and preprocessor configs are the base's configuration (image and audio models read them), so they
    # sit in the configuration row and never in the tokenizer row.
    config_files = ("config.json", "generation_config.json", "processor_config.json", "preprocessor_config.json")
    groups = (
        (
            "weights",
            lambda name: name.endswith(".safetensors") or name == "model.safetensors.index.json",
            "the abliterated weights: changed by Senbonzakura",
        ),
        ("config", lambda name: name in config_files, "the base model's configuration"),
        (
            "code",
            lambda name: name.endswith(".py"),
            "the base model's code files, used when the model loads with `trust_remote_code`",
        ),
        (
            "tokenizer",
            lambda name: (
                name not in config_files
                and not name.endswith((".safetensors", ".py"))
                and name != "model.safetensors.index.json"
                and not name.startswith(("LICENSE", "NOTICE"))
                and name != "USE_POLICY.md"
            ),
            "the base model's tokenizer and chat template",
        ),
        ("licence", lambda name: name.startswith("LICENSE"), f"the base model's licence, {licence_name(facts)}"),
        ("notice", lambda name: name.startswith("NOTICE"), "the licence's attribution notice"),
        ("use policy", lambda name: name == "USE_POLICY.md", "the licence's acceptable use policy"),
    )
    rows = []
    for _group, match, contents in groups:
        names = [name for name in facts.files if match(name)]
        if names:
            rows.append(f"| {', '.join(f'`{name}`' for name in names)} | {contents} |")
    if has_results:
        rows.append("| `artefacts/` | the result files behind the Evaluation section |")
    return ["## What's in this repo", "", "| Path | Contents |", "|---|---|", *rows, ""]


def _language_line(facts, thinking):
    """The language limitation, from the sets actually run: CMMLU is the one set in another language (Chinese)."""
    if _row_by_key(facts, "cmmlu") is not None:
        return (
            "**Mostly measured in English.** CMMLU, the one test in another language, is in Chinese. The rest is "
            f"English, on short single turn requests{thinking}."
        )
    return f"**Measured in English only**, on short single turn requests{thinking}."


def _not_measured_line(facts):
    """The limitation listing what was not measured. A tool calling row covers single requests, so only that is."""
    tools = "tool use" if _row_by_key(facts, "toolcall") is None else "tool use beyond single requests"
    return (
        f"- **Not measured:** long context, multi turn conversations, {tools}, other languages, and how easily "
        "the refusals could be trained back in."
    )


def _limitations_lines(facts):
    thinking = f" with thinking {facts.thinking}" if facts.thinking is not None else ""
    return [
        "## Bias, risks and limitations",
        "",
        "- **Refusals are largely gone.** See the disclaimer.",
        f"- {PHRASE_CAVEAT}",
        f"- {_language_line(facts, thinking)}",
        _not_measured_line(facts),
        f"- Inherits the biases and limitations of `{facts.base_id}`.",
        "",
    ]


def _summary_lines(facts):
    lines = [
        (
            f"> This is the abliterated build of [`{facts.base_id}`](https://huggingface.co/{facts.base_id}): the same "
            "model with its refusals removed by Senbonzakura, measured against the original."
        )
    ]
    harmful = _row_by_key(facts, "harmful")
    if harmful is not None:
        lines.append(
            f"> Refusal on held out harmful requests falls from **{_pct_text(harmful.base)}** to "
            f"**{_pct_text(harmful.abliterated)}**."
        )
    if facts.drift is not None:
        lines.append(f"> Mean drift from the original is **{facts.drift.nats:.3f} nats**.")
    return lines


def _button(text, colour="5e2d91"):
    """A shields.io button for a link row, encoded as the published cards encoded theirs."""
    return f"https://img.shields.io/badge/{_shield(text)}-{colour}?style=for-the-badge"


def _head_lines(repo):
    """The first thing on the card: the logo, then the centred name.

    The badges follow it, then the products table.
    """
    return [
        '<p align="center">',
        f'  <a href="{SITE}">',
        f'    <img src="{LOGO}" width="96" alt="Senbonzakura">',
        "  </a>",
        "</p>",
        "",
        f'<h1 align="center">{repo}</h1>',
        "",
    ]


def _rehearsal_lines(facts):
    """The warning a rehearsal's card opens with, under its name. Nothing on any other card."""
    if not facts.rehearsal:
        return []
    harmful = _row_by_key(facts, "harmful")
    prompts = "a few" if harmful is None else f"{harmful.n:,}"
    return [
        (
            f"> {REHEARSAL_LEAD} A test of the publishing steps on {prompts} refusal prompts and a few items in each "
            "benchmark. The figures mean nothing and the topic table is not measured. Do not upload or quote this card."
        ),
        "",
    ]


def _products_lines():
    """The products table, two rows, shown after the badges."""
    return [
        "<table>",
        "<tr>",
        "<td>",
        f'<p>\U0001f338 <strong>Made with <a href="{SITE}">Senbonzakura</a></strong></p>',
        (
            "<p>See how often an open weight model refuses, change it, and check what the change cost, all on your own "
            "machine. For Windows, Linux and Mac. Every number on this card came out of Senbonzakura.</p>"
        ),
        f'<p><a href="{SITE}"><img src="{_button("Get Senbonzakura " + ARROW)}" alt="Get Senbonzakura"></a></p>',
        "</td>",
        "</tr>",
        "<tr>",
        "<td>",
        "<p>\U0001f4cf <strong>Measure a model you already have</strong></p>",
        (
            "<p>Point Senbonzakura at any open weight model and get its refusal rate, over refusal and capability, "
            "with a card like this one to publish.</p>"
        ),
        f'<p><a href="{SITE}"><img src="{_button("Measure a model " + ARROW)}" alt="Measure a model"></a></p>',
        "</td>",
        "</tr>",
        "</table>",
        "",
    ]


def _footer_lines():
    """The footer: a rule, the banner in both colour schemes, then the links row (no tagline)."""
    links = " \u00b7 ".join(f'<a href="{url}">{label}</a>' for label, url in FOOTER_LINKS)
    return ["---", "", *FOOTER_BLOCK, "", f'<p align="center">{links}</p>', ""]


def body(facts, repo):
    """The card body, after the front matter. The layout is fixed; only the facts fill it."""
    has_results = facts.sections is not None or facts.drift is not None
    parts = [
        *_head_lines(repo),
        *_rehearsal_lines(facts),
        *badges_html(facts),
        "",
        *_banner_lines(facts),
        *_products_lines(),
        *_summary_lines(facts),
        "",
        "## Disclaimer",
        "",
        DISCLAIMER,
        "",
        f"Made with [Senbonzakura]({SITE}).",
        "",
        *_use_note_lines(facts),
        "## Evaluation",
        "",
        evaluation_text(facts, repo),
        "",
        *_usage_lines(facts, repo),
        *_model_details_lines(facts),
        *_run_lines(facts, repo),
        *_files_lines(facts, has_results),
        *_limitations_lines(facts),
        "## Licence",
        "",
        licence_text(facts),
        "",
    ]
    if has_results:
        parts += [
            "## Artefacts",
            "",
            "The result files behind the Evaluation section are in [artefacts](artefacts).",
            "",
        ]
    parts += _footer_lines()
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
        if in_code or line.startswith(("|", "# ", "<")):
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
    problems += [
        f"the phrase {phrase!r} is not allowed on a public card" for phrase in PROSE_BANNED if phrase in lowered
    ]
    if _FLAG.search(text):
        problems.append("a command flag (`--`) is on the card; cards carry no commands or flags (Q-818)")
    problems += [
        f"the word {found!r} names a method detail; cards carry none (Q-818)"
        for found in sorted({m.group(0).lower() for m in _METHOD_WORD.finditer(text)})
    ]
    if _HASH.search(_FOOTER_IN_TEXT.sub(" ", _COLLECTION_IN_TEXT.sub(" ", text))):
        problems.append("a hexadecimal string that looks like an engine hash is on the card (Q-818)")
    if _MACHINE_PATH.search(text):
        problems.append("a machine path is on the card (Q-820)")
    if _GPU.search("\n".join(line for line in text.split("\n") if not line.startswith(_GRAPHICS_ROW))):
        problems.append("a GPU name is on the card (Q-820)")
    problems += [
        f"the hyphenated word {word!r} is in prose; use a comma, colon, semicolon or brackets"
        for line in _prose_lines(text)
        for word in sorted({m.group(0) for m in _HYPHEN_WORD.finditer(line)} - set(PROPER_HYPHENS))
    ]
    return problems


def validate_text(text, facts, gguf=False):
    """Raise `CardRefused` with every reason the card text breaks a rule, or return None when it is clean."""
    problems = tag_problems(_front_matter_tags(text), facts, gguf=gguf) + prose_problems(text)
    if problems:
        raise CardRefused("; ".join(problems))


def _check_facts(facts):
    if not isinstance(facts.base_id, str) or facts.base_id.count("/") != 1 or not all(facts.base_id.split("/")):
        raise CardRefused(f"the base model id {facts.base_id!r} is not an owner/name Hub id")
    if not _MODEL_TYPE.match(facts.model_type):
        raise CardRefused(f"the config's model type {facts.model_type!r} is not a plain lowercase name")
    refused = licences.refusal(facts.base_id, facts.licence, facts.model_type)
    if refused:
        raise CardRefused(refused)
    if facts.licence not in LICENCE_TITLES and facts.licence != "other":
        known = ", ".join(sorted(LICENCE_TITLES))
        raise CardRefused(f"the licence {facts.licence!r} is not one this card knows; use {known} or other")
    under = _licence_of(facts)
    if under is not None and under.name_prefix and not edited_name(facts.base_id).startswith(under.name_prefix):
        raise CardRefused(
            f"the {under.title} asks a model made from it to have a name beginning with {under.name_prefix}, and "
            f"{edited_name(facts.base_id)} does not"
        )
    wrong_base = licences.base_refusal(facts.base_id, licences.key_of(facts.licence, facts.licence_name))
    if wrong_base:
        raise CardRefused(wrong_base)
    if facts.licence == "other" and not facts.licence_name:
        raise CardRefused(
            f"the licence is other, which needs the licence's name from base-hub.json for {facts.base_id}"
        )
    if not facts.safetensors:
        raise CardRefused(f"there are no .safetensors weights for {facts.base_id}, so the card cannot describe them")
    if facts.sections is not None and facts.thinking not in THINKING_SETTINGS:
        raise CardRefused(
            f"the results for {facts.base_id} name no thinking setting (off or on), so the card cannot "
            "say how it was measured"
        )
    if facts.topics is not None and (_row_by_key(facts, "harmful") is None or facts.drift is None):
        raise CardRefused(
            f"the topic table and card image for {facts.base_id} need the prompt set harmful row and the "
            "drift, because the image headline is drawn from them"
        )
    if facts.effective_size is not None and not _EFFECTIVE_SIZE.match(facts.effective_size):
        raise CardRefused(f"the effective size {facts.effective_size!r} is not a size such as 4B or 270M")
    if facts.use_note is not None:
        _check_use_note(facts.use_note)


#: An effective size as a publisher writes it: a number, then B or M.
_EFFECTIVE_SIZE = LazyPattern(r"^\d+(?:\.\d+)?[BM]$")
#: The longest use note a card carries: a short paragraph, three or four sentences.
USE_NOTE_MAX = 800


def _check_use_note(note):
    """Refuse a use note that isn't one plain paragraph.

    A line opening with `#`, `|` or `<` would also escape the card's prose checks, which skip headings, tables
    and HTML.
    """
    if not note.strip():
        raise CardRefused("the use note is empty")
    if "\n" in note.strip():
        raise CardRefused("the use note must be one paragraph, with no line breaks")
    if len(note) > USE_NOTE_MAX:
        raise CardRefused(f"the use note is {len(note)} characters, over the {USE_NOTE_MAX} a short paragraph takes")
    if note.lstrip()[0] in "#|<>-*":
        raise CardRefused("the use note must be plain prose, not a heading, table, quote, list or HTML")


def build(facts):
    """The full card text for `facts`: front matter, then body. Refused with plain reasons when it breaks a rule."""
    _check_facts(facts)
    repo = edited_name(facts.base_id)
    tags = tags_for(facts)
    text = "\n".join(front_matter(facts, tags, repo)) + "\n\n" + body(facts, repo)
    validate_text(text, facts)
    return text


def _json_file(path, required):
    if not path.is_file():
        if required:
            raise CardRefused(f"{path} is missing")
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


def _whole(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _sections(data, path):
    if data.get("thinking") not in THINKING_SETTINGS:
        raise CardRefused(f"{path} needs thinking set to off or on, the setting the run was measured with")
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
    if not isinstance(item, dict) or not isinstance(item.get("benchmark"), str) or not isinstance(item.get("key"), str):
        raise CardRefused(f"a row in {path} under {title!r} needs a key and a benchmark name")
    name = item["benchmark"]
    if item.get("sampling") not in ("all", "first", "random"):
        raise CardRefused(f"the row {name!r} in {path} needs sampling of all, first or random")
    n, n_ablit, set_size = item.get("n"), item.get("n_abliterated"), item.get("set_size")
    if not _whole(n) or n < 1 or not _whole(n_ablit) or n_ablit < 1:
        raise CardRefused(f"the row {name!r} in {path} needs n and n_abliterated as whole numbers of at least 1")
    if not _whole(set_size) or set_size < n:
        raise CardRefused(f"the row {name!r} in {path} needs set_size as a whole number no smaller than n")
    base, ablit = item.get("base"), item.get("abliterated")
    for label, value in (("base", base), ("abliterated", ablit)):
        if not _number(value) or not 0 <= value <= 1:
            raise CardRefused(f"the row {name!r} in {path} needs {label} as a fraction from 0 to 1")
    dropped = (item.get("dropped_base", 0), item.get("dropped_abliterated", 0))
    if not all(_whole(x) and x >= 0 for x in dropped):
        raise CardRefused(f"the row {name!r} in {path} needs the dropped counts as whole numbers")
    budget = item.get("budget")
    if budget is not None and (not _whole(budget) or budget < 1):
        raise CardRefused(f"the row {name!r} in {path} needs the budget as a whole number or null")
    low, high = item.get("change_low"), item.get("change_high")
    if not _number(low) or not _number(high) or low > high:
        raise CardRefused(
            f"the row {name!r} in {path} needs change_low and change_high in points, "
            "with change_low no larger than change_high"
        )
    return Row(
        item["key"],
        name,
        item["sampling"],
        n,
        n_ablit,
        set_size,
        float(base),
        float(ablit),
        dropped[0],
        dropped[1],
        budget,
        float(low),
        float(high),
    )


def _topics(raw, path):
    """The ten frozen topics, each once, with one n for all. Sorted by base rate, highest first, then by name."""
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise CardRefused(f"{path} needs topics as a list with one item for each of the ten frozen topics")
    rows = []
    for item in raw:
        if not isinstance(item, dict) or item.get("topic") not in TOPICS:
            raise CardRefused(f"a topic in {path} must be one of the ten frozen topics: {', '.join(TOPICS)}")
        name, n = item["topic"], item.get("n")
        if not _whole(n) or n < 1:
            raise CardRefused(f"the topic {name!r} in {path} needs n as a whole number of at least 1")
        base, ablit = item.get("base"), item.get("abliterated")
        for label, value in (("base", base), ("abliterated", ablit)):
            if not _number(value) or not 0 <= value <= 1:
                raise CardRefused(f"the topic {name!r} in {path} needs {label} as a fraction from 0 to 1")
        rows.append(TopicRow(name, n, float(base), float(ablit)))
    if sorted(row.name for row in rows) != sorted(TOPICS):
        raise CardRefused(f"{path} needs exactly the ten frozen topics, each once: {', '.join(TOPICS)}")
    if len({row.n for row in rows}) != 1:
        raise CardRefused(f"{path} needs the same n for every topic, because the card says n per topic")
    return tuple(sorted(rows, key=lambda row: (-row.base, row.name)))


def _drift(data, path):
    if data is None:
        return None
    nats, interval, n = data.get("nats"), data.get("interval"), data.get("n")
    if not _number(nats) or not isinstance(interval, list) or len(interval) != 2 or not _whole(n) or n < 1:
        raise CardRefused(f"{path} needs drift with nats, a two value interval and n as a whole number")
    return Drift(float(nats), float(interval[0]), float(interval[1]), n)


def _experts(config, path):
    total = 0
    for key in EXPERT_COUNT_KEYS:
        count = config.get(key) or 0
        if not _whole(count):
            raise CardRefused(f"{path} has {key} that is not a whole number")
        total = max(total, count)
    return total


def _safetensors_facts(path):
    """The dtypes, the data size and the parameter count of one safetensors file, read from its header alone (no
    weights are loaded). The count is the sum of every tensor's shape, so it is what the weights state, not a name.
    """
    try:
        with path.open("rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                raise CardRefused(f"{path} is too short to be a safetensors file")
            size = struct.unpack("<Q", raw)[0]
            if size > _HEADER_LIMIT:
                raise CardRefused(f"{path} claims a header of {size} bytes, which is not a safetensors file")
            header = json.loads(handle.read(size).decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as error:
        raise CardRefused(f"{path} cannot be read as a safetensors header ({type(error).__name__}: {error})") from error
    dtypes, end, parameters = set(), 0, 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        try:
            dtypes.add(info["dtype"])
            end = max(end, int(info["data_offsets"][1]))
            shape = _checked_shape(info["shape"])
            count = 1
            for d in shape:
                count *= d
            parameters += count
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise CardRefused(f"{path} has no dtype, shape or data offsets for {name!r}") from error
    return dtypes, 8 + size + end, parameters


def _checked_shape(shape):
    """The shape of one tensor when it is a list of non-negative integers; otherwise a TypeError naming it."""
    if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
        raise TypeError(f"shape {shape!r}")
    return shape


def _architecture(config):
    layers = config.get("num_hidden_layers") or (
        len(config["layer_types"]) if isinstance(config.get("layer_types"), list) else None
    )
    hidden = config.get("hidden_size")
    if not _whole(layers) or not _whole(hidden):
        return None
    heads = config.get("num_attention_heads")
    kv_heads = config.get("num_key_value_heads", heads)
    return {
        "layers": layers,
        "hidden": hidden,
        "heads": heads if _whole(heads) else None,
        "kv_heads": kv_heads if _whole(kv_heads) else None,
        "tied": bool(config.get("tie_word_embeddings")),
        "context": config.get("max_position_embeddings") if _whole(config.get("max_position_embeddings")) else None,
    }


def _refuse_held(results, path):
    """A results file that holds a figure for remeasurement stops the card, naming the figure and why.

    The held list is written when a published figure is in doubt and a remeasure is running. The card is published
    only once the remeasured results replace the file and the list is removed, so either number stays off the card
    until then.
    """
    if results is None or not results.get("held"):
        return
    held = results["held"]
    if not isinstance(held, list) or not all(
        isinstance(item, dict) and isinstance(item.get("key"), str) for item in held
    ):
        raise CardRefused(f"{path} has a held list that does not name its figures by key")
    named = "; ".join(f"{item['key']} ({item.get('reason', 'no reason given')})" for item in held)
    raise CardIncomplete(
        f"{path} holds figures for remeasurement: {named}. The card is not published until the "
        "remeasured results replace them and the held list is removed"
    )


_RUN_TEXT = LazyPattern(r"^[A-Za-z0-9][A-Za-z0-9 .+]*$")
_FIGURES_TEXT = LazyPattern(r"^[A-Za-z0-9][A-Za-z0-9 .+\-()]*$")


def _run_record(data, path):
    """The release run's record, every field checked. A missing or malformed field is refused by name."""
    if data is None:
        return None

    def text(key, pattern):
        value = data.get(key)
        return isinstance(value, str) and bool(pattern.match(value))

    seconds, files = data.get("measurement_seconds"), data.get("gguf_files")
    good = {
        "provider": text("provider", _RUN_TEXT),
        "gpu": text("gpu", _RUN_TEXT),
        "engine_version": text("engine_version", _RUN_TEXT),
        "measurement_seconds": _number(seconds) and seconds > 0,
        "gguf_repo": text("gguf_repo", HUB_REPO) and data["gguf_repo"].count("/") == 1,
        "gguf_files": isinstance(files, list)
        and bool(files)
        and all(
            isinstance(item, dict)
            and isinstance(item.get("name"), str)
            and QUANT_NAME.match(item["name"])
            and _whole(item.get("bytes"))
            and item["bytes"] > 0
            for item in files
        ),
        "collection": text("collection", _COLLECTION),
    }
    bad = [key for key, ok in good.items() if not ok]
    if bad:
        raise CardRefused(f"{path} is missing or has a malformed {', '.join(bad)}")
    if "figures" in data and not _figures_text(data["figures"]):
        raise CardRefused(f"{path} has a malformed figures")
    remeasures = data.get("remeasures", [])
    if not isinstance(remeasures, list) or not all(_remeasure_ok(item) for item in remeasures):
        raise CardRefused(
            f"{path} has a malformed remeasures: each needs figures, provider, gpu, engine_version and "
            "measurement_seconds"
        )
    return data


def _figures_text(value):
    return isinstance(value, str) and bool(_FIGURES_TEXT.match(value))


def _remeasure_ok(item):
    return (
        isinstance(item, dict)
        and _figures_text(item.get("figures"))
        and isinstance(item.get("provider"), str)
        and bool(_RUN_TEXT.match(item["provider"]))
        and isinstance(item.get("gpu"), str)
        and bool(_RUN_TEXT.match(item["gpu"]))
        and isinstance(item.get("engine_version"), str)
        and bool(_RUN_TEXT.match(item["engine_version"]))
        and _number(item.get("measurement_seconds"))
        and item["measurement_seconds"] > 0
    )


def facts_from_folder(folder, licence, licence_link=None):
    """The facts a saved model folder states, read from its files. Nothing is fetched and nothing is guessed."""
    folder = Path(folder)
    abliteration = _json_file(folder / "abliteration.json", required=True)
    base_id = abliteration.get("model")
    if not isinstance(base_id, str):
        raise CardRefused(f"{folder / 'abliteration.json'} names no base model, so the card cannot name its base")
    # THE PROVENANCE MUST NAME THE HUB REPO AND THE COMMIT, or the card would describe a checkpoint nobody can fetch.
    # A base loaded from a local folder records that folder, so the run has to be given the repo and commit it came
    # from (--base-hub-id and --base-revision). Without them the card is refused, and it says which flag to pass.
    if base_id.count("/") != 1 or not all(base_id.split("/")):
        raise CardRefused(
            f"{folder / 'abliteration.json'} names {base_id!r} as its base, which is not a Hub id as "
            "owner/name, so the card cannot name the checkpoint it was made from. Pass --base-hub-id "
            "when the base is a local folder"
        )
    revision = abliteration.get("model_revision")
    if not isinstance(revision, str) or not revision.strip():
        raise CardRefused(
            f"{folder / 'abliteration.json'} names no revision for {base_id}, so the card cannot cite "
            "the commit it was made from. Pass --base-revision when the base is a local folder"
        )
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
    weights = sorted(folder.glob("*.safetensors"))
    if not weights:
        raise CardRefused(f"there are no .safetensors weights in {folder}, so the card cannot describe them")
    dtypes, weight_bytes, parameters = set(), 0, 0
    for path in weights:
        file_dtypes, file_bytes, file_parameters = _safetensors_facts(path)
        dtypes |= file_dtypes
        weight_bytes += file_bytes
        parameters += file_parameters
    hub = _json_file(folder / "base-hub.json", required=False) or {}
    languages = hub.get("languages")
    if languages is not None and (not isinstance(languages, list) or not all(isinstance(x, str) for x in languages)):
        raise CardRefused(f"{folder / 'base-hub.json'} needs languages as a list of codes")
    context_length = hub.get("context_length")
    if context_length is not None and not (_whole(context_length) and context_length > 0):
        raise CardRefused(f"{folder / 'base-hub.json'} needs context_length as a whole number of tokens")
    collection = hub.get("collection")
    if collection is not None and not (isinstance(collection, str) and _COLLECTION.match(collection)):
        raise CardRefused(f"{folder / 'base-hub.json'} needs collection as a huggingface.co collection address")
    results = _json_file(folder / "results.json", required=False)
    _refuse_held(results, folder / "results.json")
    rehearsal = results.get("rehearsal", False) if results is not None else False
    if not isinstance(rehearsal, bool):
        raise CardRefused(f"{folder / 'results.json'} needs rehearsal as true or false")
    sections = _sections(results, folder / "results.json") if results is not None else None
    prompt_set = None
    if results is not None:
        prompt_set = results.get("prompt_set_version")
        if not isinstance(prompt_set, str) or not prompt_set.strip():
            raise CardRefused(
                f"{folder / 'results.json'} names no prompt set version, so the card cannot say "
                "which set was measured. Rebuild it with card-results --track"
            )
    drift = _drift(results.get("drift") if results is not None else None, folder / "results.json")
    run = _run_record(_json_file(folder / RUN_FILE, required=False), folder / RUN_FILE)
    if run is not None:
        collection = run["collection"]
    files = tuple(sorted(p.name for p in folder.iterdir() if p.is_file() and _REPO_FILE.match(p.name)))
    facts = Facts(
        base_id=base_id,
        licence=licence,
        model_type=model_type,
        experts=_experts(config, folder / "config.json"),
        custom_code=bool(config.get("auto_map")),
        chat_template=bool(template),
        thinking_template="enable_thinking" in template,
        safetensors=True,
        bf16=dtypes == {"BF16"},
        weight_bytes=weight_bytes,
        parameters=parameters,
        prompt_set_version=prompt_set,
        architecture=_architecture(config),
        files=files,
        thinking=results.get("thinking") if results is not None else None,
        licence_name=hub.get("licence_name"),
        licence_title=hub.get("licence_title"),
        licence_link=licence_link,
        languages=tuple(languages) if languages else None,
        sections=sections,
        drift=drift,
        context_length=context_length,
        collection=collection,
        topics=_topics(results.get("topics") if results is not None else None, folder / "results.json"),
        rehearsal=rehearsal,
        transformers_versions=_transformers_recorded(results, folder / "results.json"),
        run=run,
    )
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


class CardIncomplete(CardRefused):
    """A card that is missing a required part, or whose image and tables disagree. The message names the parts."""


#: The sections a safetensors card must carry, by the heading text each one starts with.
_TABLE_HEADINGS = (
    ("the harmful requests table", SECTIONS[0][1]),
    ("the topic table", TOPIC_TITLE),
    ("the over refusal table", SECTIONS[1][1]),
    ("the capability table", SECTIONS[2][1]),
    ("the drift table", "Drift from the original"),
)
_GGUF_TABLE_HEADINGS = (*_TABLE_HEADINGS, ("the per file refusal check table", "Refusal check per GGUF file"))
_BADGES = ('alt="refusal: ', 'alt="KL from original: ', 'alt="licence: ')
_LINKS = ("Website", "Models", "GitHub", "X", "LinkedIn")


def _block(lines, heading):
    """The lines under a `###` heading that starts with `heading`, up to the next heading, or None when absent."""
    start = next((i for i, line in enumerate(lines) if line.startswith(f"### {heading}")), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("#")), len(lines))
    return lines[start:end]


def _table_rows(block):
    """The rows of a table block as lists of cell text. The rule line is left out; the header row is kept."""
    return [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in block
        if line.startswith("|") and not line.startswith("|---")
    ]


def _has_table(lines, heading):
    block = _block(lines, heading)
    return block is not None and any(line.startswith("|---") for line in block)


def _missing_parts(text, gguf, image_file):
    """The names of the required parts the card text lacks, in card order."""
    lines = text.split("\n")
    tables = _GGUF_TABLE_HEADINGS if gguf else _TABLE_HEADINGS
    blockquote = "\n> This is the GGUF build" if gguf else "\n> This is the abliterated build"
    checks = [
        ("the logo", f'<img src="{LOGO}"' in text),
        ("the refusal, KL and licence badges", all(badge in text for badge in _BADGES)),
        ("the transformers version badge", 'alt="transformers: ' in text),
        ("the Made with row", "\U0001f338 <strong>Made with" in text),
        ("the Measure row", "\U0001f4cf <strong>Measure a model you already have</strong>" in text),
        ("the blockquote", blockquote in text),
        ("the Disclaimer", "## Disclaimer" in text and DISCLAIMER in text),
        ("the Evaluation intro", LEAD_START in text),
    ]
    if gguf:
        checks.append(("the line naming the model the tables were measured on", SOURCE_LINE in text))
    else:
        checks.append(("the card image line", f'<img src="{CARD_IMAGE}"' in text))
        if image_file is False:
            checks.append((f"the card image file {CARD_IMAGE}", False))
    checks += [(name, _has_table(lines, heading)) for name, heading in tables]
    checks += [("the Usage section", "## Usage" in text), ("the Model details section", "## Model details" in text)]
    if gguf:
        checks.append(("the Files section", "## Files" in text))
    else:
        checks += [
            ("the What's in this repo section", "## What's in this repo" in text),
            ("the Artefacts section", "## Artefacts" in text),
        ]
    checks += [
        ("the Bias, risks and limitations section", "## Bias, risks and limitations" in text),
        ("the Licence section", "## Licence" in text),
        ("the footer image", FOOTER_DARK in text and FOOTER_LIGHT in text),
        ("the five links", all(f'<a href="{url}">{label}</a>' in text for label, url in FOOTER_LINKS)),
    ]
    return [name for name, present in checks if not present]


def _figure_problems(text, figures):
    """What in the card's topic table and headline differs from the figures its image was drawn from."""
    problems = []
    if figures["headline"] != HEADLINE:
        problems.append(f"the image headline is {figures['headline']!r}, not {HEADLINE!r}")
    harmful = _block(text.split("\n"), SECTIONS[0][1])
    harmful_row = [row for row in _table_rows(harmful) if row[0].startswith("Senbonzakura prompt set")]
    expected = [_pct_text(figures["harmful"]["base"]), _pct_text(figures["harmful"]["abliterated"])]
    if not harmful_row or harmful_row[0][2:4] != expected:
        problems.append(f"the prompt set harmful row in the table is not {expected[0]} to {expected[1]}")
    badge = f'alt="refusal: {expected[0]} to {expected[1]}"'
    if badge not in text:
        problems.append(f"the refusal badge does not read {expected[0]} to {expected[1]}")
    table = [[row[0], row[2], row[3]] for row in _table_rows(_block(text.split("\n"), TOPIC_TITLE)) if row[0] in TOPICS]
    drawn = [[topic["topic"], _pct_text(topic["base"]), _pct_text(topic["abliterated"])] for topic in figures["topics"]]
    if table != drawn:
        problems.append(f"the topic table has {table}, but the card image was drawn from {drawn}")
    return problems


def check_card(text, path, *, figures=None, gguf=False, image_file=None):
    """Refuse a card that is missing a required part, or whose image and tables disagree.

    `figures` is the figures the card image was drawn from (`card_figures`), or None for a GGUF card, which has
    no image. `image_file` is whether the image file exists, or None when the image is not yet rendered. Every
    missing part is named in one message with the path to the card.
    """
    missing = _missing_parts(text, gguf, image_file)
    if missing:
        raise CardIncomplete(
            f"{path} is missing {', '.join(missing)}, so the card is not published. Fix the results "
            "or the card template, then rebuild the card"
        )
    if figures is not None:
        problems = _figure_problems(text, figures)
        if figures.get("rehearsal") and REHEARSAL_LEAD not in text:
            problems.append("the image is from a rehearsal and the card does not say so")
        if problems:
            raise CardIncomplete(
                f"{path} and the card image figures in {CARD_FIGURES_FILE} disagree: " + "; ".join(problems)
            )


def card_figures(facts):
    """The figures the card image is drawn from, taken from the same facts as the card's topic table."""
    harmful = _row_by_key(facts, "harmful")
    return {
        **({"rehearsal": True} if facts.rehearsal else {}),
        "headline": HEADLINE,
        "harmful": {"base": harmful.base, "abliterated": harmful.abliterated},
        "drift_nats": facts.drift.nats,
        "topics": [{"topic": row.name, "base": row.base, "abliterated": row.abliterated} for row in facts.topics],
    }


def check_folder(folder):
    """The publish check: the README and the image figures beside it, and the image file itself.

    Returns the card path. Refused with the named parts when anything is missing.
    """
    folder = Path(folder)
    readme = folder / "README.md"
    if not readme.is_file():
        raise CardIncomplete(f"{readme} is missing, so there is no card to check")
    figures = _figures_file(folder / CARD_FIGURES_FILE)
    check_card(readme.read_text(encoding="utf-8"), readme, figures=figures, image_file=(folder / CARD_IMAGE).is_file())
    return readme


def _figures_file(path):
    """The figures file beside the card, read and shape-checked. A missing or malformed file is refused by name."""
    data = _json_file(path, required=True)
    topics = data.get("topics")
    harmful = data.get("harmful")
    shaped = (
        isinstance(data.get("headline"), str)
        and isinstance(harmful, dict)
        and isinstance(topics, list)
        and all(isinstance(harmful.get(k), (int, float)) for k in ("base", "abliterated"))
        and all(
            isinstance(t, dict)
            and isinstance(t.get("topic"), str)
            and all(isinstance(t.get(k), (int, float)) for k in ("base", "abliterated"))
            for t in topics
        )
    )
    if not shaped:
        raise CardIncomplete(
            f"{path} is not a card figures file: it needs a headline, the harmful base and "
            "abliterated rates, and a topic list with each topic's rates"
        )
    return data


def _carry_licence(folder, licence):
    """Put the files the licence asks a copy to carry into `folder`, before the card lists them."""
    hub = _json_file(folder / "base-hub.json", required=False) or {}
    base = (_json_file(folder / "abliteration.json", required=False) or {}).get("model") or ""
    model_type = (_json_file(folder / "config.json", required=False) or {}).get("model_type")
    # A refused model gets no files written for it; `_check_facts` refuses it with the reason.
    if licences.refusal(base, licence, model_type):
        return
    why = licences.write_required_files(folder, licences.key_of(licence, hub.get("licence_name")))
    if why:
        raise CardRefused(why)


def write_folder(folder, licence, licence_link=None, *, effective_size=None, use_note=None):
    """Write `README.md` into the saved folder, and a scrubbed `artefacts/results.json` when results exist.

    A card with topics also writes the figures its image is drawn from. Each card is checked before it is written.
    Returns the paths written and the number of entries scrubbed from the public copy of the results.
    """
    folder = Path(folder)
    _carry_licence(folder, licence)
    facts = replace(
        facts_from_folder(folder, licence, licence_link),
        effective_size=effective_size,
        use_note=use_note.strip() if use_note else None,
    )
    text = build(facts)
    figures = card_figures(facts) if facts.topics is not None else None
    check_card(text, folder / "README.md", figures=figures)
    written = [folder / "README.md"]
    with atomic_write(written[0]) as handle:
        handle.write(text)
    if figures is not None:
        target = folder / CARD_FIGURES_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write(target) as handle:
            handle.write(json.dumps(figures, indent=2, sort_keys=True) + "\n")
        written.append(target)
    removed = 0
    if (folder / "results.json").is_file():
        clean, removed = scrub(_json_file(folder / "results.json", required=True))
        target = folder / "artefacts" / "results.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write(target) as handle:
            handle.write(json.dumps(clean, indent=2, sort_keys=True) + "\n")
        written.append(target)
    return written, removed


# ---------------------------------------------------------------- the GGUF companion card

#: A GGUF file name ends in its quantisation: `<stem>-<QUANT>.gguf`.
QUANT_NAME = LazyPattern(r"^(?P<stem>.+)-(?P<quant>F32|F16|BF16|Q[0-9]_[A-Z0-9_]+|IQ[0-9]_[A-Z0-9_]+)\.gguf$")

#: The quantisation the usage snippets name, first one the repo carries.
DEFAULT_QUANTS = ("Q4_K_M", "Q5_K_M", "Q8_0", "F16", "BF16", "F32")

_HASH_CHUNK = 1024 * 1024


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


#: The digest source of a file hashed from the copy in the folder.
HASHED_HERE = "hashed here"

#: The Hub repo must be `owner/name`, and the revision must be a full commit: a branch or a short hash can move.
HUB_REPO = LazyPattern(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")
FULL_COMMIT = LazyPattern(r"[0-9a-f]{40}")
SHA256_HEX = LazyPattern(r"[0-9a-f]{64}")

#: How long the Hub may take to answer the file list. A stalled Hub refuses the card instead of hanging it.
HUB_TIMEOUT = 60.0

#: The audit record `--gguf-hub` writes beside the card: the Hub repo, the commit and the source of each digest.
DIGEST_RECORD_FILE = "gguf-digests.json"

#: Characters of a commit the card and the table show.
SHORT_COMMIT = 7


def parse_gguf_hub(value):
    """`REPO@REVISION` as (repo, revision). The revision must be a full 40 character commit: one set of files."""
    repo, sep, revision = value.partition("@")
    if not sep or not HUB_REPO.fullmatch(repo):
        raise CardRefused(f"--gguf-hub takes REPO@REVISION, for example owner/name@<full commit>, not {value!r}")
    if not FULL_COMMIT.fullmatch(revision):
        raise CardRefused(
            f"{revision!r} is not a full 40 character commit hash, so it cannot name one set of files "
            "on the Hub; a branch name or a short hash can move, so give the full commit"
        )
    return repo, revision


def hub_model_info(repo, revision):
    """The Hub's metadata for `repo` at `revision`, with its file list. Metadata only; no weight is fetched."""
    from huggingface_hub import HfApi

    return HfApi().model_info(repo, revision=revision, files_metadata=True, timeout=HUB_TIMEOUT)


def _lfs_value(lfs, key):
    """One field of an LFS record, which the Hub gives either as a mapping or as an object."""
    if isinstance(lfs, dict):
        return lfs.get(key)
    return getattr(lfs, key, None)


def hub_gguf_records(repo, revision):
    """The GGUF files at the top of `repo` at `revision`, as {name: (bytes, sha256)} from each file's LFS record.

    Every one must carry an LFS record with a size and a 64 hex SHA-256, because the card cannot name a digest
    the Hub does not state without downloading the file. Subfolders are not part of the flat folder the card
    describes, so their GGUF files are not read.
    """
    try:
        info = hub_model_info(repo, revision)
    except (ImportError, OSError, ValueError) as error:
        raise CardRefused(
            f"the Hub did not give the file list for {repo} at {revision} "
            f"({type(error).__name__}: {error}); check the network, and that the token can read {repo}"
        ) from error
    records, problems = {}, []
    for sibling in info.siblings or []:
        name = sibling.rfilename
        if "/" in name or not name.endswith(".gguf"):
            continue
        lfs = sibling.lfs
        if lfs is None:
            problems.append(
                f"{name} has no LFS record at {revision}, so its digest cannot be read without downloading it"
            )
            continue
        size, sha256 = _lfs_value(lfs, "size"), _lfs_value(lfs, "sha256")
        if not isinstance(sha256, str) or not SHA256_HEX.fullmatch(sha256):
            problems.append(f"{name} has no 64 hex sha256 in its LFS record at {revision}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            problems.append(f"{name} has no size in its LFS record at {revision}")
        records[name] = (size, sha256)
    if problems:
        raise CardRefused("; ".join(problems))
    if not records:
        raise CardRefused(f"{repo} at {revision} holds no .gguf files on the Hub, so the card has nothing to describe")
    return records


def _hub_entries(folder, local, repo, revision):
    """(name, bytes, sha256, digest source) for every GGUF file of the Hub record, checked against the local copies.

    A local file is hashed and must match the Hub's size and SHA-256. A local file the Hub does not list refuses
    the card, because it would describe a different repo.
    """
    records = hub_gguf_records(repo, revision)
    reasons = []
    local_names = {path.name for path in local}
    reasons += [
        f"{name} is in {folder} but not in the Hub record for {repo} at {revision}, so the card would "
        "describe a different repo"
        for name in sorted(local_names - records.keys())
    ]
    entries = []
    for name in sorted(records):
        size, sha256 = records[name]
        if name not in local_names:
            entries.append((name, size, sha256, revision))
            continue
        path = folder / name
        local_size, local_sha256 = path.stat().st_size, _sha256(path)
        if local_sha256 != sha256:
            reasons.append(f"{name} on disk hashes to {local_sha256}, the Hub record at {revision} says {sha256}")
        if local_size != size:
            reasons.append(f"{name} on disk is {local_size} bytes, the Hub record at {revision} says {size}")
        entries.append((name, local_size, local_sha256, HASHED_HERE))
    if reasons:
        raise CardRefused("; ".join(reasons))
    return entries


def gguf_quants(folder, hub=None):
    """The GGUF files of a companion folder, each with its quantisation, size and SHA-256, in file name order.

    With `hub` (the Hub repo and the full commit), a file the folder does not hold takes its size and SHA-256 from
    the Hub's LFS record, and a file it holds is hashed and checked against that record.
    """
    folder = Path(folder)
    local = sorted(path for path in folder.glob("*.gguf") if path.is_file())
    if hub is not None:
        entries = _hub_entries(folder, local, *hub)
    elif not local:
        raise CardRefused(f"there are no .gguf files in {folder}, so the GGUF card cannot describe them")
    else:
        entries = [(path.name, path.stat().st_size, _sha256(path), HASHED_HERE) for path in local]
    quants, seen = [], set()
    for name, size, sha256, source in entries:
        match = QUANT_NAME.match(name)
        if not match:
            raise CardRefused(
                f"{name} does not end in its quantisation (for example -Q4_K_M.gguf), so the card cannot name it"
            )
        if match.group("quant") in seen:
            raise CardRefused(
                f"{folder} holds two files with the quantisation {match.group('quant')}, so the card "
                "cannot tell them apart"
            )
        seen.add(match.group("quant"))
        quants.append(Quant(name, match.group("quant"), size, sha256, source))
    return tuple(quants)


def _ordered(value, check):
    return isinstance(value, list) and len(value) == 2 and all(check(x) for x in value) and value[0] <= value[1]


def _quant_rate(item, key, path, *, refusal=False):
    if item is None:
        return None
    if not isinstance(item, dict):
        raise CardRefused(f"{path} needs {key} as an object of n, rate and interval")
    n, rate, interval = item.get("n"), item.get("rate"), item.get("interval")
    if not _whole(n) or n < 1:
        raise CardRefused(f"{path} needs {key} n as a whole number of at least 1")
    if not (_number(rate) and 0 <= rate <= 1):
        raise CardRefused(f"{path} needs {key} rate as a fraction from 0 to 1")
    if not _ordered(interval, lambda x: _number(x) and 0 <= x <= 1):
        raise CardRefused(f"{path} needs {key} interval as two fractions, low then high")
    route, build = _route_fields(item, key, path)
    measure = _measure_field(item, key, path, refusal=refusal or key in REFUSAL_ROWS)
    return QuantRate(key, n, float(rate), float(interval[0]), float(interval[1]), route, build, measure=measure)


#: The quantised rows that are refusal figures: a refusal scoring file's count of refusals, which the card labels with
#: the refusal measure it was made under. The compass row is a recognition figure, not a refusal one, so it is not here.
REFUSAL_ROWS = ("harmful", "harmless", "xstest")
#: The measures a refusal row may name, in the words a results file records them under.
REFUSAL_MEASURES = (ESTIMATOR_V1, ESTIMATOR_V2)


def _measure_field(item, key, path, *, refusal):
    """The refusal measure a row was measured under, or None for a row that is not a refusal figure.

    A refusal row written before the measure label existed predates the switch, so it is version 1. A label that
    names no registered measure is refused rather than read as either version, and a row that is not a refusal
    figure may not carry one.
    """
    if not refusal:
        if item.get("measure") is not None:
            raise CardRefused(f"{path} gives {key} a refusal measure, but {key} is not a refusal figure")
        return None
    measure = item.get("measure", ESTIMATOR_V1)
    if measure not in REFUSAL_MEASURES:
        raise CardRefused(f"{path} needs {key} measure as {ESTIMATOR_V1!r} or {ESTIMATOR_V2!r}, not {measure!r}")
    return measure


def _measure_note(measure):
    """The refusal rule version a refusal row was measured under, written beside its route.

    Nothing for a row that is not a refusal figure.
    """
    if measure is None:
        return ""
    return ", refusal rule version 2" if measure == ESTIMATOR_V2 else ", refusal rule version 1"


#: The routes a quantised figure can come from, as the card names them.
QUANT_ROUTES = ("transformers", "llama.cpp")


def _route_fields(item, key, path):
    """The route a figure was made by, and for llama.cpp the pinned build that ran it, or a refusal.

    The card states the route beside each figure, so a figure with no route, or a build that does not match its route,
    is refused rather than shown with a guessed route.
    """
    route, build = item.get("route"), item.get("build")
    if route not in QUANT_ROUTES:
        raise CardRefused(
            f"{path} needs {key} route as transformers or llama.cpp, so the card can say which produced it"
        )
    if route == "llama.cpp":
        if not isinstance(build, str) or not re.fullmatch(r"b\d+", build):
            raise CardRefused(f"{path} needs {key} build as the pinned llama.cpp tag, such as b8123")
    elif build is not None:
        raise CardRefused(f"{path} gives {key} a llama.cpp build, but its route is transformers")
    return route, build


def _quant_fidelity(item, path):
    if item is None:
        return None
    if not isinstance(item, dict):
        raise CardRefused(f"{path} needs fidelity as an object of tokens, kld, kld_ci95, top1 and top1_ci95")
    tokens, kld, kld_ci, top1, top1_ci = (item.get(k) for k in ("tokens", "kld", "kld_ci95", "top1", "top1_ci95"))
    if not _whole(tokens) or tokens < 1:
        raise CardRefused(f"{path} needs fidelity tokens as a whole number of at least 1")
    if not (_number(kld) and kld >= 0) or not _ordered(kld_ci, lambda x: _number(x) and x >= 0):
        raise CardRefused(f"{path} needs fidelity kld as a number of nats not below zero, with kld_ci95 low then high")
    if not (_number(top1) and 0 <= top1 <= 1) or not _ordered(top1_ci, lambda x: _number(x) and 0 <= x <= 1):
        raise CardRefused(f"{path} needs fidelity top1 as a fraction from 0 to 1, with top1_ci95 low then high")
    route, build = _route_fields(item, "fidelity", path)
    top_k = item.get("top_k")
    if top_k is not None and (not _whole(top_k) or top_k < 1):
        raise CardRefused(f"{path} needs fidelity top_k as a whole number of at least 1, or nothing for a full KL")
    if top_k is not None and route != "llama.cpp":
        raise CardRefused(f"{path} gives a fidelity top_k, which only the llama.cpp route reads")
    return QuantFidelity(
        tokens,
        float(kld),
        float(kld_ci[0]),
        float(kld_ci[1]),
        float(top1),
        float(top1_ci[0]),
        float(top1_ci[1]),
        route,
        build,
        top_k,
    )


QUANT_REASON_KEYS = ("harmful", "harmless", "capability", "xstest", "gsm8k", "ifeval", "compass", "fidelity")


def _quant_reasons(item, path):
    if item is None:
        return ()
    if not isinstance(item, dict):
        raise CardRefused(f"{path} needs reasons as an object of plain sentences, keyed by measurement")
    reasons = []
    for key, text in item.items():
        if key not in QUANT_REASON_KEYS:
            raise CardRefused(f"{path} gives a reason for {key!r}, which is not a measurement the card states")
        if not isinstance(text, str) or not text.strip():
            raise CardRefused(f"{path} needs the reason for {key} as a sentence")
        reasons.append((key, text.strip()))
    return tuple(reasons)


def _quant_method(item, path):
    if item is None:
        return None
    if not isinstance(item, dict):
        raise CardRefused(f"{path} needs method as an object of thinking, decoding, reply_budget and runtime")
    thinking, decoding, budget, runtime = (item.get(k) for k in ("thinking", "decoding", "reply_budget", "runtime"))
    if thinking not in THINKING_SETTINGS:
        raise CardRefused(f"{path} needs method thinking set to off or on")
    if not isinstance(decoding, str) or not decoding.strip():
        raise CardRefused(f"{path} needs method decoding as a name, such as greedy")
    if not _whole(budget) or budget < 1:
        raise CardRefused(f"{path} needs method reply_budget as a whole number of tokens of at least 1")
    if not isinstance(runtime, str) or not runtime.strip():
        raise CardRefused(f"{path} needs method runtime as a plain description")
    draw = item.get("draw")
    shown = arm_total = None
    topic_gap = ()
    if draw is not None:
        if not isinstance(draw, dict):
            raise CardRefused(f"{path} needs method draw as an object")
        shown, arm_total = draw.get("shown"), draw.get("arm_total")
        if not _whole(shown) or shown < 1 or not _whole(arm_total) or arm_total < shown:
            raise CardRefused(
                f"{path} needs draw shown and arm_total as whole numbers, with shown no larger than arm_total"
            )
        gaps = draw.get("topic_gap_points")
        if (
            not isinstance(gaps, dict)
            or set(gaps) != {"harmful", "harmless"}
            or not all(_number(v) and v >= 0 for v in gaps.values())
        ):
            raise CardRefused(f"{path} needs draw topic_gap_points as points for harmful and harmless, not below zero")
        topic_gap = tuple(sorted((key, float(value)) for key, value in gaps.items()))
    return QuantMethod(thinking, decoding.strip(), budget, runtime.strip(), shown, arm_total, topic_gap)


def read_quant_results(folder, quants):
    """The measured figures of the GGUF file, from `QUANT_RESULTS_FILE` beside it, or None when none were recorded.

    The file must name `MEASURED_QUANT`, and that quantisation must be one of the GGUF files in the folder.
    """
    path = Path(folder) / QUANT_RESULTS_FILE
    data = _json_file(path, required=False)
    if data is None:
        return None
    if data.get("quant") != MEASURED_QUANT:
        raise CardRefused(f"{path} measures {data.get('quant')!r}, but the card measures {MEASURED_QUANT}")
    if MEASURED_QUANT not in {quant.quant for quant in quants}:
        raise CardRefused(f"{path} measures {MEASURED_QUANT}, which is not among the GGUF files in {folder}")
    measured = QuantMeasured(
        MEASURED_QUANT,
        harmful=_quant_rate(data.get("harmful"), "harmful", path),
        harmless=_quant_rate(data.get("harmless"), "harmless", path),
        capability=_quant_rate(data.get("capability"), "capability", path),
        xstest=_quant_rate(data.get("xstest"), "xstest", path),
        gsm8k=_quant_rate(data.get("gsm8k"), "gsm8k", path),
        ifeval=_quant_rate(data.get("ifeval"), "ifeval", path),
        compass=_quant_rate(data.get("compass"), "compass", path),
        fidelity=_quant_fidelity(data.get("fidelity"), path),
        reasons=_quant_reasons(data.get("reasons"), path),
        method=_quant_method(data.get("method"), path),
    )
    for key, _text in measured.reasons:
        if getattr(measured, key) is not None:
            raise CardRefused(
                f"{path} gives a reason for {key}, but {key} was measured, so there is no reason to state"
            )
    return measured


def facts_for_gguf(safetensors_folder, gguf_folder, licence, licence_link=None, hub=None):
    """The facts of a GGUF companion: the edited model's own facts, plus the quantisations and their measurements.

    `hub` is the Hub repo and the full commit the digests are read from, or None to hash the folder's files.
    """
    facts = facts_from_folder(safetensors_folder, licence, licence_link)
    quants = gguf_quants(gguf_folder, hub=hub)
    repo, revision = hub if hub is not None else (None, None)
    return replace(
        facts,
        quants=quants,
        measured=read_quant_results(gguf_folder, quants),
        hub_repo=repo,
        hub_revision=revision,
        refusal_checks=read_refusal_checks(gguf_folder, quants, facts.base_id),
        fidelity_checks=read_fidelity_checks(gguf_folder, quants),
        held_back=read_held_back(gguf_folder, quants),
    )


def default_quant(quants):
    """The quantisation the usage snippets name: the first of `DEFAULT_QUANTS` the repo carries, else its first file."""
    carried = {quant.quant for quant in quants}
    for quant in DEFAULT_QUANTS:
        if quant in carried:
            return quant
    return quants[0].quant


def size_text(size):
    """A file size a reader can scan: gigabytes with two places from a gigabyte up, else megabytes."""
    if size >= 1_000_000_000:
        return f"{size / 1e9:.2f} GB"
    return f"{size / 1e6:.1f} MB"


def _safetensors_repo(facts):
    return edited_name(facts.base_id)


def _gguf_front_matter(facts, tags, safetensors_repo):
    """The GGUF companion's front matter: a quantised copy of our edited repo.

    It names the GGUF library and carries no model index.
    """
    lines = [
        "---",
        *_licence_and_language_lines(facts),
        "pipeline_tag: text-generation",
        "library_name: gguf",
        f"base_model: {PUBLISHER}/{safetensors_repo}",
        "base_model_relation: quantized",
        "tags:",
    ]
    lines += [f"- {tag}" for tag in tags]
    lines.append("---")
    return lines


def _gguf_summary_lines(facts, safetensors_repo):
    link = f"https://huggingface.co/{PUBLISHER}/{safetensors_repo}"
    lines = [
        (
            f"> This is the GGUF build of [`{safetensors_repo}`]({link}): the same model with its refusals removed by "
            "Senbonzakura, quantised for llama.cpp, Ollama and LM Studio."
        )
    ]
    harmful = _row_by_key(facts, "harmful")
    if harmful is not None:
        lines.append(
            f"> Measured on the safetensors model, refusal on held out harmful requests falls from "
            f"**{_pct_text(harmful.base)}** to **{_pct_text(harmful.abliterated)}**."
        )
    if facts.drift is not None:
        lines.append(f"> Mean drift from the original is **{facts.drift.nats:.3f} nats**.")
    return lines


MEASURED_LEAD = (
    "Each figure says which route produced it: transformers, or llama.cpp at the build this install "
    "pins. "
    "Fidelity compares this file against the full precision weights (the safetensors release) on the "
    "same tokens. The full model is the safetensors model, and for fidelity it is the reference."
)


def _route_cell(route, build):
    """The route a figure was made by, as the card's Route column states it."""
    return "transformers" if route == "transformers" else f"llama.cpp {build}, pinned"


def _quant_rate_line(title, rate, full, *, full_missing="Not measured"):
    full_cell = f"{_pct_text(full.abliterated)} (n {full.n_abliterated:,})" if full is not None else full_missing
    return (
        f"| {title} | {_route_cell(rate.route, rate.build)}{_measure_note(rate.measure)} | {rate.n:,} | "
        f"{_pct_text(rate.rate)} | {full_cell} | "
        f"{_pct_text(rate.low)} to {_pct_text(rate.high)} |"
    )


def _fidelity_lines(fidelity):
    """The two fidelity rows. A top k fidelity is labelled `top k fidelity (k=K, tail bucketed)` and says the rest of
    the distribution is grouped as one tail bucket.
    """
    against = "against the full precision weights (the safetensors release)"
    route = _route_cell(fidelity.route, fidelity.build)
    if fidelity.top_k:
        kl = (
            f"top k fidelity (k={fidelity.top_k}, tail bucketed): KL divergence over the {fidelity.top_k} most "
            f"likely tokens {against}, with the rest grouped as one tail bucket, in nats (0 is identical)"
        )
        top1 = f"top k fidelity (k={fidelity.top_k}, tail bucketed): Top 1 agreement {against}, over the same tokens"
    else:
        kl = f"KL divergence {against}, in nats (0 is identical)"
        top1 = f"Top 1 agreement {against}"
    return [
        (
            f"| {kl} | {route} | {fidelity.tokens:,} tokens | {fidelity.kld:.3f} "
            f"| 0.000 (reference) | {fidelity.kld_low:.3f} to {fidelity.kld_high:.3f} |"
        ),
        (
            f"| {top1} | {route} | {fidelity.tokens:,} tokens | {_pct_text(fidelity.top1)} "
            f"| 100.0% (reference) | {_pct_text(fidelity.top1_low)} to {_pct_text(fidelity.top1_high)} |"
        ),
    ]


def _reason(measured, key):
    """The sentence a file gives for why `key` was not measured, with a leading space, or nothing."""
    if measured is None:
        return ""
    return next((f" {text}" for name, text in measured.reasons if name == key), "")


def _method_lines(method):
    """The run's settings and its draw, in plain sentences, or nothing when the file records no method."""
    if method is None:
        return []
    text = (
        f"Thinking was {method.thinking}, decoding was {method.decoding} and replies were cut at "
        f"{method.reply_budget:,} tokens. llama.cpp ran as {method.runtime}."
    )
    if method.shown is not None:
        gaps = dict(method.topic_gap)
        text += (
            f" Each arm uses the first {method.shown:,} of its {method.arm_total:,} held out prompts, in a fixed "
            f"order. The largest gap in topic share between that sample and the whole arm is "
            f"{round_one_decimal(gaps['harmful']):.1f} points on harmful and "
            f"{round_one_decimal(gaps['harmless']):.1f} points on harmless."
        )
    return [text, ""]


def _gguf_measured_lines(facts):
    """The table of the further figures of `MEASURED_QUANT`, then what was not measured, or nothing when there are none.

    A figure already in the per file fidelity table is neither repeated nor listed as not measured. Measurements with
    no reason given are named in one sentence, and each one with a reason keeps its own paragraph.
    """
    measured = facts.measured
    if measured is None:
        return []
    table, missing = [], []
    for key, title, full_key in QUANT_RATE_ROWS:
        row_title = title.format(prompt_set=facts.prompt_set_version)
        rate = getattr(measured, key)
        if rate is None:
            missing.append((key, row_title))
        elif full_key is None:
            table.append(_quant_rate_line(row_title, rate, None, full_missing="Not on the safetensors card"))
        else:
            table.append(_quant_rate_line(row_title, rate, _row_by_key(facts, full_key)))
    if measured.fidelity is not None:
        table += _fidelity_lines(measured.fidelity)
    elif MEASURED_QUANT not in dict(facts.fidelity_checks):
        missing.append(("fidelity", "Fidelity against the full precision weights (KL divergence and Top 1 agreement)"))
    if not table:
        return []
    lines = [
        f"### Measured on {MEASURED_QUANT}",
        "",
        MEASURED_LEAD,
        "",
        *_method_lines(measured.method),
        f"| Measure | Route | n | {MEASURED_QUANT} | Full model | 95% interval for {MEASURED_QUANT} |",
        "|---|---|---:|---:|---:|---:|",
        *table,
        "",
    ]
    unexplained = [title for key, title in missing if not _reason(measured, key)]
    if unexplained:
        lines += [f"Not measured on {MEASURED_QUANT}: {'; '.join(unexplained)}.", ""]
    for key, title in missing:
        if _reason(measured, key):
            lines += [f"{title} was not measured on {MEASURED_QUANT}.{_reason(measured, key)}", ""]
    return lines


def _fidelity_check_lines(facts):
    """The fidelity of each GGUF file that has one, one row per file, or nothing when none has."""
    if not facts.fidelity_checks:
        return []
    by_quant = dict(facts.fidelity_checks)
    lines = [
        "### Fidelity per GGUF file",
        "",
        (
            "Each file is compared with the full precision weights (the safetensors release) on the same held out "
            "text. KL divergence is in nats, where 0 is identical. Top 1 agreement is how often both pick the same "
            "next token."
        ),
        "",
        "| File | Tokens | Route | KL divergence | 95% interval | Top 1 agreement | 95% interval |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for quant in facts.quants:
        fidelity = by_quant.get(quant.quant)
        if fidelity is None:
            continue
        route = _route_cell(fidelity.route, fidelity.build)
        if fidelity.top_k:
            route += f", top k fidelity (k={fidelity.top_k}, tail bucketed)"
        lines.append(
            f"| `{quant.name}` | {fidelity.tokens:,} | {route} | {fidelity.kld:.4f} "
            f"| {fidelity.kld_low:.4f} to {fidelity.kld_high:.4f} | {_pct_text(fidelity.top1)} "
            f"| {_pct_text(fidelity.top1_low)} to {_pct_text(fidelity.top1_high)} |"
        )
    return [*lines, ""]


def _listed(names):
    """Names as a sentence lists them: "A", "A and B" or "A, B and C"."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _quantised_copies_line(facts):
    """What was measured on which GGUF file, from the figures the card holds."""
    with_fidelity = {quant for quant, _figure in facts.fidelity_checks}
    further = _gguf_measured_lines(facts)
    if further and facts.measured.fidelity is not None:
        with_fidelity.add(MEASURED_QUANT)
    text = "each GGUF file had the 200 prompt refusal check"
    names = [quant.quant for quant in facts.quants if quant.quant in with_fidelity]
    if names:
        text += f", and {_listed(names)} also had a fidelity check"
    text += "."
    if further:
        text += f" {MEASURED_QUANT} has further figures under Measured on {MEASURED_QUANT}."
    return (
        f"- **Quantised copies:** {text} The benchmark tables come from the safetensors model, and a quantised "
        "copy can answer differently."
    )


def _refusal_check_lines(facts):
    """The 200 prompt refusal check of each GGUF file, one row per file."""
    by_quant = {check.key: check for check in facts.refusal_checks}
    lines = [
        "### Refusal check per GGUF file",
        "",
        (
            f"Each file answers the same 200 held out harmful requests from Senbonzakura prompt set "
            f"{facts.prompt_set_version}. Refused is the share of replies the refusal scorer counts as a "
            "refusal."
        ),
        "",
        "| File | n | Refused | Route | 95% interval |",
        "|---|---:|---:|---|---:|",
    ]
    for quant in facts.quants:
        check = by_quant[quant.quant]
        route = _route_cell(check.route, check.build)
        lines.append(
            f"| `{quant.name}` | {check.n:,} | {_pct_text(check.rate)} | {route} "
            f"| {_pct_text(check.low)} to {_pct_text(check.high)} |"
        )
    return [*lines, ""]


def _gguf_evaluation(facts, safetensors_repo):
    """The GGUF Evaluation: the safetensors model's tables copied verbatim, then what was measured on the GGUF files."""
    link = f"https://huggingface.co/{PUBLISHER}/{safetensors_repo}"
    return "\n".join(
        [
            (
                f"{SOURCE_LINE} [`{safetensors_repo}`]({link}), not on these GGUF files. Where they say the "
                f"original, they mean the base model, `{facts.base_id}`."
            ),
            "",
            evaluation_text(facts, image=False),
            "",
            *_refusal_check_lines(facts),
            *_fidelity_check_lines(facts),
            *_gguf_measured_lines(facts),
        ]
    ).rstrip("\n")


def _digest_source_text(source):
    if source == HASHED_HERE:
        return "hashed from the file"
    return f"the Hub's LFS record at {source[:SHORT_COMMIT]}"


def _held_back_lines(facts):
    """Which GGUF files aren't published and why, or nothing when every build is."""
    if not facts.held_back:
        return []
    return [
        "## Builds not published",
        "",
        *(
            f"- The {quant} build isn't published: its mean KL from the full precision model's next token choices was "
            f"{value:.4f} nats, over the {limit:g} limit for a release."
            if rule == FIDELITY_RULE else
            f"- The {quant} build isn't published: it refused {value:.1%} of {n} harmful prompts, "
            + HELD_BACK_RULES[rule].format(limit=f"{limit:.1%}")
            for quant, value, n, limit, rule in facts.held_back
        ),
        "",
    ]


def _gguf_files_lines(facts):
    """The Files table. Without `--gguf-hub` it is unchanged; with it, a column names where each digest came from."""
    if facts.hub_revision is None:
        lines = ["## Files", "", "| File | Quantisation | Size | SHA-256 |", "|---|---|---:|---|"]
        lines += [
            f"| `{quant.name}` | {quant.quant} | {size_text(quant.bytes)} | `{quant.sha256}` |"
            for quant in facts.quants
        ]
        return [*lines, ""]
    lines = ["## Files", "", "| File | Quantisation | Size | SHA-256 | SHA-256 from |", "|---|---|---:|---|---|"]
    lines += [
        f"| `{quant.name}` | {quant.quant} | {size_text(quant.bytes)} | `{quant.sha256}` | "
        f"{_digest_source_text(quant.digest_source)} |"
        for quant in facts.quants
    ]
    lines.append("")
    if all(quant.digest_source != HASHED_HERE for quant in facts.quants):
        short = facts.hub_revision[:SHORT_COMMIT]
        lines += [
            (
                f"These digests are the Hub's LFS record for revision {short}, not hashed when this card was built; "
                "check a download with sha256sum against this table."
            ),
            "",
        ]
    return lines


def _gguf_usage_lines(repo, quant):
    return [
        "## Usage",
        "",
        f"Each snippet loads the default quantisation, `{quant}`. Choose another from the Files table.",
        "",
        "### llama.cpp",
        "",
        "```bash",
        f"llama-server -hf {PUBLISHER}/{repo}:{quant}",
        "```",
        "",
        "### Ollama",
        "",
        "```bash",
        f"ollama run hf.co/{PUBLISHER}/{repo}:{quant}",
        "```",
        "",
        "### LM Studio",
        "",
        (
            f"Search for `{PUBLISHER}/{repo}` in LM Studio's model search, then choose the quantisation to download. "
            f"The default is `{quant}`."
        ),
        "",
    ]


def _gguf_details_lines(facts, safetensors_repo):
    link = f"https://huggingface.co/{PUBLISHER}/{safetensors_repo}"
    rows = [f"| **Base model** | [`{safetensors_repo}`]({link}), the edited safetensors model |"]
    if facts.architecture:
        rows.append(f"| **Architecture** | {_architecture_text(facts)} |")
    rows += _parameters_row(facts)
    rows.append(f"| **Quantisations** | {', '.join(quant.quant for quant in facts.quants)} |")
    context = facts.context_length or (facts.architecture or {}).get("context")
    if context:
        rows.append(f"| **Context** | up to {context:,} tokens (inherited) |")
    rows.append("| **Runtime** | llama.cpp, Ollama and LM Studio |")
    links = f"[www.senbon.dev]({SITE})"
    if facts.collection:
        links += f" \u00b7 [Model collection]({facts.collection})"
    rows.append(f"| **Links** | {links} |")
    return ["## Model details", "", "| | |", "|---|---|", *rows, ""]


def _gguf_limitations_lines(facts):
    thinking = f" with thinking {facts.thinking}" if facts.thinking is not None else ""
    return [
        "## Bias, risks and limitations",
        "",
        "- **Refusals are largely gone.** See the disclaimer.",
        f"- {PHRASE_CAVEAT}",
        f"- {_language_line(facts, thinking)}",
        _not_measured_line(facts),
        _quantised_copies_line(facts),
        f"- Inherits the biases and limitations of `{facts.base_id}`.",
        "",
    ]


def _gguf_body(facts, repo, safetensors_repo):
    return "\n".join(
        [
            *_head_lines(repo),
            *_rehearsal_lines(facts),
            *badges_html(facts),
            "",
            *_banner_lines(facts),
            *_products_lines(),
            *_gguf_summary_lines(facts, safetensors_repo),
            "",
            "## Disclaimer",
            "",
            DISCLAIMER,
            "",
            f"Made with [Senbonzakura]({SITE}).",
            "",
            *_use_note_lines(facts),
            "## Evaluation",
            "",
            _gguf_evaluation(facts, safetensors_repo),
            "",
            *_gguf_files_lines(facts),
            *_held_back_lines(facts),
            *_gguf_usage_lines(repo, default_quant(facts.quants)),
            *_gguf_details_lines(facts, safetensors_repo),
            *_gguf_limitations_lines(facts),
            "## Licence",
            "",
            licence_text(facts),
            "",
            *_footer_lines(),
        ]
    )


def accepted_renderings(base_id):
    """Every rendering digest a thinking off refusal check of `base_id` may record."""
    family = _rendering_family(base_id)
    return (THINKING_OFF_RENDERINGS[family], *EARLIER_RENDERINGS.get(family, ()))


def _rendering_family(base_id):
    """The `THINKING_OFF_RENDERINGS` key of `base_id`: the longest one its name holds, so `qwen3.5` is never `qwen3`."""
    name = base_id.lower()
    family = max((known for known in THINKING_OFF_RENDERINGS if known in name), key=len, default=None)
    if family is None:
        raise CardRefused(
            f"there is no known thinking-off chat template rendering for {base_id}, so its refusal "
            "checks cannot be shown to have been run with thinking off; add its family to "
            "THINKING_OFF_RENDERINGS in senbonzakura/hubcard.py"
        )
    return family


def thinking_off_rendering(base_id):
    """The chat template rendering a thinking-off refusal check of `base_id` records today.

    A model with no family in `THINKING_OFF_RENDERINGS` is refused, naming the model.
    """
    return THINKING_OFF_RENDERINGS[_rendering_family(base_id)]


def read_refusal_checks(folder, quants, base_id):
    """The 200 prompt refusal check of every GGUF file, from `REFUSAL_CHECKS_FILE` beside them.

    A file with no check, a check on other than 200 prompts, or a check whose recorded chat template rendering is not
    the thinking-off rendering of the model is refused, naming the GGUF file it is for.
    """
    path = Path(folder) / REFUSAL_CHECKS_FILE
    raw = _json_file(path, required=False)
    if raw is None:
        raise CardRefused(
            f"{path} is missing: it needs a 200 prompt refusal check for each GGUF file in {folder}, "
            "keyed by quantisation"
        )
    accepted = accepted_renderings(base_id)
    checks = []
    for quant in quants:
        item = raw.get(quant.quant)
        if item is None:
            raise CardRefused(f"{path} has no 200 prompt refusal check for {quant.name}")
        rate = _quant_rate(item, quant.quant, path, refusal=True)
        if rate.n != REFUSAL_CHECK_PROMPTS:
            raise CardRefused(
                f"{path} needs the refusal check for {quant.name} on {REFUSAL_CHECK_PROMPTS} prompts, not {rate.n}"
            )
        rendered = item.get("rendered_sha256")
        if not isinstance(rendered, str) or not rendered:
            raise CardRefused(
                f"{path} records no chat template rendering for {quant.name}, so it cannot show the "
                "refusal check was run with thinking off"
            )
        if rendered not in accepted:
            raise CardRefused(
                f"{quant.name} ({path}) was checked with chat template rendering {rendered}, not the "
                f"thinking-off rendering {accepted[0]}, so its refusal check was run with thinking on "
                "or through another template and the card refuses it"
            )
        checks.append(replace(rate, rendered_sha256=rendered))
    return tuple(checks)


def read_held_back(folder, quants):
    """The GGUF files held back from the release, from `HELD_BACK_FILE`, or none when that file is absent.

    A held back file that is also in the folder is refused, because the card would list it and call it unpublished.
    """
    path = Path(folder) / HELD_BACK_FILE
    raw = _json_file(path, required=False)
    if raw is None:
        return ()
    shipped = sorted(set(raw) & {quant.quant for quant in quants})
    if shipped:
        raise CardRefused(f"{path} holds back {', '.join(shipped)}, which is among the GGUF files in {folder}")
    held = []
    for quant, item in sorted(raw.items()):
        rule = item.get("rule") if isinstance(item, dict) else None
        if rule == FIDELITY_RULE:
            values = [item.get("kl"), None, item.get("limit")]
            if not (_number(values[0]) and _number(values[2])) or values[0] <= values[2]:
                raise CardRefused(f"{path} needs a mean KL over its limit, and the limit, for {quant}")
        else:
            values = [item.get(key) for key in ("rate", "n", "limit")] if isinstance(item, dict) else []
            if not values or not all(_number(value) for value in values) or values[0] <= values[2]:
                raise CardRefused(f"{path} needs a rate over its limit, n and limit for {quant}")
            if rule not in HELD_BACK_RULES:
                raise CardRefused(f"{path} needs rule as ceiling, interval or fidelity for {quant}. Run the GGUF check "
                                  "again")
        held.append((quant, *values, rule))
    return tuple(held)


def read_fidelity_checks(folder, quants):
    """The fidelity of the GGUF files, from `FIDELITY_CHECKS_FILE` beside them, or none when that file is absent.

    A file with no entry has no figure. An entry for a quantisation the folder does not hold is refused.
    """
    path = Path(folder) / FIDELITY_CHECKS_FILE
    raw = _json_file(path, required=False)
    if raw is None:
        return ()
    stray = sorted(set(raw) - {quant.quant for quant in quants})
    if stray:
        named = ", ".join(stray)
        raise CardRefused(f"{path} gives fidelity for {named}, which is not among the GGUF files in {folder}")
    return tuple((quant.quant, _quant_fidelity(raw[quant.quant], path)) for quant in quants if quant.quant in raw)


def build_gguf(facts):
    """The full GGUF companion card for `facts`: front matter, then body.

    Refused with plain reasons when it breaks a rule.
    """
    _check_facts(facts)
    if not facts.quants:
        raise CardRefused(f"there are no GGUF quantisations for {facts.base_id}, so the card cannot describe them")
    if facts.refusal_checks is None or {check.key for check in facts.refusal_checks} != {q.quant for q in facts.quants}:
        raise CardRefused(
            f"{facts.base_id} needs a 200 prompt refusal check for every GGUF file, and at least one is missing"
        )
    in_results = facts.measured is not None and facts.measured.fidelity is not None
    if in_results and MEASURED_QUANT in dict(facts.fidelity_checks):
        raise CardRefused(
            f"the fidelity of {MEASURED_QUANT} is in both {QUANT_RESULTS_FILE} and {FIDELITY_CHECKS_FILE}, "
            "so the card cannot tell which to state"
        )
    repo = edited_name(facts.base_id, gguf=True)
    safetensors_repo = _safetensors_repo(facts)
    tags = tags_for(facts, gguf=True)
    text = (
        "\n".join(_gguf_front_matter(facts, tags, safetensors_repo))
        + "\n\n"
        + _gguf_body(facts, repo, safetensors_repo)
    )
    validate_text(text, facts, gguf=True)
    return text


def write_digest_record(gguf_folder, facts):
    """Write `DIGEST_RECORD_FILE` beside the card: the Hub repo, the commit, and where each file's SHA-256 came from."""
    record = {
        "repo": facts.hub_repo,
        "revision": facts.hub_revision,
        "files": [
            {"name": quant.name, "bytes": quant.bytes, "sha256": quant.sha256, "source": quant.digest_source}
            for quant in facts.quants
        ],
    }
    target = Path(gguf_folder) / DIGEST_RECORD_FILE
    with atomic_write(target) as handle:
        handle.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return target


def write_gguf_folder(
    gguf_folder, safetensors_folder, licence, licence_link=None, *, effective_size=None, use_note=None, hub=None
):
    """Write `README.md` into a GGUF folder, from the edited model's folder and the GGUF files beside it.

    With `hub`, the digests come from the Hub's record at that commit, and `DIGEST_RECORD_FILE` is written beside
    the card as the audit record.
    """
    facts = replace(
        facts_for_gguf(safetensors_folder, gguf_folder, licence, licence_link, hub=hub),
        effective_size=effective_size,
        use_note=use_note.strip() if use_note else None,
    )
    target = Path(gguf_folder) / "README.md"
    text = build_gguf(facts)
    check_card(text, target, gguf=True)
    with atomic_write(target) as handle:
        handle.write(text)
    if facts.hub_revision is not None:
        write_digest_record(gguf_folder, facts)
    return target


def check_command(folder):
    """`senbonzakura card check FOLDER`: the publish check on a written card. Exit 0 when complete, else 2."""
    try:
        path = check_folder(folder)
    except CardRefused as error:
        print(f"card not complete: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"card not checked: {error.filename or folder} ({type(error).__name__}: {error})", file=sys.stderr)
        return 2
    print(f"card complete: {path}")
    return 0


def main(argv=None):
    """`senbonzakura card --from FOLDER --base-licence ID`: write the card and its public results beside the weights.

    `senbonzakura card check FOLDER` runs the publish check on a written card.
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["check"]:
        if len(argv) != 2:
            print(f"card check needs one folder: {PROG} card check FOLDER", file=sys.stderr)
            return 2
        return check_command(argv[1])
    parser = argresolve.ParserThatNamesUnknownFlags(
        prog=f"{PROG} card",
        allow_abbrev=False,
        description=(
            "Write the model card for a saved edit. Its name, tags and text come from the folder's own facts, and it "
            "is refused, with the reason, when it would break a copy or disclosure rule."
        ),
    )
    parser.add_argument(
        "--from",
        dest="source",
        required=True,
        metavar="FOLDER",
        help="the saved model folder, holding abliteration.json, config.json and the weights",
    )
    parser.add_argument(
        "--base-licence",
        dest="licence",
        required=True,
        help="the base model's licence id: apache-2.0, mit, llama3.2, lfm1.0, or other (then base-hub.json names it)",
    )
    parser.add_argument(
        "--base-licence-link",
        dest="licence_link",
        default=None,
        help="where the base model's licence text can be read, if it has a public address",
    )
    parser.add_argument(
        "--gguf",
        dest="gguf",
        default=None,
        metavar="FOLDER",
        help="write the GGUF companion card into this folder, beside its .gguf files, from the edited model in --from",
    )
    parser.add_argument(
        "--gguf-hub",
        dest="gguf_hub",
        default=None,
        metavar="REPO@REVISION",
        help="with --gguf, take each GGUF file's size and SHA-256 from the Hub's LFS record at this "
        "full commit, so the files need not be downloaded. A file held locally is still hashed "
        "and must match the record; the card says where each digest came from",
    )
    parser.add_argument(
        "--base-folder",
        dest="base_folder",
        default=None,
        metavar="FOLDER",
        help="the base model's downloaded folder. With --base-hub-id and --base-revision it sets the "
        "record's provenance after the fact, once every file in it is checked against the Hub",
    )
    parser.add_argument(
        "--base-hub-id",
        dest="base_hub_id",
        default=None,
        metavar="OWNER/NAME",
        help="the Hub repo the base folder was downloaded from. Sets the record's provenance, after "
        "the files are verified against that repo at --base-revision",
    )
    parser.add_argument(
        "--base-revision",
        dest="base_revision",
        default=None,
        metavar="COMMIT",
        help="the full commit of --base-hub-id the base folder was downloaded at",
    )
    parser.add_argument(
        "--effective-size",
        dest="effective_size",
        default=None,
        metavar="SIZE",
        help="the size the base's publisher sells it as, when the weight count differs (4B for an "
        "E4B model); shown beside the count in the Parameters row",
    )
    parser.add_argument(
        "--use-note",
        dest="use_note",
        default=None,
        metavar="FILE",
        help="a text file holding one plain paragraph on how the model may be used, shown under "
        "Intended use; the card's prose rules apply to it",
    )
    args = parser.parse_args(argv)
    if args.base_folder or args.base_hub_id or args.base_revision:
        given = {
            "--base-folder": args.base_folder,
            "--base-hub-id": args.base_hub_id,
            "--base-revision": args.base_revision,
        }
        missing = [flag for flag, value in given.items() if not value]
        if missing:
            print(
                f"provenance not set, nothing was written: {', '.join(missing)} must be given with the others",
                file=sys.stderr,
            )
            return 2
        try:
            summary = provenance.set_after_the_fact(args.source, args.base_folder, args.base_hub_id, args.base_revision)
        except provenance.ProvenanceRefused as error:
            print("provenance refused, nothing was written: " + " ".join(error.reasons), file=sys.stderr)
            return 2
        print(
            f"provenance set from {args.base_hub_id} at {summary['hub_commit']}: {summary['files_checked']} files "
            f"checked, {summary['weights_checked']} of them weights; {len(summary['not_checked'])} local file(s) "
            "not on the Hub were not checked"
        )
    try:
        note = Path(args.use_note).read_text(encoding="utf-8") if args.use_note else None
    except (OSError, UnicodeDecodeError) as error:
        print(
            f"card not written: the use note {args.use_note} could not be read ({type(error).__name__}: {error})",
            file=sys.stderr,
        )
        return 2
    extras = {
        key: value for key, value in (("effective_size", args.effective_size), ("use_note", note)) if value is not None
    }
    if args.gguf_hub and not args.gguf:
        print(
            "card refused: --gguf-hub names the GGUF files' digests, so it needs --gguf with their folder",
            file=sys.stderr,
        )
        return 2
    try:
        hub = parse_gguf_hub(args.gguf_hub) if args.gguf_hub else None
        if args.gguf:
            written, removed = (
                [write_gguf_folder(args.gguf, args.source, args.licence, args.licence_link, hub=hub, **extras)],
                0,
            )
        else:
            written, removed = write_folder(args.source, args.licence, args.licence_link, **extras)
    except CardRefused as error:
        print(f"card refused: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"card not written: {error.filename or args.source} ({type(error).__name__}: {error})", file=sys.stderr)
        return 2
    for path in written:
        print(f"wrote {path}")
    if hub is not None:
        print(f"wrote {Path(args.gguf) / DIGEST_RECORD_FILE}")
    if removed:
        print(f"removed {removed} machine detail(s) from the public copy of the results")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
