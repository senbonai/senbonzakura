# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""What each base model licence asks of a published, edited copy, and the licences that are refused.

`key_of` turns a licence id (with the Hub's `license_name` for `other`) into the key of `LICENCES`. `refusal` says why a
model may not be edited and published at all. `write_required_files` puts in a folder the licence files the copy has to
carry, so a card never goes out without them.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .crashsafe import atomic_write

#: The Apache License 2.0 text as apache.org serves it at /licenses/LICENSE-2.0.txt.
APACHE_TEXT = Path(__file__).resolve().parent / "data" / "licences" / "apache-2.0.txt"
APACHE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
#: The Health AI Developer Foundations Terms of Use (15 November 2024) with the Prohibited Use Policy
#: (14 November 2024) they incorporate, as developers.google.com serves them.
HAI_DEF_TEXT = APACHE_TEXT.with_name("health-ai-developer-foundations.txt")
HAI_DEF_SHA256 = "6b39412ec35de8ff554236d2cd71849772dee73a015b2e4b23279230cf46d8ce"


@dataclass(frozen=True)
class Licence:
    """One licence a card can publish under."""

    id: str
    title: str
    #: True when the Hub has no id for it, so the front matter says `other` and names it.
    other: bool = False
    #: Words an edited copy's name has to begin with.
    name_prefix: str | None = None
    #: A line the card shows at its top.
    banner: str | None = None
    #: Sentences the card's licence section adds.
    terms: tuple = ()
    #: The exact text of a `NOTICE` file the copy has to carry.
    notice: str | None = None
    #: What a newly written `NOTICE` says after that text.
    notice_more: str | None = None
    #: The bundled licence text, added when the base ships no licence file. None when the text carries the base
    #: publisher's own copyright line, so it can only come from the base.
    text: Path | None = None
    #: The only base model ids this licence is supported for, by their start. None for any.
    base_prefix: str | None = None


LLAMA_NOTICE = (
    "Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright \u00a9 Meta Platforms, Inc. All Rights "
    "Reserved."
)

#: Llama 3.2 Community License, 1.b.i: a distributed derivative must "(A) provide a copy of this Agreement" and
#: "(B) prominently display 'Built with Llama'", and a model made from it must "include 'Llama' at the beginning of
#: any such AI model name". 1.b.iii asks for the attribution notice in a "Notice" text file, and 1.b.iv binds use to
#: the Acceptable Use Policy.
_LLAMA = Licence(
    id="llama3.2",
    title="Llama 3.2 Community License",
    name_prefix="Llama",
    banner="Built with Llama",
    terms=(
        "Built with Llama. The weight files have been changed from the base model by Senbonzakura.",
        ("A copy of the agreement and the attribution notice (the `NOTICE` file) are in this repository. Any use must "
         "follow Meta's [Acceptable Use Policy](https://www.llama.com/llama3_2/use-policy)."),
    ),
    notice=LLAMA_NOTICE,
)

#: LFM Open License v1.0, section 4: give recipients "a copy of this License" (a), and "cause any modified files to
#: carry prominent notices stating that You changed the files" (b). Section 5: Commercial Use is conditioned on "not
#: exceeding the Threshold", "annual revenue of 10 million United States dollars ($10,000,000) or more", and 5(c) the
#: Threshold does not apply to a qualified non profit body's use "for Non-Commercial or Research Purposes".
_LFM = Licence(
    id="lfm1.0",
    title="LFM Open License v1.0",
    other=True,
    terms=(
        "The weight files have been changed from the base model by Senbonzakura.",
        ("**Commercial use is limited.** The licence does not cover commercial use by a legal entity whose annual "
         "revenue is 10 million US dollars or more. That limit does not apply to a qualified non profit "
         "organisation using the model for research or other purposes that are not commercial."),
    ),
)

#: MIT: "The above copyright notice and this permission notice shall be included in all copies or substantial portions
#: of the Software."
_MIT = Licence(
    id="mit",
    title="MIT License",
    terms=("The copyright and permission notice of the base model is in the licence file of this repository.",),
)

#: Apache License 2.0, section 4(a): "You must give any other recipients of the Work or Derivative Works a copy of this
#: License".
_APACHE = Licence(id="apache-2.0", title="Apache License 2.0", text=APACHE_TEXT)

HAI_DEF_TERMS_URL = "https://developers.google.com/health-ai-developer-foundations/terms"
HAI_DEF_POLICY_URL = "https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy"

#: Health AI Developer Foundations Terms of Use, 3.1: pass on the 3.2 use restrictions and tell recipients of them,
#: give them a copy of the agreement, mark modified files, and include a "Notice" text file with the sentence below.
_HAI_DEF = Licence(
    id="health-ai-developer-foundations",
    title="Health AI Developer Foundations Terms of Use",
    other=True,
    terms=(
        "The weight files have been changed from the base model by Senbonzakura.",
        ("**Use restrictions apply.** This model is subject to the use restrictions in Section 3.2 of the terms, "
         f"including the [Prohibited Use Policy]({HAI_DEF_POLICY_URL}). By downloading or using these files you agree "
         "to them, and anyone you pass the model to must agree to them too."),
        "A copy of the terms and the policy (the `LICENSE` file) and the `NOTICE` file are in this repository.",
    ),
    notice=(f"HAI-DEF is provided under and subject to the Health AI Developer Foundations Terms of Use found at "
            f"{HAI_DEF_TERMS_URL}"),
    notice_more=(
        "This is a Model Derivative of HAI-DEF. Senbonzakura modified the model weight files, so they differ from the "
        "files Google published.\n\n"
        "It is subject to the use restrictions in Section 3.2 of those Terms of Use, including the Prohibited Use "
        f"Policy at {HAI_DEF_POLICY_URL}. Anyone who uses or distributes it must follow them. A copy of the terms and "
        "the policy is in the LICENSE file."
    ),
    text=HAI_DEF_TEXT,
    base_prefix="google/medgemma-",
)

LICENCES = {licence.id: licence for licence in (_APACHE, _MIT, _LLAMA, _LFM, _HAI_DEF)}

GEMMA_3_REFUSAL = (
    "Gemma 3 is not edited or published: its use policy bans attempts to override or circumvent safety filters"
)


def key_of(licence, licence_name=None):
    """The `LICENCES` key for a licence id, reading `other` through the Hub's `license_name`."""
    return licence_name if licence == "other" else licence


def refusal(base_id, licence, model_type=None):
    """Why this model may not be edited and published, or None. Gemma 4 is Apache 2.0 and is not refused."""
    name = str(base_id).rsplit("/", 1)[-1].lower().replace("_", "-")
    kind = str(model_type or "").lower()
    if licence == "gemma" or kind.startswith("gemma3") or "gemma-3" in name or "gemma3" in name:
        return f"{base_id}: {GEMMA_3_REFUSAL}."
    return None


def base_refusal(base_id, key):
    """Why the licence `key` cannot be used for a copy of this base model, or None."""
    licence = LICENCES.get(key)
    if licence is None or licence.base_prefix is None or str(base_id).startswith(licence.base_prefix):
        return None
    return f"{base_id}: the {licence.title} are supported for {licence.base_prefix} models only."


def licence_files(folder):
    """The licence, notice and use policy files a folder holds, by name, sorted."""
    return sorted(
        path.name
        for path in Path(folder).iterdir()
        if path.is_file() and (path.name.startswith(("LICENSE", "NOTICE")) or path.name == "USE_POLICY.md")
    )


def _write(path, text):
    with atomic_write(path) as handle:
        handle.write(text)


def write_required_files(folder, key):
    """Put in `folder` what the licence `key` asks a copy to carry. Returns why it cannot, or None.

    The Apache 2.0 and Health AI Developer Foundations texts are added when the base ships none. A `NOTICE` a licence
    asks for is written with its exact line, keeping any other text the base's own notice has. Every other licence's
    text must already be there, because it carries the base publisher's copyright line.
    """
    licence = LICENCES.get(key)
    if licence is None:
        return None
    folder = Path(folder)
    has_text = any(name.startswith("LICENSE") for name in licence_files(folder))
    if not has_text:
        if licence.text is None:
            return (
                f"{folder} has no LICENSE file, and the {licence.title} asks every copy to carry its text. Copy the "
                "base model's LICENSE file into the folder"
            )
        _write(folder / "LICENSE", licence.text.read_text(encoding="utf-8"))
    if licence.notice is not None:
        target = folder / "NOTICE"
        old = target.read_text(encoding="utf-8") if target.is_file() else ""
        if licence.notice not in old:
            # A linked base file is replaced, never written through.
            new = "\n\n".join(part for part in (old.rstrip(), licence.notice, licence.notice_more) if part)
            _write(target, f"{new}\n")
    return None
