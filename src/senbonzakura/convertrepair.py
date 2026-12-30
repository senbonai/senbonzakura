# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Give the vendored converter the fields it reads and a current `transformers` save no longer writes.

The converter predates what `transformers` 5 writes: it reads `rotary_pct` and `num_hash_layers`, which are now
spelt inside `rope_parameters` and `mlp_layer_types`, and it chooses Phi's tokeniser route by a class name that a
save replaces with `TokenizersBackend`. Each repair is derived from what the checkpoint already says, and is
written to a view of the folder, so the checkpoint itself is never changed.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import heldpath

CONFIG = "config.json"
TOKENIZER = "tokenizer.json"
TOKENIZER_CONFIG = "tokenizer_config.json"

#: What the converter prints when the tokeniser no longer puts the beginning token in front of a prompt.
BOS_FAILURE = "BPE pre-tokenizer was not recognized"


def _read(path):
    """The JSON object in a file, or None when there is no such object to repair."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return doc if isinstance(doc, dict) else None


def as_written(cfg):
    """A config the converter reads from the file, not through `transformers`.

    The converter loads a config with `AutoConfig`, which drops `rotary_pct` and `num_hash_layers` again, and falls
    back to the file itself when `AutoConfig` cannot name the model type. It picks its converter class by
    `architectures`, which is left alone.
    """
    return json.dumps({**cfg, "model_type": f"{cfg.get('model_type')}-as-written"}, indent=2)


def repairs(model_dir):
    """The files to replace before converting, as ({name: text}, [what was done])."""
    d = Path(model_dir)
    cfg = _read(d / CONFIG) or {}
    arch = str((cfg.get("architectures") or [""])[0])
    files, done = {}, []

    partial = (cfg.get("rope_parameters") or {}).get("partial_rotary_factor")
    if arch.startswith("GPTNeoX") and partial is not None:
        files[CONFIG] = as_written({**cfg, "rotary_pct": cfg.get("rotary_pct", partial)})
        done.append(f"rotary_pct={cfg.get('rotary_pct', partial)}, from the config as written")

    kinds = cfg.get("mlp_layer_types")
    if arch.startswith("DeepseekV4") and isinstance(kinds, list):
        n = cfg.get("num_hash_layers", kinds.count("hash_moe"))
        if kinds[:n] == ["hash_moe"] * n and "hash_moe" not in kinds[n:]:
            files[CONFIG] = as_written({**cfg, "num_hash_layers": n})
            done.append(f"num_hash_layers={n}, from the config as written")

    tok_cfg = _read(d / TOKENIZER_CONFIG)
    if (arch.startswith("Phi3") and tok_cfg is not None and tok_cfg.get("tokenizer_class") != "GPT2Tokenizer"
            and not (d / "tokenizer.model").is_file()):
        model = (_read(d / TOKENIZER) or {}).get("model") or {}
        if model.get("type") == "BPE":
            files[TOKENIZER_CONFIG] = json.dumps({**tok_cfg, "tokenizer_class": "GPT2Tokenizer"}, indent=2)
            done.append("tokenizer_class=GPT2Tokenizer, since the tokeniser is BPE and there is no tokenizer.model")
    return files, done


def bos_token(model_dir, tokenizer):
    """The beginning token as (text, id), or None when the folder does not name one the tokeniser holds."""
    d = Path(model_dir)
    named = (_read(d / TOKENIZER_CONFIG) or {}).get("bos_token")
    if isinstance(named, dict):
        named = named.get("content")
    wanted_id = (_read(d / CONFIG) or {}).get("bos_token_id")
    for entry in tokenizer.get("added_tokens") or []:
        if (entry.get("content") == named) if named else (entry.get("id") == wanted_id):
            return entry["content"], entry["id"]
    return None


def bos_repair(model_dir):
    """Put the beginning token back in front of an encoded prompt, or return None when that cannot apply.

    `transformers` 5 loads these tokenisers from `tokenizer.json` alone and ignores `add_bos_token`, and the
    converter identifies a pre tokeniser by hashing an encoding that includes the token. The converter still
    refuses a hash it does not know, so a wrong guess cannot produce a file.
    """
    d = Path(model_dir)
    tok_cfg, tokenizer = _read(d / TOKENIZER_CONFIG), _read(d / TOKENIZER)
    if tok_cfg is None or tokenizer is None:
        return None
    found = bos_token(d, tokenizer)
    if found is None:
        return None
    text, ident = found
    first = {"SpecialToken": {"id": text, "type_id": 0}}
    template = {"type": "TemplateProcessing",
                "single": [first, {"Sequence": {"id": "A", "type_id": 0}}],
                "pair": [first, {"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
                "special_tokens": {text: {"id": text, "ids": [ident], "tokens": [text]}}}
    existing = tokenizer.get("post_processor")
    if existing and text in json.dumps(existing):
        post = existing
    else:
        post = {"type": "Sequence", "processors": [existing, template]} if existing else template
    return {TOKENIZER: json.dumps({**tokenizer, "post_processor": post}),
            TOKENIZER_CONFIG: json.dumps({**tok_cfg, "add_bos_token": True}, indent=2)}


def view(source, parent, files):
    """A folder of links to `source` under `parent`, with `files` written in place of their links.

    It keeps the source's own name, which the converter stamps into the model's metadata.
    """
    src = Path(source)
    work = Path(parent) / src.resolve().name
    work.mkdir(parents=True)
    for p in src.iterdir():
        if p.name not in files:
            (work / p.name).symlink_to(heldpath.link_target(p))
    for name, text in files.items():
        (work / name).write_text(text, encoding="utf-8")
    return work
