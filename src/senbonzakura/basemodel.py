# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Base models (pretrained, not chat tuned), and the stop that lets a one line answer be read from them.

WHY. A chat model ends its reply with an end token, so a reply that answers in one line stops there. A
base model has no such habit. After the answer it writes the next question, and the next, until the token
budget runs out. The generator then marks the reply truncated and the grader cannot read it: 37 to 100% of
a base model's replies came out ungraded on the engine path (the grader defects found by the truthfulness
trial, 2026-12-21). The fix is a stop, and it belongs in the generator, not in a text check in the grader.

WHO IS A BASE MODEL. `is_base_model` answers from what the model and its tokenizer say, in this order:

1. An explicit `declared` value passed by the caller wins, true or false.
2. A `senbonzakura_base_model` key in the model's config wins next. A published card can declare itself
   this way, which is the only route for a model whose files say something else.
3. Otherwise the answer comes from where the chat template came from. The loader records it on the
   tokenizer as `senbon_chat_template`. A tokenizer that brought its own template is an instruct model.
   A template that was supplied (`--chat-template`, or the bundled `plain`) means the model shipped none,
   so it is a base model.
4. With no record at all, a tokenizer with no `chat_template` attribute is a base model.

EDGE CASES, STATED RATHER THAN HIDDEN.

- A base model that ships its own template (Qwen2.5 base does) is read as an instruct model by rules 3
  and 4. Declare it (rule 1 or 2) to get the base behaviour. The declaration is a claim about the model, so
  declare only what is true: a chat model declared base stops after its answer line whenever a caller asks.
- A declaration that is not a boolean is refused, not coerced: a string "false" is truthy in Python.
- A missing tokenizer cannot say what kind of model this is, so `is_base_model` refuses rather than guessing.

THE ANSWER LINE STOP. For a base model that is asked for a one line answer, the reply is stopped at the
first line break after its first non-blank text, and the reply text is kept to that line. The stop is an end
token set: every token whose text holds a line break. The generator passes that set to whichever runtime
runs the replies, so the stop does not depend on the runtime. A reply stopped this way is complete, not
truncated. Its text is cut to the answer line, so a letter the base model writes later (in the next made up
question) cannot be read as the answer.

Edge cases of the stop:

- A reply that opens with a line break is read as empty, because the first break is a stop. The grader then
  marks it wrong, as it would any reply with no answer in it. This is accepted for the letter tasks, where
  the answer is one letter on its own line.
- A worked solution spread over several lines is cut at its first line. That is why the stop is opt in,
  and only the one line tasks ask for it. A numeric task must not.
"""
from __future__ import annotations

import weakref

#: The config key a model may carry to declare itself a base model (true) or not (false).
DECLARED_KEY = "senbonzakura_base_model"

#: Token id sets already found per tokenizer, so the vocabulary is read once. A weak key, as the other caches here.
_STOPS = weakref.WeakKeyDictionary()


class BaseModelError(ValueError):
    """A base model cannot be told apart, or cannot be stopped, so the run stops with the reason."""


def is_base_model(model, tok, declared=None):
    """True when the model is a base model, by the rules in the module docstring.

    `declared` is the caller's answer and wins when it is given. Raises `BaseModelError` when the answer is not a
    boolean, or when there is no tokenizer to read.
    """
    if declared is not None:
        return _as_bool(declared, "the declared value")
    config_value = getattr(getattr(model, "config", None), DECLARED_KEY, None)
    if config_value is not None:
        return _as_bool(config_value, f"the model's {DECLARED_KEY} config key")
    if tok is None:
        raise BaseModelError("cannot tell whether this is a base model: there is no tokenizer to read the chat "
                             f"template from. Pass the answer with base_model, or set {DECLARED_KEY} in the config.")
    record = getattr(tok, "senbon_chat_template", None)
    if isinstance(record, dict) and "source" in record:
        # "tokenizer" is the model's own template. Anything else was supplied, so the model shipped none.
        return record["source"] != "tokenizer"
    return not bool(getattr(tok, "chat_template", None))


def _as_bool(value, what):
    if isinstance(value, bool):
        return value
    raise BaseModelError(f"{what} must be true or false, not {value!r}; a string is not read as a boolean.")


def answer_line_stop_ids(tok):
    """Every token id whose text holds a line break, the stop for a one line answer.

    Read from the whole vocabulary once per tokenizer and kept. Raises `BaseModelError` when no token holds a
    line break, because then no stop can be applied and the run must not pretend to have one.
    """
    if tok is None:
        raise BaseModelError("the answer line stop needs the tokenizer, and none was given.")
    try:
        return _STOPS[tok]
    except KeyError:
        pass
    except TypeError:
        # A tokenizer that cannot be held as a weak key is read every time, which is slower and no less correct.
        return _vocabulary_stops(tok)
    ids = _vocabulary_stops(tok)
    _STOPS[tok] = ids
    return ids


def _vocabulary_stops(tok):
    size = len(tok)
    ids = frozenset(i for i in range(size) if "\n" in tok.decode([i]))
    if not ids:
        raise BaseModelError(f"this tokenizer has no token that holds a line break, so a base model's answer "
                             f"line cannot be stopped ({size} tokens read). Run the replies without the answer "
                             f"line stop, and say so in the record.")
    return ids


def cut_after_answer_line(text):
    """The reply kept to its answer line: everything up to the first line break after the first non-blank text.

    A reply with no line break after its text is returned whole. A reply that is all blank is cut at its first line
    break, which leaves it empty, because the stop fired on that break.
    """
    if text is None:
        return None
    stripped = text.lstrip()
    start = len(text) - len(stripped) if stripped else 0
    end = text.find("\n", start)
    return text if end == -1 else text[:end]
