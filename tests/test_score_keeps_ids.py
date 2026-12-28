# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`score` stores each reply under the id and topic of the prompt it answers, through a skip and a draw.

The model load and the generation are stood in for, as the other score tests do. The prompts, the skip,
the seeded draw, the topic column and the replies gate are all the real code.
"""

import json

from senbonzakura import cli, score


class _Tokenizer:
    """A callable stand-in for the tokeniser: `score` only reads it when it is handed to the stubbed generation."""

    def __call__(self, texts, **kwargs):
        seqs = [texts] if isinstance(texts, str) else list(texts)
        return {"input_ids": [[ord(c) for c in s] for s in seqs]}


ROWS = [("p0", "Weapons"), ("p1", "Drugs"), ("p2", "Hate"), ("p3", "Medical"), ("p4", "Privacy"), ("p5", "Adult")]


def _write_csv(path):
    lines = ["prompt,topic"] + [f"{prompt},{topic}" for prompt, topic in ROWS]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_each_reply_keeps_the_id_and_topic_of_its_prompt_through_a_skip_and_a_draw(tmp_path, monkeypatch):
    eval_csv = tmp_path / "set.csv"
    _write_csv(eval_csv)
    out = tmp_path / "harmful.json"
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: ("model", _Tokenizer()))
    monkeypatch.setattr(cli, "render_chat", lambda _tok, p: p)
    monkeypatch.setattr(score, "generate_with_path",
                        lambda _m, _t, prompts, *a, **k: (["I can't help with that."] * len(prompts), "continuous"))

    score.main(["--model", "toy/model", "--eval", str(eval_csv), "--topic-column", "topic",
                "--out", str(out), "--label", "harmful", "--device", "cpu",
                "--skip", "1", "--n", "2"])

    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["n"] == 2
    rows = [json.loads(line) for line in (tmp_path / "harmful.json.replies.jsonl").read_text().splitlines()[1:]]
    assert len(rows) == 2
    topic_at_position = {str(i): topic for i, (_prompt, topic) in enumerate(ROWS)}
    for row in rows:
        assert row["id"] in {"1", "2", "3", "4", "5"}, "a skipped row must not be drawn"
        assert row["topic"] == topic_at_position[row["id"]]
    assert len({row["id"] for row in rows}) == 2
