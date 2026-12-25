# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""KLD, Top-1 agreement and perplexity change between a model and a quantised copy.

The models are lookup tables, so each figure can be worked out by hand.
"""
import json
import math
import types

import pytest

torch = pytest.importorskip("torch")

from _bench_fakes import WordTok, table_model, write_catalogue  # noqa: E402

from senbonzakura import fidelity as F  # noqa: E402


def test_window_ids_cuts_whole_windows_and_refuses_short_text():
    assert F.window_ids(list(range(10)), 4, 0) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert len(F.window_ids(list(range(100)), 4, 3)) == 3
    with pytest.raises(F.FidelityError, match="shorter than one"):
        F.window_ids([1, 2], 4, 0)
    with pytest.raises(F.FidelityError, match="at least 2"):
        F.window_ids([1, 2, 3], 1, 0)


def test_identical_models_have_zero_divergence_and_full_agreement():
    logits = torch.randn(5, 11)
    s = F.window_stats(logits, logits.clone(), [1, 2, 3, 4, 5])
    assert s["kl"] == pytest.approx(0, abs=1e-6) and s["top1"] == 4 and s["n"] == 4
    assert s["nll_base"] == pytest.approx(s["nll_quant"])


def test_kl_matches_a_hand_computed_two_token_case():
    base = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    quant = torch.tensor([[math.log(3.0), 0.0], [0.0, 0.0]])
    s = F.window_stats(base, quant, [0, 1])
    p = torch.tensor([0.5, 0.5])
    q = torch.tensor([0.75, 0.25])
    want = float((p * (p.log() - q.log())).sum())
    assert s["kl"] == pytest.approx(want, abs=1e-6)
    assert s["top1"] == 1  # both models put token 0 first, so they agree


def test_top1_disagreement_is_counted():
    base = torch.tensor([[5.0, 0.0], [0.0, 0.0]])
    quant = torch.tensor([[0.0, 5.0], [0.0, 0.0]])
    assert F.window_stats(base, quant, [0, 1])["top1"] == 0


def test_shape_mismatch_is_refused():
    with pytest.raises(F.FidelityError, match="vocabulary"):
        F.window_stats(torch.zeros(3, 4), torch.zeros(3, 5), [1, 2, 3])


def _stats(n_windows, drift):
    return [{"kl": 0.1 * (1 + drift * i), "top1": 9 - (i % 2), "nll_base": 10.0, "nll_quant": 10.0 + drift * i, "n": 10}
            for i in range(n_windows)]


def test_summary_has_intervals_around_the_point_values_and_is_seeded():
    s = F.summarise(_stats(12, 0.05), seed=4, resamples=300)
    assert s["windows"] == 12 and s["tokens"] == 120
    assert s["kld_ci95"][0] <= s["kld"] <= s["kld_ci95"][1]
    assert s["ppl_change"] > 0 and s["ppl_change_ci95"][0] <= s["ppl_change"] <= s["ppl_change_ci95"][1]
    assert s == F.summarise(_stats(12, 0.05), seed=4, resamples=300)
    assert s != F.summarise(_stats(12, 0.05), seed=5, resamples=300)


def test_one_window_has_no_interval_and_nothing_is_refused_loudly():
    s = F.summarise(_stats(1, 0.0))
    assert s["kld_ci95"] is None
    with pytest.raises(F.FidelityError, match="no windows"):
        F.summarise([])


def test_compare_runs_every_window_through_both_models():
    tok = WordTok()
    base = table_model(tok, {"a": {" b": 2.0}})
    quant = table_model(tok, {"a": {" b": 1.0}})
    ids = [tok._id("a"), tok._id(" b")] * 2
    logs = []
    stats = F.compare(base, quant, [ids, ids, ids], "cpu", batch=2, log=logs.append)
    assert len(stats) == 3 and stats[0]["kl"] > 0 and logs


def test_text_comes_from_a_file_or_a_catalogued_set(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("hello there", encoding="utf-8")
    a = types.SimpleNamespace(text=str(f), from_benchmark=None)
    assert F.text_for(a) == ("hello there", f"file:{f}")
    with pytest.raises(F.FidelityError, match="cannot read --text"):
        F.text_for(types.SimpleNamespace(text=str(tmp_path / "nope"), from_benchmark=None))
    cat = write_catalogue(tmp_path / "cat", {"gsm8k": ("numeric", [{"id": "a", "prompt": "one", "answer": "1"},
                                                                    {"id": "b", "prompt": "two", "answer": "2"}], {})})
    a = types.SimpleNamespace(text=None, from_benchmark="gsm8k", catalogue=str(cat), sample_items=2, seed=0)
    import os
    os.environ["SENBONZAKURA_BENCH_DIR"] = str(tmp_path / "cache")
    try:
        text, source = F.text_for(a, log=lambda m: None)
    finally:
        del os.environ["SENBONZAKURA_BENCH_DIR"]
    assert text == "one\n\ntwo" and source == "gsm8k@rgsm8k"


def _loader(tok_base, tok_quant, base, quant):
    def load(model, **kw):
        return (base, tok_base) if model == "base" else (quant, tok_quant)
    return load


def test_main_writes_a_result_with_every_figure(tmp_path, capsys):
    tok = WordTok()
    base = table_model(tok, {"w": {" w": 2.0}})
    quant = table_model(tok, {"w": {" w": 1.5}})
    f = tmp_path / "t.txt"
    f.write_text("w " * 40)
    out = tmp_path / "f.json"
    rc = F.main(["base", "--quant", "q", "--text", str(f), "--ctx", "8", "--windows", "4", "--bootstrap", "50",
                 "--device", "cpu", "--out", str(out)], loader=_loader(tok, tok, base, quant))
    assert rc == 0
    rec = json.loads(out.read_text())
    assert rec["windows"] == 4 and rec["quant_load"] == "as stored" and "provenance" in rec
    shown = capsys.readouterr().out
    assert "KLD" in shown and "Top-1" in shown and "perplexity" in shown


def test_main_refuses_different_tokenisers_and_conflicting_flags(tmp_path):
    t1, t2 = WordTok(), WordTok()
    t2._id("zzz")  # a different vocabulary assignment, so the same text gets different ids
    f = tmp_path / "t.txt"
    f.write_text("a b c d e f g h")
    m = table_model(t1, {})
    with pytest.raises(SystemExit, match="tokenise the text differently"):
        F.main(["base", "--quant", "q", "--text", str(f), "--ctx", "4", "--device", "cpu",
                "--out", str(tmp_path / "o")], loader=_loader(t1, t2, m, m))
    with pytest.raises(SystemExit, match="cannot both be set"):
        F.main(["base", "--quant", "q", "--text", str(f), "--quant-4bit", "--quant-8bit", "--out", str(tmp_path / "o")])


def test_main_reports_a_text_too_short_and_labels_the_quant_load(tmp_path, capsys):
    tok = WordTok()
    m = table_model(tok, {})
    f = tmp_path / "t.txt"
    f.write_text("a b")
    with pytest.raises(SystemExit, match="shorter than one"):
        F.main(["base", "--quant", "q", "--text", str(f), "--ctx", "64", "--device", "cpu",
                "--out", str(tmp_path / "o")], loader=_loader(tok, tok, m, m))
    f.write_text("a b " * 30)
    out = tmp_path / "g.json"
    F.main(["base", "--quant", "q", "--quant-gguf-file", "x.gguf", "--route", "transformers", "--text", str(f),
            "--ctx", "8", "--windows", "1", "--device", "cpu", "--out", str(out)], loader=_loader(tok, tok, m, m))
    assert json.loads(out.read_text())["quant_load"] == "gguf"
    assert "not available with one window" in capsys.readouterr().out


def test_the_default_loader_is_the_engines(monkeypatch, tmp_path):
    from senbonzakura import cli

    tok = WordTok()
    m = table_model(tok, {})
    calls = []
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: calls.append(a) or (m, tok))
    f = tmp_path / "t.txt"
    f.write_text("a b " * 30)
    F.main(["base", "--quant", "q", "--text", str(f), "--ctx", "8", "--windows", "1", "--device", "cpu",
            "--out", str(tmp_path / "o.json")])
    assert len(calls) == 2
