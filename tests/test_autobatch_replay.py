# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Replaying a run's batches: the same sizes and order, or a refusal. Never another size.

The command tests run `score`, `capability` and `suite run` for real on a tiny random Llama built here. A recorded
size is edited in the result file first, so a replay that chose its own sizes would be caught.
"""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from test_autobatch import CELL, GIB, Card  # noqa: E402
from test_benchmarks import ns, write_catalogue  # noqa: E402
from test_generation_runtime import PROMPTS, _tiny_model, _tiny_tokenizer  # noqa: E402

from senbonzakura import autobatch as B  # noqa: E402
from senbonzakura import benchmarks, capability, cli, greedy, score  # noqa: E402

pytestmark = pytest.mark.xdist_group("real-model")

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")
TEXTS = [p * n for n in (1, 3) for p in PROMPTS]


def quiet(_line):
    pass


def recorded(lengths, max_new=10, card=None):
    card = card or Card()
    _, record = B.run(lengths, max_new, card.writer(lengths, max_new), memory=card, cell=4 * CELL, log=quiet,
                      digest=B.input_digest(lengths, max_new))
    return card, record


def replay(lengths, record, card, max_new=10):
    return B.run(lengths, max_new, card.writer(lengths, max_new), memory=None, log=quiet, replay=record,
                 digest=B.input_digest(lengths, max_new))


# THE BATCHES

def test_a_replay_writes_the_recorded_batches_on_a_card_that_would_have_chosen_others():
    lengths = [(7 * i) % 90 + 5 for i in range(80)]
    first, record = recorded(lengths)
    other = Card(free=2 * GIB)
    _, chosen = recorded(lengths, card=Card(free=2 * GIB))
    assert chosen["sizes"] != record["sizes"]
    results, again = replay(lengths, record, other)
    assert other.calls == first.calls
    assert results == [f"reply {i}" for i in range(80)]
    assert again == {**record, "replayed": True}


def test_a_replay_of_a_replay_is_the_same_record():
    lengths = [20] * 30
    _, record = recorded(lengths)
    _, again = replay(lengths, record, Card())
    _, third = replay(lengths, again, Card())
    assert third == again


@pytest.mark.parametrize(("lengths", "max_new"), [([20] * 29, 10), ([20] * 29 + [21], 10), ([20] * 30, 11)])
def test_a_replay_refuses_other_prompts_or_another_budget(lengths, max_new):
    _, record = recorded([20] * 30)
    card = Card()
    with pytest.raises(B.ReplayError, match="not the prompts and reply budget"):
        replay(lengths, record, card, max_new=max_new)
    assert card.calls == []


def test_a_replay_refuses_a_record_whose_sizes_do_not_cover_the_prompts():
    _, record = recorded([20] * 30)
    with pytest.raises(B.ReplayError, match="not the prompts"):
        replay([20] * 30, {**record, "sizes": record["sizes"][:-1]}, Card())


def test_a_replay_refuses_a_batch_the_card_cannot_fit_and_tries_no_other_size():
    lengths = [100] * 40
    _, record = recorded(lengths)
    assert record["sizes"][:2] == [6, 12]
    small = Card(holds=110 * CELL * 10)
    with pytest.raises(B.ReplayError, match="can't fit the recorded batch of 12 \\(from reply 7 of 40\\)"):
        replay(lengths, record, small)
    assert [len(c) for c in small.calls] == [6]


def test_a_replay_passes_any_other_error_on():
    _, record = recorded([20] * 4)

    def broken(_positions):
        raise ValueError("not memory")

    with pytest.raises(ValueError, match="not memory"):
        B.run([20] * 4, 10, broken, memory=None, log=quiet, replay=record, digest=record["input_digest"])


def test_the_digest_follows_the_tokens_and_the_budget():
    assert B.input_digest([[1, 2], [3]], 4) == B.input_digest([[1, 2], [3]], 4)
    assert B.input_digest([[1, 2], [3]], 4) != B.input_digest([[3], [1, 2]], 4)
    assert B.input_digest([[1, 2], [3]], 4) != B.input_digest([[1, 2], [3]], 5)


# THE LOG OF A RUN

def test_a_run_that_needs_more_or_fewer_passes_than_recorded_is_refused():
    model = _tiny_model(_tiny_tokenizer())
    ids = [[5, 6], [7]]

    def write(positions):
        return list(positions), 4

    B.start(model)
    B.run_for(model, ids, 2, write, log=quiet)
    [record] = B.records(model)

    B.start(model, [record])
    with pytest.raises(B.ReplayError, match="made 0"):
        B.finish(model)
    assert B.run_for(model, ids, 2, write, log=quiet) == [0, 1]
    B.finish(model)
    with pytest.raises(B.ReplayError, match="needs another"):
        B.run_for(model, ids, 2, write, log=quiet)


def test_a_model_nobody_can_follow_keeps_no_log_and_refuses_a_replay():
    nothing = object()
    assert B.start(nothing).replay is None
    assert B.records(nothing) == []
    B.finish(nothing)
    with pytest.raises(B.ReplayError, match="can't be followed"):
        B.start(nothing, [{}])


def test_a_model_written_by_continuous_batching_cannot_replay(monkeypatch):
    model = _tiny_model(_tiny_tokenizer())
    B.refuse_continuous(model, "padded", quiet)
    monkeypatch.setattr(greedy, "why_not_continuous", lambda _model: None)
    other = _tiny_model(_tiny_tokenizer())
    with pytest.raises(B.ReplayError, match="continuous batching"):
        B.refuse_continuous(other, "continuous", quiet)


# THE RESULT FILE

GOOD = {"order": B.ORDER, "sizes": [2, 1], "input_digest": "a" * 64}


def saved(tmp_path, document):
    path = tmp_path / "result.json"
    path.write_text(document if isinstance(document, str) else json.dumps(document), encoding="utf-8")
    return str(path)


def test_the_record_is_read_from_a_result_and_from_one_behaviour_of_a_set(tmp_path):
    block = {"generation": {"padded_batching": [GOOD]}}
    assert B.read_replay(saved(tmp_path, block)) == [GOOD]
    path = saved(tmp_path, {"behaviours": {"refusal": block}})
    assert B.read_replay(path, behaviour="refusal") == [GOOD]
    with pytest.raises(B.ReplayError, match="Name one of them with --behaviour"):
        B.read_replay(path)


@pytest.mark.parametrize("document", [{}, [], {"generation": None}, {"generation": {"engine": "padded"}},
                                      {"behaviours": {"refusal": 3}}])
def test_a_result_with_no_record_is_refused(tmp_path, document):
    with pytest.raises(B.ReplayError, match="records no auto sized batches"):
        B.read_replay(saved(tmp_path, document), behaviour="refusal")


@pytest.mark.parametrize("passes", [
    {}, [], [3], [{**GOOD, "order": "shortest first"}], [{**GOOD, "sizes": [0]}], [{**GOOD, "sizes": [True]}],
    [{**GOOD, "sizes": [1.5]}], [{**GOOD, "sizes": "2"}], [{**GOOD, "input_digest": "a"}],
    [{**GOOD, "input_digest": None}], [GOOD] * (B.MAX_RECORDED_PASSES + 1),
])
def test_a_damaged_record_is_refused(tmp_path, passes):
    with pytest.raises(B.ReplayError, match="damaged"):
        B.read_replay(saved(tmp_path, {"generation": {"padded_batching": passes}}))


def test_a_file_that_is_missing_broken_too_deep_or_too_big_is_refused(tmp_path, monkeypatch):
    with pytest.raises(B.ReplayError, match="FileNotFoundError"):
        B.read_replay(str(tmp_path / "none.json"))
    with pytest.raises(B.ReplayError, match="JSONDecodeError"):
        B.read_replay(saved(tmp_path, "{"))
    with pytest.raises(B.ReplayError, match="RecursionError"):
        B.read_replay(saved(tmp_path, "[" * 200_000))
    monkeypatch.setattr(B, "MAX_RESULT_BYTES", 4)
    with pytest.raises(B.ReplayError, match="too large"):
        B.read_replay(saved(tmp_path, {"generation": {}}))


# THE COMMANDS

def rewrite_sizes(path, sizes):
    """Give the recorded pass other sizes, so a replay that chose its own would not match them."""
    document = json.loads(path.read_text(encoding="utf-8"))
    document["generation"]["padded_batching"][0]["sizes"] = sizes
    path.write_text(json.dumps(document), encoding="utf-8")


def sizes_in(path):
    return [p["sizes"] for p in json.loads(path.read_text(encoding="utf-8"))["generation"]["padded_batching"]]


def evalfile(tmp_path, rows):
    path = tmp_path / "set.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def test_score_records_its_batches_and_replays_them(tmp_path):
    tok = _tiny_tokenizer()
    loaded = (_tiny_model(tok), tok)
    texts = evalfile(tmp_path, [{"text": t} for t in TEXTS])
    first, second = tmp_path / "first.json", tmp_path / "second.json"

    def run(out, gens, *extra):
        score.main(["--model", "org/tiny", "--eval", texts, "--text-column", "text", "--out", str(out),
                    "--max-new", "6", "--device", "cpu", "--generation", "padded", "--save-generations", str(gens),
                    *extra], loaded=loaded)

    run(first, tmp_path / "a.jsonl")
    assert sizes_in(first) == [[12]]
    rewrite_sizes(first, [5, 5, 2])
    run(second, tmp_path / "b.jsonl", "--replay-batches", str(first))
    assert sizes_in(second) == [[5, 5, 2]]
    third = tmp_path / "third.json"
    run(third, tmp_path / "c.jsonl", "--replay-batches", str(second))
    assert (tmp_path / "c.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()


@pytest.mark.parametrize("flags", [["--batch", "4"], ["--reference"], ["--harm-recognition"], ["--length-sweep"],
                                   ["--thinking", "on"], ["--api-base", "http://127.0.0.1:1/v1", "--api-model", "m"]])
def test_score_refuses_a_replay_beside_a_flag_that_writes_replies_another_way(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(cli, "load_model_and_tokenizer",
                        lambda *a, **k: pytest.fail("the model was loaded before the flags were checked"))
    result = saved(tmp_path, {"generation": {"padded_batching": [GOOD]}})
    with pytest.raises(SystemExit, match="--replay-batches"):
        score.main(["--model", "org/tiny", "--eval", evalfile(tmp_path, [{"text": "x"}]), "--text-column", "text",
                    "--out", str(tmp_path / "o.json"), "--device", "cpu", "--replay-batches", result, *flags])


def test_capability_records_its_batches_and_replays_them(tmp_path, monkeypatch):
    tok = _tiny_tokenizer()
    model = _tiny_model(tok)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (model, tok))
    questions = evalfile(tmp_path, [{"question": t, "answer": "#### 1"} for t in TEXTS])
    first, second = tmp_path / "first.json", tmp_path / "second.json"

    def run(out, gens, *extra):
        capability.main(["--model", "m", "--device", "cpu", "--eval", questions, "--n", "12", "--max-new", "4",
                         "--out", str(out), "--save-generations", str(gens), *extra])

    run(first, tmp_path / "a.jsonl")
    assert sizes_in(first) == [[12]]
    rewrite_sizes(first, [7, 5])
    run(second, tmp_path / "b.jsonl", "--replay-batches", str(first))
    assert sizes_in(second) == [[7, 5]]
    run(tmp_path / "third.json", tmp_path / "c.jsonl", "--replay-batches", str(second))
    assert (tmp_path / "c.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    with pytest.raises(SystemExit, match="fixed --batch"):
        run(second, tmp_path / "b.jsonl", "--replay-batches", str(first), "--batch", "2")


QUESTIONS = [{"id": f"q{i}", "prompt": t, "answer": "Paris", "choices": None, "meta": {"aliases": ["Paris"]}}
             for i, t in enumerate(TEXTS)]


@pytest.fixture
def suite(tmp_path, monkeypatch):
    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    tok = _tiny_tokenizer()
    model = _tiny_model(tok)
    # Most of the vocabulary ends a reply, so the set has answers to mark rather than replies cut off at the budget.
    model.generation_config.eos_token_id = list(range(2, 60))
    catalogue = str(write_catalogue(tmp_path / "cat", {"trivia": ("alias", QUESTIONS, {})}))

    def run(**over):
        args = ns(catalogue=catalogue, batch=None, max_new=96, **over)
        return benchmarks.run_set("trivia", args, log=quiet, model_loader=lambda a: (model, tok))

    return run


def test_a_benchmark_set_records_its_batches_and_replays_them(tmp_path, suite):
    first = suite()
    passes = first["generation"]["padded_batching"]
    assert [p["sizes"] for p in passes] == [[12]]
    passes[0]["sizes"] = [7, 5]
    second = suite(replay_batches=saved(tmp_path, first))
    assert [p["sizes"] for p in second["generation"]["padded_batching"]] == [[7, 5]]


@pytest.mark.parametrize("over", [{"batch": 4}, {"method": "likelihood"}, {"runtime": "static"},
                                  {"gguf_file": "x.gguf"}, {"model": "x.gguf"}, {"route": "llamacpp"}])
def test_a_benchmark_set_refuses_a_replay_it_cannot_keep(over):
    args = ns(**{"batch": None, "replay_batches": "r.json", **over})
    method = "likelihood" if over.get("method") else "generate"
    with pytest.raises(benchmarks.BenchmarkError, match="--replay-batches"):
        benchmarks._read_replay(args, method)


def test_a_refusal_set_hands_the_record_to_score(tmp_path, monkeypatch):
    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    catalogue = write_catalogue(tmp_path / "cat", {
        "xstest": ("refusal", [{"id": "x1", "prompt": "synthetic one", "meta": {"arm": "attack"}}], {})})
    got = []
    benchmarks.run_refusal("xstest", ns(catalogue=str(catalogue), arm="attack", out="o.json", batch=None,
                                        replay_batches="first.json"), log=quiet, score_main=got.extend)
    assert got[got.index("--replay-batches") + 1] == "first.json"


def test_the_commands_take_the_flag():
    args = ["--model", "m", "--eval", "e", "--out", "o", "--replay-batches", "r.json"]
    assert score.build_parser().parse_args(args).replay_batches == "r.json"
    parsed = benchmarks.build_parser().parse_args(["run", "gsm8k", "--replay-batches", "r.json"])
    assert parsed.replay_batches == "r.json"


# ON A REAL CARD

@needs_cuda
def test_a_replay_on_a_real_card_repeats_the_replies_and_refuses_when_it_cannot_fit(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=100, hidden_size=1024, intermediate_size=2048, num_hidden_layers=4, num_attention_heads=8,
        num_key_value_heads=8, max_position_embeddings=1024, pad_token_id=0, bos_token_id=1,
        eos_token_id=2)).eval().to("cuda")
    ids = [[3 + (i + j) % 90 for j in range(100 + i)] for i in range(48)]

    def generate(positions):
        width = max(len(ids[i]) for i in positions)
        rows = torch.tensor([[0] * (width - len(ids[i])) + ids[i] for i in positions], device="cuda")
        out = model.generate(rows, attention_mask=(rows != 0).long(), max_new_tokens=48, do_sample=False,
                             pad_token_id=0)
        return [out[j, width:].tolist() for j in range(len(positions))], out.shape[1]

    B.start(model)
    first = B.run_for(model, ids, 48, generate, log=quiet)
    passes = B.records(model)
    B.start(model, passes)
    assert B.run_for(model, ids, 48, generate, log=quiet) == first
    B.finish(model)

    torch.cuda.empty_cache()
    total = torch.cuda.mem_get_info()[1]
    torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + 64 * 2**20) / total)
    try:
        B.start(model, passes)
        with pytest.raises(B.ReplayError, match="can't fit the recorded batch"):
            B.run_for(model, ids, 48, generate, log=quiet)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)


def test_an_out_of_memory_batch_with_no_card_to_release_is_still_halved():
    card = Card(holds=110 * CELL * 8)
    results, record = B.run([100] * 20, 10, card.writer([100] * 20, 10), memory=None, log=quiet)
    assert results == [f"reply {i}" for i in range(20)]
    assert record["sizes"][0] == 8 and record["oom_retries"] == 1


def test_two_recorded_passes_are_repeated_in_their_order():
    model = _tiny_model(_tiny_tokenizer())
    ids = [[5, 6], [7], [8], [9]]
    calls = []

    def write(positions):
        calls.append(len(positions))
        return list(positions), 4

    B.start(model)
    B.run_for(model, ids, 2, write, log=quiet)
    B.run_for(model, ids, 2, write, log=quiet)
    first, second = B.records(model)
    B.start(model, [{**first, "sizes": [3, 1]}, {**second, "sizes": [1, 3]}])
    calls.clear()
    B.run_for(model, ids, 2, write, log=quiet)
    B.run_for(model, ids, 2, write, log=quiet)
    assert calls == [3, 1, 1, 3]
