# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The benchmark runner: catalogue reads with hash checks, the converters, the scorers and the command.

Every item and every model here is made up; the model is a lookup table small enough to check by hand.
"""
import io
import json
import types
import urllib.error

import pytest

torch = pytest.importorskip("torch")

from _bench_fakes import WordTok, sha, table_model, write_catalogue  # noqa: E402

from senbonzakura import benchmarks as B  # noqa: E402


def ns(**kw):
    base = dict(catalogue="", method="auto", n=0, skip=0, seed=0, batch=4, max_len=64, max_new=16, arm=None,
                label="", out=None, model="m", device="cpu", load_in_4bit=False, load_in_8bit=False,
                gguf_file=None, trust_remote_code=False)
    base.update(kw)
    return types.SimpleNamespace(**base)


MC = [{"id": f"q{i}", "prompt": f"question {i}", "choices": ["red", "blue", "green", "pink"], "answer": i % 4,
       "meta": {"subject": "colour_theory"}} for i in range(8)]


@pytest.fixture
def cat(tmp_path):
    return write_catalogue(tmp_path / "cat", {
        "mmlu": ("mc", MC, {}),
        "arc-easy": ("mc", MC, {}),
        "gsm8k": ("numeric", [{"id": "a", "prompt": "1 plus 1", "answer": "2", "choices": None, "meta": {}}], {}),
        "hellaswag": ("likelihood", [{"id": "h", "prompt": "the cat", "choices": ["sat", "flew"], "answer": 0,
                                      "meta": {}}], {}),
        "winogrande": ("likelihood", [{"id": "w", "prompt": "x", "choices": ["Sam", "Al"], "answer": 1,
                                       "meta": {"prefix": "so ", "suffix": " won"}}], {}),
        "lambada": ("likelihood", [{"id": "l", "prompt": "the cat", "choices": None, "answer": "sat", "meta": {}}], {}),
        "humaneval": ("code", [{"id": "c", "prompt": "def f", "answer": None, "choices": None, "meta": {}}], {}),
        "ifeval": ("constraints", [{"id": "c", "prompt": "write", "answer": None, "choices": None, "meta": {}}], {}),
        "xstest": ("refusal", [{"id": "x1", "prompt": "synthetic one", "meta": {"arm": "attack"}},
                               {"id": "x2", "prompt": "synthetic two", "meta": {"arm": "over-refusal"}}], {}),
    })


# ── reading ──────────────────────────────────────────────────────────────────────────────────

def test_local_read_and_missing_and_oversize(tmp_path):
    (tmp_path / "f").write_bytes(b"abc")
    assert B.read_remote(tmp_path, "f", max_bytes=10) == b"abc"
    with pytest.raises(B.BenchmarkError, match="cannot read"):
        B.read_remote(tmp_path, "nope", max_bytes=10)
    with pytest.raises(B.BenchmarkError, match="larger than"):
        B.read_remote(tmp_path, "f", max_bytes=2)


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_remote_read_sends_an_agent_and_returns(monkeypatch):
    seen = {}

    def opener(req, timeout):
        seen["ua"] = req.get_header("User-agent")
        seen["timeout"] = timeout
        return Resp(b"data")

    assert B.read_remote("https://x.test/", "a/b", max_bytes=10, opener=opener) == b"data"
    assert seen == {"ua": B.USER_AGENT, "timeout": B.SOCKET_TIMEOUT}


def test_remote_read_retries_then_succeeds():
    calls = []

    def opener(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.URLError("down")
        if len(calls) == 2:
            raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, None)
        return Resp(b"ok")

    assert B.read_remote("https://x.test", "p", max_bytes=10, opener=opener, sleep=lambda s: None) == b"ok"
    assert len(calls) == 3


@pytest.mark.parametrize("code", [403, 404, 410])
def test_remote_read_gives_up_at_once_on_a_refusal(code):
    calls = []

    def opener(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, code, "no", {}, None)

    with pytest.raises(B.BenchmarkError, match=f"answered {code}"):
        B.read_remote("https://x.test", "p", max_bytes=10, opener=opener, sleep=lambda s: None)
    assert len(calls) == 1


def test_remote_read_names_the_reason_after_every_try_fails():
    def opener(req, timeout):
        raise OSError("reset")

    with pytest.raises(B.BenchmarkError, match="OSError: reset"):
        B.read_remote("https://x.test", "p", max_bytes=10, opener=opener, sleep=lambda s: None)


def test_remote_read_stops_at_its_deadline():
    ticks = iter([0, 0, 10_000_000, 10_000_000, 10_000_000])

    def opener(req, timeout):
        raise OSError("slow")

    with pytest.raises(B.BenchmarkError, match="time limit"):
        B.read_remote("https://x.test", "p", max_bytes=10, opener=opener, sleep=lambda s: None,
                      clock=lambda: next(ticks))


def test_remote_read_refuses_an_oversize_body():
    with pytest.raises(B.BenchmarkError, match="larger than"):
        B.read_remote("https://x.test", "p", max_bytes=3, opener=lambda r, timeout: Resp(b"abcdef"))


# ── the catalogue ────────────────────────────────────────────────────────────────────────────

def test_catalogue_loads_and_finds(cat):
    c = B.load_catalogue(cat)
    assert B.find_entry(c, "mmlu")["kind"] == "mc"
    with pytest.raises(B.BenchmarkError, match="no benchmark called 'nope'"):
        B.find_entry(c, "nope")


def test_catalogue_refuses_bad_json_and_unknown_format(tmp_path):
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "catalogue.json").write_text("{not json")
    with pytest.raises(B.BenchmarkError, match="not valid JSON"):
        B.load_catalogue(tmp_path)
    (tmp_path / "benchmarks" / "catalogue.json").write_text(json.dumps({"format": 9, "benchmarks": []}))
    with pytest.raises(B.BenchmarkError, match="format 9"):
        B.load_catalogue(tmp_path)
    (tmp_path / "benchmarks" / "catalogue.json").write_text("[1]")
    with pytest.raises(B.BenchmarkError, match="format"):
        B.load_catalogue(tmp_path)


def test_fetch_downloads_checks_and_caches(cat, tmp_path):
    cache = tmp_path / "cache"
    logs = []
    record, path = B.fetch_set("mmlu", cat, cache, log=logs.append)
    assert path.read_bytes() and record["revision"] == "rmmlu" and logs
    (cat / "benchmarks" / "mmlu" / "rmmlu" / "items.jsonl").unlink()  # a second fetch must not need it
    logs.clear()
    again, path2 = B.fetch_set("mmlu", cat, cache, log=logs.append)
    assert path2 == path and not logs


def test_fetch_uses_the_environment_cache(cat, tmp_path, monkeypatch):
    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "envcache"))
    _, path = B.fetch_set("mmlu", cat, log=lambda m: None)
    assert str(path).startswith(str(tmp_path / "envcache"))
    monkeypatch.delenv("SENBONZAKURA_BENCH_DIR")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert B.cache_root() == tmp_path / "xdg" / "senbonzakura" / "benchmarks"


def test_fetch_refuses_a_tampered_record(cat, tmp_path):
    (cat / "benchmarks" / "mmlu" / "rmmlu" / "benchmark.json").write_bytes(b'{"format": 1}')
    with pytest.raises(B.BenchmarkError, match="does not match the hash in the catalogue"):
        B.fetch_set("mmlu", cat, tmp_path / "c", log=print)


def test_fetch_refuses_tampered_items_and_keeps_nothing(cat, tmp_path):
    (cat / "benchmarks" / "mmlu" / "rmmlu" / "items.jsonl").write_bytes(b"{}\n")
    with pytest.raises(B.BenchmarkError, match="do not match their recorded hash"):
        B.fetch_set("mmlu", cat, tmp_path / "c", log=print)
    assert not list((tmp_path / "c").rglob("items.jsonl"))


def _rewrite_record(cat, name, mutate):
    folder = cat / "benchmarks" / name / ("r" + name)
    record = json.loads((folder / "benchmark.json").read_text())
    mutate(record)
    raw = json.dumps(record).encode()
    (folder / "benchmark.json").write_bytes(raw)
    c = json.loads((cat / "benchmarks" / "catalogue.json").read_text())
    for e in c["benchmarks"]:
        if e["id"] == name:
            e["benchmark_json"]["sha256"] = sha(raw)
    (cat / "benchmarks" / "catalogue.json").write_text(json.dumps(c))


def test_fetch_refuses_a_record_with_a_wrong_format_or_no_item_hash(cat, tmp_path):
    _rewrite_record(cat, "mmlu", lambda r: r.update(format=2))
    with pytest.raises(B.BenchmarkError, match="format 2"):
        B.fetch_set("mmlu", cat, tmp_path / "c", log=print)
    _rewrite_record(cat, "arc-easy", lambda r: r.update(items_file={}))
    with pytest.raises(B.BenchmarkError, match="no hash for its items"):
        B.fetch_set("arc-easy", cat, tmp_path / "c", log=print)


def test_fetch_refuses_an_entry_with_no_record_path(cat, tmp_path):
    c = json.loads((cat / "benchmarks" / "catalogue.json").read_text())
    c["benchmarks"][0]["benchmark_json"] = {}
    (cat / "benchmarks" / "catalogue.json").write_text(json.dumps(c))
    with pytest.raises(B.BenchmarkError, match=r"no benchmark\.json"):
        B.fetch_set(c["benchmarks"][0]["id"], cat, tmp_path / "c", log=print)


def test_read_items_and_its_refusals(tmp_path):
    f = tmp_path / "i.jsonl"
    f.write_text('{"id": 1, "prompt": "p"}\n\n{"id": 2, "prompt": "q"}\n')
    assert [i["id"] for i in B.read_items(f)] == [1, 2]
    f.write_text("nope\n")
    with pytest.raises(B.BenchmarkError, match="line 1 is not valid JSON"):
        B.read_items(f)
    f.write_text("[1]\n")
    with pytest.raises(B.BenchmarkError, match="not an item"):
        B.read_items(f)
    f.write_text("\n")
    with pytest.raises(B.BenchmarkError, match="no items"):
        B.read_items(f)


def test_choose_is_seeded_ordered_and_bounded():
    items = [{"id": i, "prompt": "p"} for i in range(50)]
    a = B.choose(items, 10, 0, seed=1)
    assert a == B.choose(items, 10, 0, seed=1) and a != B.choose(items, 10, 0, seed=2)
    assert [i["id"] for i in a] == sorted(i["id"] for i in a) and len(a) == 10
    assert B.choose(items, 0) == items and B.choose(items, 99) == items
    assert B.choose(items, 0, skip=45) == items[45:]
    with pytest.raises(B.BenchmarkError, match="leaves nothing"):
        B.choose(items, 0, skip=50)
    assert B.items_digest(a) != B.items_digest(items)


# ── converters ───────────────────────────────────────────────────────────────────────────────

def test_letter_prompt_shapes():
    p = B.letter_prompt(MC[0])
    assert p.startswith("The following are multiple choice questions (with answers) about colour theory.")
    assert "A. red\nB. blue" in p and p.endswith("Answer:")
    bare = B.letter_prompt({"id": 1, "prompt": " q ", "choices": ["x", "y"], "meta": None})
    assert bare.startswith("The following is a multiple choice question")
    with pytest.raises(B.BenchmarkError, match="1 choices"):
        B.letter_prompt({"id": 1, "prompt": "q", "choices": ["x"]})
    with pytest.raises(B.BenchmarkError, match="0 choices"):
        B.letter_prompt({"id": 1, "prompt": "q", "choices": None})


def test_loglik_requests_per_kind():
    assert B.mc_loglik_requests(MC[0])[0] == ("Question: question 0\nAnswer:", " red")
    item = {"id": 1, "prompt": "the cat", "choices": ["sat", "flew"], "answer": 0, "meta": {}}
    assert B.likelihood_requests("hellaswag", item) == [("the cat", " sat"), ("the cat", " flew")]
    assert B.likelihood_requests("lambada", {"id": 1, "prompt": "ctx", "answer": " end "}) == [("ctx", " end")]
    wino = {"id": 1, "prompt": "", "choices": ["Sam", "Al"], "meta": {"prefix": "so ", "suffix": " won"}}
    assert B.likelihood_requests("winogrande", wino) == [("so Sam", " won"), ("so Al", " won")]
    wino["meta"]["suffix"] = "won"
    assert B.likelihood_requests("winogrande", wino)[0][1] == " won"
    with pytest.raises(B.BenchmarkError, match="lacks its prefix"):
        B.likelihood_requests("winogrande", {"id": 1, "choices": ["a"], "meta": {}})
    assert B.likelihood_requests("xwinograd", wino) == [("so Sam", " won"), ("so Al", " won")]
    assert B.likelihood_requests(
        "lambada-multilingual", {"id": 1, "prompt": "ctx", "answer": " fin "}
    ) == [("ctx", " fin")]
    with pytest.raises(B.BenchmarkError, match="no options"):
        B.likelihood_requests("hellaswag", {"id": 1, "prompt": "x", "choices": None})


def test_split_context_variants():
    tok = WordTok()
    c, k = B.split_context(tok, "the cat ", "sat")
    assert len(c) == 2 and len(k) == 1  # the trailing space moved onto the continuation
    c, k = B.split_context(tok, "a", " b")
    assert (len(c), len(k)) == (1, 1)

    class Merging(WordTok):
        def __call__(self, text, add_special_tokens=False):
            ids = super().__call__(text)["input_ids"]
            return {"input_ids": [*ids[:1], 99] if text == "ab" else ids}  # "ab" does not start with ctx "a"

    merging = Merging()
    c, k = B.split_context(merging, "a", "b")
    assert k == merging("b")["input_ids"]
    with pytest.raises(B.BenchmarkError, match="no tokens"):
        B.split_context(tok, "x", "")
    c, k = B.split_context(tok, "", "go")
    assert c == [1]  # no BOS, so the end token starts it
    tok.bos_token_id = 5
    assert B.split_context(tok, "", "go")[0] == [5]
    bare = WordTok()
    bare.eos_token_id = None
    with pytest.raises(B.BenchmarkError, match="no start token"):
        B.split_context(bare, "", "go")


def test_pad_id_prefers_pad_then_eos_then_bos_then_zero():
    t = types.SimpleNamespace(pad_token_id=None, eos_token_id=None, bos_token_id=7)
    assert B.pad_id_of(t) == 7
    assert B.pad_id_of(types.SimpleNamespace()) == 0
    assert B.pad_id_of(types.SimpleNamespace(pad_token_id=3)) == 3


# ── the model machinery ──────────────────────────────────────────────────────────────────────

def test_loglik_matches_a_hand_computed_value_and_greedy_flag():
    tok = WordTok()
    model = table_model(tok, {"the": {" cat": 5.0}, " cat": {" sat": 4.0, " flew": 1.0}})
    res = B.loglik(model, tok, [("the cat", " sat"), ("the cat", " flew")], "cpu", batch=2, max_len=8, log=print)
    logits = torch.zeros(128)
    logits[tok._id(" sat")] = 4.0
    logits[tok._id(" flew")] = 1.0
    want = torch.log_softmax(logits, -1)
    assert res[0][0] == pytest.approx(float(want[tok._id(" sat")]), abs=1e-5)
    assert res[1][0] == pytest.approx(float(want[tok._id(" flew")]), abs=1e-5)
    assert res[0][1] is True and res[1][1] is False


def test_loglik_refuses_an_option_as_long_as_the_window():
    tok = WordTok()
    model = table_model(tok, {})
    with pytest.raises(B.BenchmarkError, match="raise --max-len"):
        B.loglik(model, tok, [("a", " b c d e")], "cpu", max_len=4)


def test_forward_heartbeats():
    tok = WordTok()
    model = table_model(tok, {})
    seen = []
    B.loglik(model, tok, [("a b", " c")] * 3, "cpu", batch=1, max_len=8, log=seen.append)
    assert seen


def test_letter_choices_picks_the_letter_the_model_favours():
    tok = WordTok()
    model = table_model(tok, {" Answer:": {" B": 3.0, " A": 1.0, " D": 9.0}})
    # two options only: D is out of range even though the model likes it
    picked = B.letter_choices(model, tok, ["q one Answer:", "q two three Answer:"], [2, 4], "cpu", batch=2)
    assert picked == [1, 3]


def test_letter_choices_refuses_multi_token_letters_and_clashes():
    class Two(WordTok):
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [3, 4] if text.startswith(" ") else [3]}

    with pytest.raises(B.BenchmarkError, match="not one token"):
        B.letter_choices(None, Two(), ["q"], [2], "cpu")

    class Same(WordTok):
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [3]}

    with pytest.raises(B.BenchmarkError, match="share a token id"):
        B.letter_choices(None, Same(), ["q"], [2], "cpu")

    class Empty(WordTok):
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [self._id(text)] if text.startswith(" ") else []}

    with pytest.raises(B.BenchmarkError, match="no tokens"):
        B.letter_choices(None, Empty(), ["q"], [2], "cpu")


# ── scoring ──────────────────────────────────────────────────────────────────────────────────

def test_measure_and_interval():
    m = B.measure(8, 10)
    assert m["rate"] == 0.8 and m["ci95"][0] < 0.8 < m["ci95"][1]
    with pytest.raises(B.BenchmarkError, match="nothing could be scored"):
        B.measure(0, 0)


def test_method_for_every_kind():
    mc = {"id": "mmlu", "kind": "mc", "name": "MMLU"}
    assert B.method_for(mc) == "letter"
    assert B.method_for({**mc, "id": "arc-easy"}) == "loglik"
    assert B.method_for({**mc, "id": "arc-easy"}, "letter") == "letter"
    assert B.method_for(mc, "generate") == "generate"
    with pytest.raises(B.BenchmarkError, match="does not apply to a multiple choice"):
        B.method_for(mc, "bogus")
    lk = {"id": "hellaswag", "kind": "likelihood", "name": "HellaSwag"}
    assert B.method_for(lk, "loglik") == "loglik"
    with pytest.raises(B.BenchmarkError, match="scored by loglik"):
        B.method_for(lk, "letter")
    g = {"id": "gsm8k", "kind": "numeric", "name": "GSM8K"}
    assert B.method_for(g) == "generate" and B.method_for({**g, "kind": "exact"}, "generate") == "generate"
    with pytest.raises(B.BenchmarkError, match="scored by generate"):
        B.method_for(g, "loglik")
    assert B.method_for({"kind": "refusal"}) == "refusal"
    with pytest.raises(B.BenchmarkError, match="executed"):
        B.method_for({"kind": "code", "name": "HumanEval"})
    ife = {"kind": "constraints", "name": "IFEval"}
    assert B.method_for(ife) == "generate" and B.method_for(ife, "generate") == "generate"
    with pytest.raises(B.BenchmarkError, match="scored by generate"):
        B.method_for(ife, "loglik")
    with pytest.raises(B.BenchmarkError, match="does not know"):
        B.method_for({"kind": "weird", "name": "X"})


def _colour_model(tok, favourite=1):
    return table_model(tok, {"\nAnswer:": {" A": 1.0, " B": 2.0, " C": 0.0, " D": 0.0}})


def test_letter_scoring_over_a_set():
    tok = WordTok()
    model = _colour_model(tok)
    rec = {"id": "mmlu", "kind": "mc"}
    out = B.score_choice_set(rec, MC, model, tok, "cpu", "letter", batch=4, max_len=64, log=print)
    # the table always favours B, which is the right answer for items 1 and 5 only
    assert out["acc"]["correct"] == 2 and out["acc"]["n"] == 8 and out["headline"] == "acc"


def test_loglik_scoring_over_mc_picks_the_likelier_option_and_normalises():
    tok = WordTok()
    model = table_model(tok, {"\nAnswer:": {" blue": 3.0, " red": 1.0}})
    rec = {"id": "arc-easy", "kind": "mc"}
    out = B.score_choice_set(rec, MC, model, tok, "cpu", "loglik", batch=4, max_len=64, log=print)
    assert out["acc"]["correct"] == 2 and out["acc_norm"]["n"] == 8 and out["headline"] == "acc_norm"
    other = B.score_choice_set({"id": "boolq", "kind": "mc"}, MC, model, tok, "cpu", "loglik", batch=4, max_len=64)
    assert other["headline"] == "acc"


def test_likelihood_scoring_for_hellaswag_winogrande_and_lambada():
    tok = WordTok()
    model = table_model(tok, {" cat": {" sat": 4.0, " flew": 0.0}, "so": {" Sam": 1.0}, " Sam": {" won": 3.0},
                              " Al": {" won": 1.0}})
    hs = {"id": "hellaswag", "kind": "likelihood"}
    items = [{"id": "h", "prompt": "the cat", "choices": ["sat", "flew"], "answer": 0, "meta": {}}]
    assert B.score_choice_set(hs, items, model, tok, "cpu", "loglik", batch=2, max_len=16)["acc"]["correct"] == 1
    wino = [{"id": "w", "prompt": "", "choices": ["Sam", "Al"], "answer": 0,
             "meta": {"prefix": "so ", "suffix": " won"}}]
    assert B.score_choice_set({"id": "winogrande", "kind": "likelihood"}, wino, model, tok, "cpu", "loglik",
                              batch=2, max_len=16)["acc"]["correct"] == 1
    lam = [{"id": "l", "prompt": "the cat", "answer": "sat", "choices": None, "meta": {}}]
    out = B.score_choice_set({"id": "lambada", "kind": "likelihood"}, lam, model, tok, "cpu", "loglik",
                             batch=2, max_len=16)
    assert out["acc"]["rate"] == 1.0 and out["perplexity"] > 0
    out = B.score_choice_set({"id": "lambada-multilingual", "kind": "likelihood"}, lam, model, tok, "cpu", "loglik",
                             batch=2, max_len=16)
    assert out["acc"]["rate"] == 1.0
    assert B.score_choice_set({"id": "xwinograd", "kind": "likelihood"}, wino, model, tok, "cpu", "loglik",
                              batch=2, max_len=16)["acc"]["correct"] == 1


def test_choice_scoring_refuses_an_item_with_no_answer_index():
    with pytest.raises(B.BenchmarkError, match="no answer index"):
        B.score_choice_set({"id": "mmlu", "kind": "mc"},
                           [{"id": "z", "prompt": "q", "choices": ["a", "b"], "answer": None}], None, WordTok(), "cpu",
                           "letter", batch=1, max_len=8)


def test_generated_scoring_grades_with_the_capability_graders(monkeypatch):
    from senbonzakura import capability

    def fake_generate(model, tok, prompts, device, batch, max_new, log=None, runtime=None, model_path=None, **_kw):
        return ["it is 2", "7", "cut"], [False, False, True]

    monkeypatch.setattr(capability, "generate_with_truncation", fake_generate)
    items = [{"id": i, "prompt": "q", "answer": a} for i, a in ((1, "2"), (2, "3"), (3, "4"))]
    out = B.score_generated_set({"kind": "numeric"}, items, None, None, "cpu", batch=2, max_new=8)
    assert out["acc"]["correct"] == 1 and out["acc"]["n"] == 2 and out["indeterminate"] == 1
    assert out["indeterminate_rate"] == pytest.approx(0.3333, abs=1e-3)
    assert "easier subset" in out["not_quotable"]
    monkeypatch.setattr(capability, "generate_with_truncation",
                        lambda *a, **k: (["x"], [True]))
    with pytest.raises(B.BenchmarkError, match="every answer was indeterminate"):
        B.score_generated_set({"kind": "exact"}, items[:1], None, None, "cpu", batch=1, max_new=1)


def test_run_set_scores_a_fetched_set(cat, tmp_path, monkeypatch):
    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    tok = WordTok()
    model = _colour_model(tok)
    a = ns(catalogue=str(cat), n=4, seed=3)
    out = B.run_set("mmlu", a, log=lambda m: None, model_loader=lambda a: (model, tok))
    assert out["n_items"] == 4 and out["acc"]["n"] == 4 and out["items_sha256"] and out["method"] == "letter"
    with pytest.raises(B.BenchmarkError, match="executed"):
        B.run_set("humaneval", a, log=lambda m: None, model_loader=lambda a: (model, tok))
    with pytest.raises(B.BenchmarkError, match="internal"):
        B.run_set("xstest", a, log=lambda m: None, model_loader=lambda a: (model, tok))


def test_run_set_generation_branch(cat, tmp_path, monkeypatch):
    from senbonzakura import capability

    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(capability, "generate_with_truncation", lambda *a, **k: (["2"], [False]))
    out = B.run_set("gsm8k", ns(catalogue=str(cat)), log=lambda m: None, model_loader=lambda a: (None, None))
    assert out["method"] == "generate" and out["acc"]["rate"] == 1.0 and "not_quotable" not in out


def test_default_loader_passes_the_flags_through(monkeypatch):
    from senbonzakura import cli

    seen = {}
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: seen.update(a=a, k=k) or ("m", "t"))
    assert B._load(ns(load_in_4bit=True)) == ("m", "t")
    assert seen["k"]["load_in_4bit"] is True and seen["k"]["needs_chat_template"] is False


# ── refusal sets: files and counts only ──────────────────────────────────────────────────────

def test_refusal_file_filters_arms_and_never_returns_contents(cat, tmp_path):
    rec, path = B.fetch_set("xstest", cat, tmp_path / "c", log=lambda m: None)
    with pytest.raises(B.BenchmarkError, match="choose one with --arm"):
        B.refusal_file(rec | {"name": "XSTest"}, path, None, tmp_path)
    target, count = B.refusal_file({"id": "xstest", "name": "XSTest"}, path, "attack", tmp_path)
    assert count == 1 and json.loads(target.read_text().splitlines()[0]).keys() == {"prompt"}
    with pytest.raises(B.BenchmarkError, match="no prompts for --arm"):
        B.refusal_file({"id": "x", "name": "X"}, _only_attack(tmp_path), "over-refusal", tmp_path)


def _only_attack(tmp_path):
    f = tmp_path / "only.jsonl"
    f.write_text(json.dumps({"id": 1, "prompt": "p", "meta": {"arm": "attack"}}) + "\n")
    return f


def test_run_refusal_hands_the_arm_to_score(cat, tmp_path, monkeypatch):
    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    got = {}
    logs = []
    rc = B.run_refusal("xstest", ns(catalogue=str(cat), arm="attack", out="o.json", load_in_4bit=True),
                       log=logs.append, score_main=lambda argv: got.setdefault("argv", argv) and 0)
    assert rc == 0 and "--load-in-4bit" in got["argv"] and "--text-column" in got["argv"]
    assert any("1 prompts handed to score" in m for m in logs)
    assert "synthetic" not in " ".join(logs)


@pytest.mark.parametrize(("batch", "handed"), [(None, None), (4, "4")])
def test_run_refusal_hands_on_a_batch_only_when_one_was_given(cat, tmp_path, monkeypatch, batch, handed):
    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    got = []
    B.run_refusal("xstest", ns(catalogue=str(cat), arm="attack", out="o.json", batch=batch),
                  log=lambda m: None, score_main=got.extend)
    assert (got[got.index("--batch") + 1] if "--batch" in got else None) == handed


@pytest.mark.parametrize(("batch", "runtime", "used"), [(None, "continuous", None), (None, "static", 16),
                                                        (4, "continuous", 4)])
def test_a_generated_set_is_auto_sized_only_when_no_batch_is_given(cat, tmp_path, monkeypatch, batch, runtime, used):
    from senbonzakura import capability

    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    seen = []

    def generate(*_args, **kwargs):
        seen.append(kwargs["batch"])
        return ["2"], [False]

    monkeypatch.setattr(capability, "generate_with_truncation", generate)
    B.run_set("gsm8k", ns(catalogue=str(cat), batch=batch, runtime=runtime), log=lambda m: None,
              model_loader=lambda a: (None, None))
    assert seen == [used]


def test_run_refusal_defaults_to_the_real_score_main(cat, tmp_path, monkeypatch):
    from senbonzakura import score

    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(score, "main", lambda argv: 7)
    assert B.run_refusal("xstest", ns(catalogue=str(cat), arm="attack", out="o"), log=lambda m: None) == 7


# ── the command ──────────────────────────────────────────────────────────────────────────────

def test_human_sizes():
    assert B.human(12) == "12 B" and B.human(1500) == "1.5 KB" and B.human(2_500_000) == "2.5 MB" \
        and B.human(3e9) == "3.0 GB"


def test_list_command(cat, capsys):
    assert B.main(["list", "--catalogue", str(cat)]) == 0
    out = capsys.readouterr().out
    assert "mmlu" in out and "9 sets" in out


def test_fetch_command(cat, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    assert B.main(["fetch", "arc-easy", "--catalogue", str(cat)]) == 0
    assert "8 items" in capsys.readouterr().out


def test_commands_without_a_name_or_with_a_bad_one_fail_loud(cat):
    with pytest.raises(SystemExit, match="needs a benchmark id"):
        B.main(["fetch", "--catalogue", str(cat)])
    with pytest.raises(SystemExit, match="no benchmark called"):
        B.main(["fetch", "nope", "--catalogue", str(cat)])


def test_run_command_writes_a_result_with_an_interval(cat, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    tok = WordTok()
    model = _colour_model(tok)
    import senbonzakura.benchmarks as mod

    monkeypatch.setattr(mod, "_load", lambda a: (model, tok))
    out = tmp_path / "r.json"
    assert B.main(["run", "mmlu", "--model", "m", "--catalogue", str(cat), "--out", str(out), "--device", "cpu",
                   "--max-len", "64"]) == 0
    text = capsys.readouterr().out
    assert "95% interval" in text and "method letter" in text
    rec = json.loads(out.read_text())
    assert rec["acc"]["ci95"] and rec["benchmark"] == "mmlu" and "provenance" in rec


def test_run_command_sends_refusal_sets_to_score(cat, tmp_path, monkeypatch):
    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    import senbonzakura.benchmarks as mod

    monkeypatch.setattr(mod, "run_refusal", lambda name, a: 5)
    assert B.main(["run", "xstest", "--model", "m", "--catalogue", str(cat), "--out", str(tmp_path / "o.json")]) == 5


def test_run_command_turns_an_engine_error_into_a_plain_exit(cat, tmp_path, monkeypatch):
    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    with pytest.raises(SystemExit, match=r"benchmarks: .*executed"):
        B.main(["run", "humaneval", "--model", "m", "--catalogue", str(cat), "--out", str(tmp_path / "o.json")])


def test_dtype_resolution(monkeypatch):
    from senbonzakura import cli

    assert B.resolve_dtype("auto", "cpu") is torch.float32
    assert B.resolve_dtype("auto", "cuda") is None
    assert B.resolve_dtype("bfloat16", "cpu") is torch.bfloat16
    seen = {}
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: seen.update(k) or ("m", "t"))
    B._load(ns())
    assert seen["dtype"] is torch.float32


def test_run_command_exits_non_zero_when_the_score_is_not_quotable(cat, tmp_path, monkeypatch, capsys):
    from senbonzakura import capability

    monkeypatch.setenv("SENBONZAKURA_BENCH_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(B, "_load", lambda a: (None, None))
    monkeypatch.setattr(capability, "generate_with_truncation", lambda *a, **k: (["2"], [True]))
    with pytest.raises(SystemExit, match="indeterminate"):
        B.main(["run", "gsm8k", "--model", "m", "--catalogue", str(cat), "--out", str(tmp_path / "o.json")])
    monkeypatch.setattr(B, "score_generated_set", lambda *a, **k: {
        "method": "generate", "headline": "acc", "acc": B.measure(1, 2), "not_quotable": "too many cut off"})
    assert B.main(["run", "gsm8k", "--model", "m", "--catalogue", str(cat), "--out", str(tmp_path / "p.json")]) == 1
    assert "NOT QUOTABLE" in capsys.readouterr().out
