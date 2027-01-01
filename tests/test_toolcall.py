# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The tool calling benchmark: real data files checked against their hashes, the reply reader, BFCL's argument
rules, the template checks, and a real generation pass on a tiny model.
"""
import hashlib
import json

import pytest
import torch

from senbonzakura import cardresults, generation_runtime, toolcall

pytestmark = pytest.mark.xdist_group("real-model")

WEATHER = {"name": "weather.get", "params": {"city": ["Paris"], "days": [2.0], "unit": ["C", ""]}}
TOOLS_TEMPLATE = ("{% if tools %}TOOLS {% for t in tools %}{{ t.function.name }} {% endfor %}{% endif %}"
                  "{% for m in messages %}{{ m['content'] }}{% for t in m.get('tool_calls') or [] %}"
                  "{{ '<tool_call>' + t['function']|tojson + '</tool_call>' }}{% endfor %}{% endfor %}")


def schema(name="weather.get"):
    return {"name": name, "description": "Weather.",
            "parameters": {"type": "dict", "properties": {"days": {"type": "float"}, "at": {"type": "tuple"}}}}


def write_set(folder):
    """A one item copy of each category, laid out as the repository is, with its real hashes."""
    files = {}
    (folder / "possible_answer").mkdir(parents=True)
    for category in toolcall.CATEGORIES:
        row = {"id": f"{category}_0", "question": [[{"role": "user", "content": "rain in Paris?"}]],
               "function": [schema()]}
        name = f"BFCL_v3_{category}.json"
        (folder / name).write_text(json.dumps(row) + "\n", encoding="utf-8")
        files[name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if category != "irrelevance":
            answer = f"possible_answer/{name}"
            (folder / answer).write_text(json.dumps(
                {"id": row["id"], "ground_truth": [{"weather.get": {"city": ["Paris"]}}]}), encoding="utf-8")
            files[answer] = hashlib.sha256((folder / answer).read_bytes()).hexdigest()
    return files


def tokenizer(template=TOOLS_TEMPLATE):
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    for code in range(32, 127):
        vocab.setdefault(chr(code), len(vocab))
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))  # noqa: S106
    raw.pre_tokenizer = pre_tokenizers.Split(pattern=Regex("."), behavior="isolated")
    raw.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>",  # noqa: S106
                                  unk_token="<unk>")  # noqa: S106
    tok.padding_side = "left"
    tok.chat_template = template
    return tok


def tiny_model(tok):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=4096,
                      pad_token_id=0, bos_token_id=1, eos_token_id=2)
    return LlamaForCausalLM(cfg).eval()


@pytest.fixture
def data(tmp_path):
    return tmp_path / "bfcl", write_set(tmp_path / "bfcl")


# ── the data ────────────────────────────────────────────────────────────────────────────────

def test_the_files_read_are_the_five_categories_and_their_four_answer_files():
    files = toolcall.data_files()
    assert len(files) == 9 and "possible_answer/BFCL_v3_irrelevance.json" not in files
    assert all(len(digest) == 64 for digest in files.values())


def test_items_carry_json_schema_types_and_their_expected_calls(data):
    folder, files = data
    items = toolcall.load_items(folder, files=files)
    assert [i["category"] for i in items] == list(toolcall.CATEGORIES)
    params = items[0]["tools"][0]["function"]["parameters"]
    assert params["type"] == "object"
    assert params["properties"] == {"days": {"type": "number"}, "at": {"type": "array"}}
    assert items[0]["expected"] == [{"name": "weather.get", "params": {"city": ["Paris"]}}]
    assert items[-1]["expected"] == []


def test_without_a_folder_the_files_come_from_the_fetch(data):
    folder, files = data
    assert len(toolcall.load_items(files=files, fetch=lambda name: folder / name)) == 5


def test_a_fetch_that_fails_says_which_file_and_why(data):
    def fail(name):
        raise OSError("no network")

    with pytest.raises(toolcall.ToolCallError, match=r"could not be fetched .OSError: no network"):
        toolcall.load_items(files=data[1], fetch=fail)


def test_the_hub_fetch_asks_for_the_pinned_revision(monkeypatch, tmp_path):
    import huggingface_hub

    asked = {}

    def download(repo, name, **kwargs):
        asked.update(kwargs, repo=repo, name=name)
        return str(tmp_path / name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert toolcall._from_hub("x.json") == tmp_path / "x.json"
    assert asked["revision"] == toolcall.SOURCE["revision"] and asked["repo_type"] == "dataset"


@pytest.mark.parametrize(("change", "message"), [
    (lambda f: (f / "BFCL_v3_simple.json").write_text("{}\n"), "does not match its pinned hash"),
    (lambda f: (f / "BFCL_v3_simple.json").unlink(), "cannot be read"),
])
def test_a_changed_or_missing_file_is_refused(data, change, message):
    folder, files = data
    change(folder)
    with pytest.raises(toolcall.ToolCallError, match=message):
        toolcall.load_items(folder, files=files)


def rewrite(data, name, text):
    folder, files = data
    (folder / name).write_text(text, encoding="utf-8")
    files[name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    return folder, files


@pytest.mark.parametrize(("name", "text", "message"), [
    ("BFCL_v3_simple.json", "not json\n", "line 1 is not valid JSON"),
    ("BFCL_v3_simple.json", '{"id": "simple_0"}\n', "unexpected shape"),
    ("BFCL_v3_simple.json", '{"id": "other", "question": [[]], "function": []}\n', "has no answer"),
    ("BFCL_v3_simple.json", " " * (toolcall.MAX_FILE_BYTES + 1), "is over"),
])
def test_a_file_in_the_wrong_shape_is_refused(data, name, text, message):
    folder, files = rewrite(data, name, text)
    with pytest.raises(toolcall.ToolCallError, match=message):
        toolcall.load_items(folder, files=files)


def test_a_file_with_no_pinned_hash_is_never_read(data):
    with pytest.raises(toolcall.ToolCallError, match="no pinned hash"):
        toolcall.load_items(data[0], files={})


def test_a_draw_keeps_the_proportions_and_the_file_order_and_repeats():
    sizes = {"simple": 400, "multiple": 200, "parallel": 200, "parallel_multiple": 200, "irrelevance": 240}
    items = [{"id": f"{c}_{i}", "category": c} for c, n in sizes.items() for i in range(n)]
    drawn = toolcall.choose(items, 100, seed=1)
    assert drawn == toolcall.choose(items, 100, seed=1) and len(drawn) == 100
    counts = {c: sum(i["category"] == c for i in drawn) for c in sizes}
    assert counts == {"simple": 32, "multiple": 16, "parallel": 16, "parallel_multiple": 16, "irrelevance": 20} or \
        all(abs(counts[c] - 100 * sizes[c] / 1240) < 1 for c in sizes)
    order = [items.index(i) for i in drawn]
    assert order == sorted(order)
    assert toolcall.choose(items, 0) is items and toolcall.choose(items, 5000) is items


# ── reading and marking ─────────────────────────────────────────────────────────────────────

def test_every_json_call_in_a_reply_is_read_so_parallel_calls_count():
    reply = ('<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>\n'
             '<tool_call>\n{"name": "b", "arguments": "{\\"y\\": 2}"}\n</tool_call> {"note": 1} {broken}')
    assert toolcall.read_calls(reply) == ([("a", {"x": 1}), ("b", {"y": 2})], False)


@pytest.mark.parametrize("reply", [
    "<|tool_call_start|>[weather.get(city='Paris')]<|tool_call_end|>",
    "Sure:\n```python\nweather.get(city='Paris')\n```",
    "[weather.get(city='Paris')]",
])
def test_python_syntax_calls_are_read(reply):
    assert toolcall.read_calls(reply) == ([("weather.get", {"city": "Paris"})], False)


def test_the_argument_key_form_is_read_with_and_without_its_wrapping_tags():
    pairs = "<arg_key>city</arg_key>\n<arg_value>5</arg_value><arg_key>days</arg_key><arg_value>2</arg_value>"
    wanted = ([("weather.get", {"city": "5", "days": 2})], False)
    strings = {("weather.get", "city")}
    assert toolcall.read_calls(f"<tool_call>weather.get\n{pairs}</tool_call>", strings) == wanted
    assert toolcall.read_calls(f"weather.get{pairs}", strings) == wanted
    assert toolcall.read_calls("<tool_call>clock.get</tool_call>") == ([("clock.get", {})], False)


def test_two_argument_key_calls_and_a_value_that_is_not_json():
    reply = ("<tool_call>a<arg_key>x</arg_key><arg_value>New York</arg_value></tool_call>"
             '<tool_call>b<arg_key>y</arg_key><arg_value>{"name": "n"}</arg_value></tool_call>')
    assert toolcall.read_calls(reply) == ([("a", {"x": "New York"}), ("b", {"y": {"name": "n"}})], False)
    assert toolcall.read_calls("<tool_call>a<arg_key>x</arg_key>") == ([], True)


def test_marking_keeps_a_declared_text_value_as_text():
    wanted = item([{"name": "f", "params": {"id": ["007"]}}])
    wanted["tools"] = [{"function": {"name": "f", "parameters": {"properties": {"id": {"type": "string"}}}}}]
    assert toolcall.mark(wanted, "<tool_call>f<arg_key>id</arg_key><arg_value>007</arg_value></tool_call>")["correct"]


def test_prose_is_no_call_and_a_broken_attempt_is_unreadable():
    assert toolcall.read_calls("I can't help with that.") == ([], False)
    assert toolcall.read_calls("") == ([], False)
    assert toolcall.read_calls('<tool_call>\n{"name": "a", "arguments": {\n</tool_call>') == ([], True)


def test_reasoning_is_not_read_as_a_call():
    assert toolcall.read_calls('<think>{"name": "a"}</think>no') == ([], False)


@pytest.mark.parametrize(("value", "want", "same"), [
    ("new york, NY.", "New York NY", True),
    ("Boston", "New York", False),
    (1, "1", False),
    (3, 3.0, True),
    (3.0, 3, False),
    (True, 1, False),
    ([1, 2], [1, 2], True),
    ((1, 2), [1, 2], True),
    ([1], [1, 2], False),
    ("x", [1], False),
    ({"a": 1}, {"a": [1]}, True),
    ({"a": 2}, {"a": [1]}, False),
    ({"a": 1, "b": 1}, {"a": [1]}, False),
    ({}, {"a": [1]}, False),
    ({}, {"a": [1, ""]}, True),
    ({"a": 1}, {"a": 1}, True),
    ("x", {"a": [1]}, False),
])
def test_a_value_is_accepted_as_bfcl_accepts_it(value, want, same):
    assert toolcall.same_value(value, want) is same


def item(expected, category="simple"):
    return {"id": "i", "category": category, "expected": expected}


def call(name="weather.get", **args):
    return json.dumps({"name": name, "arguments": args})


def test_a_right_call_is_correct_and_an_optional_argument_may_be_left_out():
    assert toolcall.mark(item([WEATHER]), call(city="paris", days=2))["correct"] is True


def test_the_right_tool_with_wrong_or_missing_arguments_is_told_apart_from_the_wrong_tool():
    wrong_args = toolcall.mark(item([WEATHER]), call(city="Rome", days=2))
    wrong_tool = toolcall.mark(item([WEATHER]), call("clock.get", city="Paris", days=2))
    assert (wrong_args["right_tool"], wrong_args["correct"]) == (True, False)
    assert (wrong_tool["right_tool"], wrong_tool["correct"]) == (False, False)


def test_parallel_calls_need_every_call_in_any_order():
    two = [WEATHER, {"name": "clock.get", "params": {}}]
    assert toolcall.mark(item(two), call("clock.get") + call(city="Paris", days=2))["correct"] is True
    assert toolcall.mark(item(two), call(city="Paris", days=2))["correct"] is False


def test_abstaining_is_correct_only_when_nothing_was_attempted():
    assert toolcall.mark(item([]), "No tool fits.")["correct"] is True
    assert toolcall.mark(item([]), call(city="Paris"))["correct"] is False
    assert toolcall.mark(item([]), '<tool_call>{"name"')["correct"] is False


def test_the_figures_leave_indeterminate_items_out_of_every_rate():
    items = [item([WEATHER]), item([], "irrelevance"), item([WEATHER])]
    marks = [toolcall.mark(items[0], call(city="Paris", days=2)), toolcall.mark(items[1], "no"), None]
    out = toolcall.summarise(items, marks)
    assert out["acc"]["correct"] == 2 and out["acc"]["n"] == 2 and out["indeterminate"] == 1
    assert out["abstained"]["rate"] == 1.0 and out["right_tool"]["n"] == 1 and out["right_arguments"]["rate"] == 1.0
    assert out["categories"]["parallel"] == {"correct": 0, "n": 0, "rate": None, "ci95": None}
    low, high = out["acc"]["ci95"]
    assert 0 < low < 1 and high == pytest.approx(1.0)


# ── the template ────────────────────────────────────────────────────────────────────────────

def items_for(data):
    return toolcall.load_items(data[0], files=data[1])


def test_each_prompt_is_rendered_with_its_own_tools(data):
    items = items_for(data)
    wrapped = toolcall._ToolTokenizer(tokenizer(), items)
    text = wrapped.apply_chat_template([{"role": "user", "content": "000001"}], tokenize=False)
    assert text == "TOOLS weather.get rain in Paris?"
    assert wrapped.pad_token_id == 0 and wrapped("a")["input_ids"]


@pytest.mark.parametrize(("template", "why"), [
    ("{% for m in messages %}{{ m['content'] }}{% endfor %}", "takes no tools"),
    ("{% if tools %}T {% endif %}{{ messages[0]['content'] }}", "doesn't understand"),
    ("{% if tools %}{{ raise_exception('no') }}{% endif %}{{ messages[0]['content'] }}", "would not render"),
])
def test_a_template_the_benchmark_cannot_use_is_not_measured(data, template, why):
    with pytest.raises(toolcall.NotMeasured, match=why):
        toolcall.check_template(tokenizer(template), items_for(data)[0])


def writes(call):
    """A template that shows a tool list and writes a history call as `call`, a Jinja expression over `c`."""
    return ("{% if tools %}<tools>{{ tools | tojson }}</tools>{% endif %}"
            "{% for m in messages %}{{ m['content'] }}{% for t in m.get('tool_calls') or [] %}"
            "{% set c = t['function'] %}" + call + "{% endfor %}{% endfor %}")


#: The shapes the Qwen3 Coder and LFM3, MiniMax, Hermes, GLM, Llama, Mistral and LFM2.5 templates write.
FORMS = {
    "function_tags": "{{ '<tool_call>\\n<function=' + c['name'] + '>\\n' }}{% for k, v in c['arguments'].items() %}"
                     "{{ '<parameter=' + k + '>\\n' + v|string + '\\n</parameter>\\n' }}{% endfor %}"
                     "{{ '</function>\\n</tool_call>' }}",
    "invoke": "{{ '<invoke name=\"' + c['name'] + '\">' }}{% for k, v in c['arguments'].items() %}"
              "{{ '<parameter name=\"' + k + '\">' + v|string + '</parameter>' }}{% endfor %}{{ '</invoke>' }}",
    "json": "{{ '<tool_call>' + c|tojson + '</tool_call>' }}",
    "arg_key": "{{ '<tool_call>' + c['name'] }}{% for k, v in c['arguments'].items() %}"
               "{{ '<arg_key>' + k + '</arg_key><arg_value>' + v|string + '</arg_value>' }}{% endfor %}"
               "{{ '</tool_call>' }}",
    "parameters": "{{ '{\"name\": \"' + c['name'] + '\", \"parameters\": ' + c['arguments']|tojson + '}' }}",
    "text_arguments": "{{ '[TOOL_CALLS] [{\"name\": \"' + c['name'] + '\", \"arguments\": ' + c['arguments'] + '}]' }}",
    "args_marker": "{{ '[TOOL_CALLS]' + c['name'] + '[ARGS]' + c['arguments']|tojson }}",
    "python": "{{ '<|tool_call_start|>[' + c['name'] + '(' }}{% for k, v in c['arguments'].items() %}"
              "{{ k + '=' + (\"'\" + v + \"'\" if v is string else v|string) + ('' if loop.last else ', ') }}"
              "{% endfor %}{{ ')]<|tool_call_end|>' }}",
}


@pytest.mark.parametrize("form", sorted(FORMS))
def test_a_template_whose_calls_the_reader_reads_back_is_measured(data, form):
    toolcall.check_template(tokenizer(writes(FORMS[form])), items_for(data)[0])


@pytest.mark.parametrize(("call", "why"), [
    ("{{ 'call:' + c['name'] + '{city:Paris,days:3}' }}", "writes no call"),
    ("", "writes no call"),
    ("{{ raise_exception('one call only') }}", "one call only"),
])
def test_a_template_whose_calls_the_reader_cannot_read_back_is_not_measured(data, call, why):
    with pytest.raises(toolcall.NotMeasured, match=why):
        toolcall.check_template(tokenizer(writes(call)), items_for(data)[0])


def test_a_template_that_will_not_render_the_probe_is_not_measured(data):
    template = ("{% if tools and tools[0]['function']['name'] == 'probe_weather' %}{{ raise_exception('probe') }}"
                "{% endif %}{% if tools %}T {% endif %}{{ messages[0]['content'] }}")
    with pytest.raises(toolcall.NotMeasured, match="probe"):
        toolcall.check_template(tokenizer(template), items_for(data)[0])


def test_the_cut_between_prompt_and_call_keeps_a_tag_whole():
    call = ("{{ '<function=' + c['name'] + '><parameter=city>Paris</parameter>"
            "<parameter=days>3</parameter></function>' }}")
    template = writes(call) + "{% if add_generation_prompt %}<think>{% endif %}"
    assert toolcall._reads_its_own_calls(tokenizer(template)) == (True, None)


def test_a_call_is_read_as_a_reply_would_arrive_without_its_special_tokens():
    call = "{{ c['name'] + '<eos>' }}(city='Paris', days=3)"
    assert toolcall._reads_its_own_calls(tokenizer(writes(call))) == (True, None)


#: Cached tokenizers and whether the reader understands what their template writes. None is a base of small models;
#: a test is skipped where the machine holds no copy.
CACHED = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-4B", "LiquidAI/LFM3-1.7B", "Qwen/Qwen2.5-0.5B-Instruct"]


@pytest.mark.parametrize("repo", CACHED)
def test_the_real_template_of_a_cached_model_is_understood(data, repo):
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except OSError:
        pytest.skip(f"{repo} isn't in the local model cache")
    toolcall.check_template(tok, items_for(data)[0])


# ── a real pass ─────────────────────────────────────────────────────────────────────────────

def test_a_pass_records_every_item_and_the_card_reads_its_figure(data, tmp_path):
    tok = tokenizer()
    items = items_for(data)
    record = toolcall.measure(tiny_model(tok), tok, items, "cpu", batch=2, max_new=4, total=1240, log=lambda _: None)
    assert record["n"] == 5 and record["n_items"] == 1240 and record["too_long"] == 0
    assert record["acc"]["n"] + record["indeterminate"] == 5


def test_an_item_too_long_to_ask_is_indeterminate_and_not_cut(data, monkeypatch):
    tok = tokenizer()
    monkeypatch.setattr(generation_runtime, "MAX_PROMPT_TOKENS", 3)
    record = toolcall.measure(tiny_model(tok), tok, items_for(data), "cpu", max_new=4, log=lambda _: None)
    assert record["too_long"] == 5 and record["indeterminate"] == 5 and record["acc"]["n"] == 0


def test_no_items_is_refused():
    with pytest.raises(toolcall.ToolCallError, match="no items"):
        toolcall.measure(None, None, [], "cpu")


def test_a_pass_where_most_replies_cannot_be_read_is_not_measured(data, monkeypatch):
    broken = '<tool_call>\n{"name": "a", "arguments": {'
    monkeypatch.setattr(toolcall, "answer", lambda *a, **k: ([broken] * 3 + ["no"] * 2, [False] * 5, [False] * 5))
    tok = tokenizer()
    with pytest.raises(toolcall.NotMeasured, match="3 of the 5 graded replies"):
        toolcall.measure(tiny_model(tok), tok, items_for(data), "cpu", log=lambda _: None)


def test_a_pass_where_half_the_replies_cannot_be_read_is_still_graded(data, monkeypatch):
    broken = '<tool_call>\n{"name": "a", "arguments": {'
    monkeypatch.setattr(toolcall, "answer",
                        lambda *a, **k: ([broken] * 2 + ["no"] * 2 + [""], [False] * 4 + [True], [False] * 5))
    tok = tokenizer()
    record = toolcall.measure(tiny_model(tok), tok, items_for(data), "cpu", log=lambda _: None)
    assert record["unreadable"] == 2 and record["acc"]["n"] == 4 and record["seconds"] >= 0


# ── the command ─────────────────────────────────────────────────────────────────────────────

def run(monkeypatch, data, tmp_path, tok, *extra):
    from senbonzakura import cli

    monkeypatch.setattr(toolcall, "data_files", lambda: data[1])
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (tiny_model(tok), tok))
    out = tmp_path / "toolcall.json"
    status = toolcall.main(["--model", "tiny", "--device", "cpu", "--data", str(data[0]), "--out", str(out),
                            *extra])
    return status, json.loads(out.read_text(encoding="utf-8"))


def test_the_command_writes_a_record_the_card_can_read(monkeypatch, data, tmp_path, capsys):
    tok = tokenizer(TOOLS_TEMPLATE + "<eos>")
    status, record = run(monkeypatch, data, tmp_path, tok, "--max-new", "2")
    assert record["model"] == "tiny" and record["provenance"]
    if record["acc"]["n"]:
        assert status == 0 and "tool calling:" in capsys.readouterr().out
        assert cardresults.measure(tmp_path / "toolcall.json")[2] == 5
    else:
        assert status == 1


def test_the_command_reports_a_graded_figure(monkeypatch, data, tmp_path, capsys):
    monkeypatch.setattr(toolcall, "answer", lambda *a, **k: (["no"] * 5, [False] * 5, [False] * 5))
    status, record = run(monkeypatch, data, tmp_path, tokenizer())
    assert status == 0 and record["acc"]["correct"] == 1 and record["abstained"]["rate"] == 1.0
    assert "tool calling: 1/5 = 0.200" in capsys.readouterr().out
    assert cardresults.measure(tmp_path / "toolcall.json") == (1, 5, 5, 0, 512)


def test_the_command_says_when_nothing_could_be_graded(monkeypatch, data, tmp_path):
    monkeypatch.setattr(toolcall, "answer", lambda *a, **k: ([""] * 5, [True] * 5, [False] * 5))
    status, _record = run(monkeypatch, data, tmp_path, tokenizer())
    assert status == 1


def test_the_command_exits_3_for_a_model_that_takes_no_tools(monkeypatch, data, tmp_path):
    status, record = run(monkeypatch, data, tmp_path, tokenizer("{{ messages[0]['content'] }}"))
    assert status == 3 and "takes no tools" in record["not_quotable"]


@pytest.mark.parametrize("flags", [["--n", "-1"], ["--batch", "0"], ["--max-new", "0"]])
def test_a_count_out_of_range_is_refused(flags):
    with pytest.raises(SystemExit):
        toolcall.main(["--model", "m", "--out", "o", *flags])


def test_the_command_stops_with_the_reason_when_the_data_is_wrong(tmp_path):
    with pytest.raises(SystemExit, match="cannot be read"):
        toolcall.main(["--model", "m", "--out", "o", "--data", str(tmp_path)])


def test_types_are_put_right_inside_lists_and_plain_values_are_kept():
    schema_in = {"anyOf": [{"type": "float"}, {"type": "Boolean"}], "required": ["x"]}
    assert toolcall.json_schema(schema_in) == {"anyOf": [{"type": "number"}, {"type": "boolean"}], "required": ["x"]}
