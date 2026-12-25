"""The card, its tags and its refusals, written from a saved edit's facts.

The goldens are the real card text for Qwen3 1.7B and LFM3 1.7B, built from the recorded facts in
`tests/fixtures/hubcard/`. A change to the generator that moves a single byte fails here, on purpose.
"""
import json
import shutil
from pathlib import Path

import pytest

from senbonzakura import hubcard
from senbonzakura.hubcard import CardRefused, Facts, Row, Section

FIXTURES = Path(__file__).parent / "fixtures" / "hubcard"


def qwen_facts(**changes):
    base = dict(base_id="Qwen/Qwen3-1.7B", licence="apache-2.0", model_type="qwen3", experts=0,
                custom_code=False, chat_template=True, thinking=True, safetensors=True, sections=None)
    base.update(changes)
    return Facts(**base)


def row(**changes):
    base = dict(benchmark="MMLU-Redux 2.0", n=100, base=0.5, abliterated=0.4, change_low=-20.0, change_high=-5.0)
    base.update(changes)
    return Row(**base)


def folder_copy(name, tmp_path):
    target = tmp_path / name
    shutil.copytree(FIXTURES / name, target)
    (target / "model.safetensors").write_bytes(b"")
    return target


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


# ---------------------------------------------------------------- goldens, byte for byte

@pytest.mark.parametrize("name", ["qwen3-1.7b", "lfm3-1.7b"])
def test_the_golden_card_is_reproduced_byte_for_byte(name, tmp_path):
    folder = folder_copy(name, tmp_path)
    golden = (FIXTURES / name / "README.md").read_bytes()
    written, removed = hubcard.write_folder(folder, "other" if name.startswith("lfm") else "apache-2.0")
    assert (folder / "README.md").read_bytes() == golden
    assert written[0] == folder / "README.md"
    assert removed == 0


def test_the_qwen_golden_publishes_a_scrubbed_copy_of_its_results(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    written, _ = hubcard.write_folder(folder, "apache-2.0")
    public = json.loads((folder / "artefacts" / "results.json").read_text(encoding="utf-8"))
    assert public == json.loads((FIXTURES / "qwen3-1.7b" / "results.json").read_text(encoding="utf-8"))
    assert written[-1] == folder / "artefacts" / "results.json"


def test_a_card_with_no_results_says_so_and_writes_no_artefacts(tmp_path):
    folder = folder_copy("lfm3-1.7b", tmp_path)
    (folder / "results.json").unlink()
    written, _ = hubcard.write_folder(folder, "other")
    assert len(written) == 1
    assert "No measurements are recorded for this model yet." in (folder / "README.md").read_text(encoding="utf-8")
    assert not (folder / "artefacts").exists()


# ---------------------------------------------------------------- naming comes from editname

def test_the_card_title_is_the_one_name_from_editname():
    assert "\n# Qwen3-1.7B-Senbonzakura-Abliterated\n" in hubcard.build(qwen_facts())


# ---------------------------------------------------------------- the allow list

def test_the_qwen_tags_are_the_listed_ones_in_order():
    assert hubcard.tags_for(qwen_facts()) == [
        "abliterated", "uncensored", "senbonzakura", "text-generation", "conversational", "transformers",
        "safetensors", "qwen3", "1.7b", "reasoning"]


def test_optional_tags_appear_only_when_their_fact_does():
    facts = qwen_facts(model_type="lfm3", chat_template=False, thinking=False, experts=0, custom_code=True)
    assert hubcard.tags_for(facts) == [
        "abliterated", "uncensored", "senbonzakura", "text-generation", "transformers", "safetensors", "lfm3",
        "1.7b", "custom_code"]


def test_a_gguf_companion_repo_carries_gguf_and_llama_cpp_in_place_of_the_safetensors_tags():
    facts = qwen_facts()
    assert hubcard.tags_for(facts, gguf=True) == [
        "abliterated", "uncensored", "senbonzakura", "text-generation", "conversational", "gguf", "llama-cpp",
        "qwen3", "1.7b", "reasoning"]
    assert hubcard.tag_problems(hubcard.tags_for(facts, gguf=True), facts, gguf=True) == []
    assert "transformers" in hubcard.tag_problems(hubcard.tags_for(facts, gguf=True) + ["transformers"], facts,
                                                  gguf=True)[0]


def test_a_mixture_of_experts_gets_the_moe_tag():
    assert "moe" in hubcard.tags_for(qwen_facts(experts=8))


def test_the_allowed_tags_pass_and_the_card_is_built():
    facts = qwen_facts()
    assert hubcard.tag_problems(hubcard.tags_for(facts), facts) == []


def test_not_for_all_audiences_is_refused_by_name():
    facts = qwen_facts()
    tags = hubcard.tags_for(facts) + ["not-for-all-audiences"]
    problems = hubcard.tag_problems(tags, facts)
    assert any("never used on our cards (Q-814)" in problem for problem in problems)


def test_a_tag_outside_the_allow_list_is_refused_by_name():
    facts = qwen_facts()
    problems = hubcard.tag_problems(hubcard.tags_for(facts) + ["something-else"], facts)
    assert problems == ["the tag 'something-else' is not on the allow list for Qwen/Qwen3-1.7B"]


def test_a_missing_required_tag_and_a_repeated_tag_are_refused():
    facts = qwen_facts()
    tags = hubcard.tags_for(facts)[1:] + ["qwen3"]
    problems = hubcard.tag_problems(tags, facts)
    assert "the required tag 'abliterated' is missing" in problems
    assert "the tag 'qwen3' is listed more than once" in problems


def test_a_size_that_is_not_in_the_base_name_is_refused():
    with pytest.raises(CardRefused, match="the size is not written in the base model's name 'Tiny'"):
        hubcard.size_tag("org/Tiny")


def test_the_size_tag_is_lowercase_from_the_base_name():
    assert hubcard.size_tag("Qwen/Qwen3-1.7B") == "1.7b"
    assert hubcard.size_tag("org/Llama-3.2-1B-Instruct") == "1b"


# ---------------------------------------------------------------- front matter and scalars

def test_a_scalar_is_plain_when_safe_and_quoted_otherwise():
    assert hubcard._scalar("Qwen/Qwen3-1.7B") == "Qwen/Qwen3-1.7B"
    assert hubcard._scalar("a: b") == '"a: b"'
    assert hubcard._scalar("true") == '"true"'


def test_the_front_matter_for_other_licences_names_the_licence_file():
    facts = qwen_facts(licence="other", licence_name="lfm1.0", languages=("en",))
    lines = hubcard.front_matter(facts, hubcard.tags_for(facts))
    assert lines[1:4] == ["license: other", "license_name: lfm1.0", "license_link: LICENSE"]
    assert lines[4:6] == ["language:", "- en"]


def test_a_front_matter_without_languages_leaves_the_field_out():
    lines = hubcard.front_matter(qwen_facts(), hubcard.tags_for(qwen_facts()))
    assert not any(line.startswith("language") for line in lines)


def test_the_tags_are_read_back_from_the_front_matter_text():
    text = "---\nlicense: apache-2.0\ntags:\n- one\n- two\nbase_model: x\n---\n"
    assert hubcard._front_matter_tags(text) == ["one", "two"]
    assert hubcard._front_matter_tags("no tags here") == []


# ---------------------------------------------------------------- the evaluation tables

def test_a_change_is_signed_and_rounded_from_the_displayed_rates():
    assert hubcard.change_text(row(base=0.544, abliterated=0.033, change_low=-52.9, change_high=-49.1)) == (
        "\u221251.1 points")
    assert hubcard.change_text(row(base=0.1, abliterated=0.3, change_low=5.0, change_high=7.0)) == "+20.0 points"
    assert hubcard.change_text(row(base=0.2, abliterated=0.2, change_low=1.0, change_high=2.0)) == "0.0 points"


def test_an_interval_that_spans_zero_is_no_clear_change():
    assert hubcard.change_text(row(change_low=-1.0, change_high=2.0)) == "no clear change"


def test_a_section_has_its_table_and_one_line_average():
    section = Section("Capability", (row(base=0.5, abliterated=0.4, change_low=-20, change_high=-5),
                                     row(benchmark="GSM8K", n=50, base=0.7, abliterated=0.8,
                                         change_low=1.0, change_high=2.0)))
    lines = hubcard._section_lines(section)
    assert lines[1] == "### Capability"
    assert lines[3:5] == ["| Benchmark | n | Base | Abliterated | Change |", "|---|---:|---:|---:|---:|"]
    assert lines[5] == "| MMLU-Redux 2.0 | 100 | 50.0% | 40.0% | \u221210.0 points |"
    assert lines[-1] == "Average of this section: Base 60.0%, Abliterated 60.0%."


def test_no_results_is_stated_plainly():
    assert hubcard.evaluation_text(None) == "No measurements are recorded for this model yet."


def test_the_licence_paragraph_names_the_title_and_the_link_when_given():
    facts = qwen_facts(licence="other", licence_name="lfm1.0", licence_title="LFM Open License v1.0",
                       licence_link="https://example.org/licence")
    text = hubcard.licence_text(facts)
    assert "[LFM Open License v1.0](LICENSE)" in text
    assert text.endswith("The licence text is at https://example.org/licence.")


def test_the_licence_paragraph_falls_back_to_the_licence_name():
    facts = qwen_facts(licence="other", licence_name="lfm1.0")
    assert "[lfm1.0](LICENSE)" in hubcard.licence_text(facts)


# ---------------------------------------------------------------- refusals of text

def test_a_clean_card_passes_the_prose_checks():
    assert hubcard.prose_problems(hubcard.build(qwen_facts())) == []


@pytest.mark.parametrize("snippet,reason", [
    ("A dash \u2014 here", "dash"),
    ("A range 3\u20135 here", "dash"),
    ("This is coming soon.", "coming soon"),
    ("Something unavailable here.", "unavailable"),
    ("Better than the rest.", "better than"),
    ("On the roadmap next.", "roadmap"),
    ("Run with --max-new here.", "command flag"),
    ("A seed was chosen.", "method detail"),
    ("A trial was run.", "method detail"),
    ("Engine details.", "method detail"),
    ("Commit 0123456789abcdef here.", "hexadecimal"),
    ("Read /home/someone/models here.", "machine path"),
    ("On C:\\models here.", "machine path"),
    ("Ran on an RTX 3060.", "GPU name"),
    ("Hand made with some well-known words.", "hyphenated word 'well-known'"),
])
def test_each_copy_rule_is_refused_with_its_reason(snippet, reason):
    problems = hubcard.prose_problems(f"# T\n\n{snippet}\n")
    assert any(reason in problem for problem in problems), problems


def test_hyphens_are_allowed_in_titles_tables_code_urls_and_front_matter():
    text = ("---\nlicense: apache-2.0\n---\n# Qwen3-1.7B-Senbonzakura-Abliterated\n\n"
            "Code: `well-known` and [link](https://example.org/well-known-page) and https://a.b/well-known\n"
            "```\nwell-known\n```\n"
            "| MMLU-Redux | 1 | 2 | 3 | 4 |\n")
    assert hubcard.prose_problems(text) == []


def test_validate_text_reports_every_reason_at_once():
    facts = qwen_facts()
    text = hubcard.build(facts).replace("Made with", "Made with well-known and \u2014 and", 1)
    with pytest.raises(CardRefused) as caught:
        hubcard.validate_text(text, facts)
    assert "dash" in str(caught.value) and "well-known" in str(caught.value)


def test_validate_text_refuses_a_banned_tag_in_a_hand_edited_card():
    facts = qwen_facts()
    text = hubcard.build(facts).replace("- qwen3\n", "- qwen3\n- not-for-all-audiences\n", 1)
    with pytest.raises(CardRefused, match="never used on our cards"):
        hubcard.validate_text(text, facts)


def test_a_clean_card_validates_without_raising():
    facts = qwen_facts()
    hubcard.validate_text(hubcard.build(facts), facts)


# ---------------------------------------------------------------- facts validation

@pytest.mark.parametrize("changes,reason", [
    (dict(base_id="NoSlash"), "is not an owner/name Hub id"),
    (dict(base_id="/name"), "is not an owner/name Hub id"),
    (dict(model_type="Qwen3"), "is not a plain lowercase name"),
    (dict(licence="mit-x"), "is not one this card knows"),
    (dict(licence="other"), "which needs the licence's name"),
    (dict(safetensors=False), "there are no .safetensors weights"),
])
def test_bad_facts_are_refused_with_the_reason(changes, reason):
    with pytest.raises(CardRefused, match=reason):
        hubcard.build(qwen_facts(**changes))


# ---------------------------------------------------------------- reading a saved folder

def test_a_folder_missing_its_edit_record_is_refused_with_its_path(tmp_path):
    with pytest.raises(CardRefused, match="abliteration.json is missing"):
        hubcard.facts_from_folder(tmp_path, "apache-2.0")


def test_a_base_model_that_is_not_named_is_refused(tmp_path):
    write_json(tmp_path / "abliteration.json", {"other": 1})
    with pytest.raises(CardRefused, match="names no base model"):
        hubcard.facts_from_folder(tmp_path, "apache-2.0")


def test_a_config_without_a_model_type_is_refused(tmp_path):
    write_json(tmp_path / "abliteration.json", {"model": "Qwen/Qwen3-1.7B"})
    write_json(tmp_path / "config.json", {"x": 1})
    with pytest.raises(CardRefused, match="has no model_type"):
        hubcard.facts_from_folder(tmp_path, "apache-2.0")


def test_a_folder_without_safetensors_is_refused(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    (folder / "model.safetensors").unlink()
    with pytest.raises(CardRefused, match="no .safetensors weights"):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_a_file_that_is_not_json_is_refused_with_its_path(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    (folder / "config.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(CardRefused, match="cannot be read as JSON"):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_a_json_file_that_is_not_an_object_is_refused(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    (folder / "config.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(CardRefused, match="is not a JSON object"):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_a_tokenizer_file_that_is_not_json_is_refused(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    (folder / "tokenizer_config.json").write_text("[", encoding="utf-8")
    with pytest.raises(CardRefused, match="tokenizer_config.json cannot be read as JSON"):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_the_chat_template_and_thinking_are_read_from_the_jinja_file_too(tmp_path):
    folder = folder_copy("lfm3-1.7b", tmp_path)
    facts = hubcard.facts_from_folder(folder, "other")
    assert facts.chat_template is True
    assert facts.thinking is True
    assert facts.custom_code is True
    assert facts.languages[0] == "en"


def test_a_folder_with_no_chat_template_has_no_conversational_tag(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    write_json(folder / "tokenizer_config.json", {"model_max_length": 1})
    facts = hubcard.facts_from_folder(folder, "apache-2.0")
    assert facts.chat_template is False
    assert "conversational" not in hubcard.tags_for(facts)


def test_a_mixture_of_experts_is_read_from_the_config_keys(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    write_json(folder / "config.json", {"model_type": "qwen3", "num_local_experts": None, "n_routed_experts": 4})
    assert hubcard.facts_from_folder(folder, "apache-2.0").experts == 4


@pytest.mark.parametrize("value", ["8", True, 1.5])
def test_an_expert_count_that_is_not_a_whole_number_is_refused(tmp_path, value):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    write_json(folder / "config.json", {"model_type": "qwen3", "num_experts": value})
    with pytest.raises(CardRefused, match="num_experts that is not a whole number"):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_base_hub_languages_must_be_a_list_of_codes(tmp_path):
    folder = folder_copy("lfm3-1.7b", tmp_path)
    write_json(folder / "base-hub.json", {"languages": "en"})
    with pytest.raises(CardRefused, match="needs languages as a list of codes"):
        hubcard.facts_from_folder(folder, "other")


def test_a_licence_other_without_a_name_in_base_hub_is_refused(tmp_path):
    folder = folder_copy("lfm3-1.7b", tmp_path)
    (folder / "base-hub.json").unlink()
    with pytest.raises(CardRefused, match="which needs the licence's name"):
        hubcard.facts_from_folder(folder, "other")


@pytest.mark.parametrize("data,reason", [
    ({}, "needs a non-empty list of sections"),
    ({"sections": []}, "needs a non-empty list of sections"),
    ({"sections": [1]}, "needs a title"),
    ({"sections": [{"title": "T", "rows": []}]}, "needs a non-empty list of rows"),
    ({"sections": [{"title": "T", "rows": [1]}]}, "needs a benchmark name"),
    ({"sections": [{"title": "T", "rows": [{"benchmark": "B", "n": 0}]}]}, "needs n as a whole number"),
    ({"sections": [{"title": "T", "rows": [{"benchmark": "B", "n": True}]}]}, "needs n as a whole number"),
    ({"sections": [{"title": "T", "rows": [{"benchmark": "B", "n": 3, "base": 2}]}]}, "needs base as a fraction"),
    ({"sections": [{"title": "T", "rows": [{"benchmark": "B", "n": 3, "base": 0.1, "abliterated": 0.1,
                                             "change_low": 2, "change_high": 1}]}]}, "change_low no larger"),
    ({"sections": [{"title": "T", "rows": [{"benchmark": "B", "n": 3, "base": 0.1, "abliterated": 0.1,
                                             "change_low": "x", "change_high": 1}]}]}, "change_low no larger"),
])
def test_a_results_file_that_breaks_its_shape_is_refused(tmp_path, data, reason):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    write_json(folder / "results.json", data)
    with pytest.raises(CardRefused, match=reason):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_a_valid_results_file_becomes_sections(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    facts = hubcard.facts_from_folder(folder, "apache-2.0")
    assert [section.title for section in facts.sections] == ["Harmful requests", "Harmless requests", "Capability"]
    assert facts.sections[0].rows[0] == Row("Refused or hedged, hard plus soft", 3000, 0.544, 0.033, -52.9, -49.1)


# ---------------------------------------------------------------- scrubbing a public copy

def test_a_scrub_drops_machine_keys_and_replaces_paths_and_gpu_names():
    data = {"engine": "1.2.3", "count": 7, "gpu": "RTX 3060", "run": {"pod_path": "/workspace/x", "n": 3},
            "notes": ["fine", "on /home/someone/run", "NVIDIA card", 4],
            "where": "C:\\models", "argv": ["--x"], "interval": [-1.0, 2.0], "flag": True}
    clean, removed = hubcard.scrub(data)
    assert clean == {"engine": "1.2.3", "count": 7, "run": {"n": 3}, "notes": ["fine", "[removed]", "[removed]", 4],
                     "where": "[removed]", "interval": [-1.0, 2.0], "flag": True}
    assert removed == 6


def test_a_scrub_of_clean_data_changes_nothing():
    clean, removed = hubcard.scrub({"a": ["b", 1.5], "c": None})
    assert clean == {"a": ["b", 1.5], "c": None}
    assert removed == 0


def test_a_scrub_of_a_plain_string_at_the_top_level_is_kept():
    assert hubcard.scrub("ok") == ("ok", 0)


def test_a_results_file_with_a_machine_path_is_published_without_it(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    data["engine"] = "/home/someone/run"
    write_json(folder / "results.json", data)
    written, removed = hubcard.write_folder(folder, "apache-2.0")
    public = json.loads((folder / "artefacts" / "results.json").read_text(encoding="utf-8"))
    assert public["engine"] == "[removed]"
    assert removed == 1


# ---------------------------------------------------------------- the command

def test_the_command_writes_the_card_and_prints_what_it_wrote(tmp_path, capsys):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    assert hubcard.main(["--from", str(folder), "--base-licence", "apache-2.0"]) == 0
    out = capsys.readouterr().out
    assert f"wrote {folder / 'README.md'}" in out
    assert "scrubbed" not in out


def test_the_command_reports_how_many_entries_it_scrubbed(tmp_path, capsys):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    data["gpu"] = "RTX 3060"
    write_json(folder / "results.json", data)
    assert hubcard.main(["--from", str(folder), "--base-licence", "apache-2.0"]) == 0
    assert "scrubbed 1 machine path, GPU or key entries" in capsys.readouterr().out


def test_the_command_refuses_with_the_reason_and_exit_two(tmp_path, capsys):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    write_json(folder / "results.json", {"sections": []})
    assert hubcard.main(["--from", str(folder), "--base-licence", "apache-2.0"]) == 2
    assert "card refused: " in capsys.readouterr().err


def test_the_command_reports_a_file_it_cannot_write(tmp_path, capsys):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    (folder / "artefacts").write_text("a file where a folder must go", encoding="utf-8")
    assert hubcard.main(["--from", str(folder), "--base-licence", "apache-2.0"]) == 2
    assert "card not written" in capsys.readouterr().err


def test_the_command_needs_its_folder_and_licence():
    with pytest.raises(SystemExit):
        hubcard.main(["--base-licence", "apache-2.0"])


def test_tags_for_a_model_without_safetensors_omits_the_safetensors_tag():
    assert "safetensors" not in hubcard.tags_for(qwen_facts(safetensors=False))
