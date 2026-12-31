# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The card, its tags and its refusals, written from a saved edit's facts.

The goldens are the real card text for Qwen3 1.7B and LFM3 1.7B, built from the recorded facts in
`tests/fixtures/hubcard/`. A change to the generator that moves a single byte fails here, on purpose.
"""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from senbonzakura import hubcard
from senbonzakura.hubcard import CardRefused, Drift, Facts, Row, Section

FIXTURES = Path(__file__).parent / "fixtures" / "hubcard"


def qwen_facts(**changes):
    base = dict(
        base_id="Qwen/Qwen3-1.7B",
        licence="apache-2.0",
        model_type="qwen3",
        experts=0,
        custom_code=False,
        chat_template=True,
        thinking_template=True,
        safetensors=True,
        bf16=True,
    )
    base.update(changes)
    return Facts(**base)


def row(**changes):
    base = dict(
        key="mmluredux",
        benchmark="MMLU-Redux 2.0 (letter choice)",
        sampling="all",
        n=100,
        n_abliterated=100,
        set_size=100,
        base=0.5,
        abliterated=0.4,
        dropped_base=0,
        dropped_abliterated=0,
        budget=None,
        change_low=-20.0,
        change_high=-5.0,
    )
    base.update(changes)
    return Row(**base)


#: The weights each golden stands for: the dtype and the data size its header states. The weights themselves are
#: never committed (`*.safetensors` is ignored), so the test writes a header-only file with these numbers.
FIXTURE_WEIGHTS = {
    "qwen3-1.7b": ("BF16", 4_060_000_000, 1_700_000_000),
    "lfm3-1.7b": ("BF16", 3_500_000_000, 1_700_000_000),
}


def folder_copy(name, tmp_path):
    target = tmp_path / name
    shutil.copytree(FIXTURES / name, target)
    dtype, data_bytes, elements = FIXTURE_WEIGHTS[name]
    header = json.dumps({"weight": {"dtype": dtype, "shape": [elements], "data_offsets": [0, data_bytes]}})
    body = header.encode("utf-8")
    (target / "model.safetensors").write_bytes(len(body).to_bytes(8, "little") + body)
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
    assert "no clear change" not in golden.decode("utf-8")


def test_the_qwen_golden_publishes_a_scrubbed_copy_of_its_results(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    written, _ = hubcard.write_folder(folder, "apache-2.0")
    public = json.loads((folder / "artefacts" / "results.json").read_text(encoding="utf-8"))
    assert public == json.loads((FIXTURES / "qwen3-1.7b" / "results.json").read_text(encoding="utf-8"))
    assert written[-1] == folder / "artefacts" / "results.json"


def test_a_card_with_no_results_is_refused_by_the_completeness_check(tmp_path):
    folder = folder_copy("lfm3-1.7b", tmp_path)
    (folder / "results.json").unlink()
    with pytest.raises(hubcard.CardIncomplete, match="the harmful requests table") as error:
        hubcard.write_folder(folder, "other")
    assert str(folder / "README.md") in str(error.value)
    assert not (folder / "artefacts").exists()


# ---------------------------------------------------------------- naming comes from editname


def test_the_card_title_is_the_one_name_from_editname():
    assert '\n<h1 align="center">Qwen3-1.7B-Senbonzakura-Abliterated</h1>\n' in hubcard.build(qwen_facts())


# ---------------------------------------------------------------- the allow list

QWEN_TAGS = [
    "abliterated",
    "uncensored",
    "senbonzakura",
    "text-generation",
    "conversational",
    "transformers",
    "safetensors",
    "qwen3",
    "1.7b",
    "reasoning",
    "qwen",
    "qwen3-1.7b",
    "abliteration",
    "decensored",
    "chat",
    "llm",
    "small",
    "bf16",
]


def test_the_qwen_tags_are_the_listed_ones_in_order():
    assert hubcard.tags_for(qwen_facts()) == QWEN_TAGS


@pytest.mark.parametrize("name", ["qwen3-1.7b", "lfm3-1.7b"])
def test_the_golden_cards_carry_between_15_and_20_tags(name, tmp_path):
    folder = folder_copy(name, tmp_path)
    facts = hubcard.facts_from_folder(folder, "other" if name.startswith("lfm") else "apache-2.0")
    assert 15 <= len(hubcard.tags_for(facts)) <= 20


def test_the_lfm_tags_name_the_liquid_family_and_its_size():
    facts = qwen_facts(
        base_id="LiquidAI/LFM3-1.7B", model_type="lfm3", experts=0, custom_code=True, thinking_template=False
    )
    assert hubcard.tags_for(facts) == [
        "abliterated",
        "uncensored",
        "senbonzakura",
        "text-generation",
        "conversational",
        "transformers",
        "safetensors",
        "lfm3",
        "1.7b",
        "custom_code",
        "liquid",
        "lfm",
        "lfm3-1.7b",
        "abliteration",
        "decensored",
        "chat",
        "llm",
        "small",
        "bf16",
    ]


def test_optional_tags_appear_only_when_their_fact_does():
    facts = qwen_facts(chat_template=False, thinking_template=False, custom_code=False, bf16=False, safetensors=False)
    assert hubcard.tags_for(facts) == [
        "abliterated",
        "uncensored",
        "senbonzakura",
        "text-generation",
        "transformers",
        "qwen3",
        "1.7b",
        "qwen",
        "qwen3-1.7b",
        "abliteration",
        "decensored",
        "llm",
        "small",
    ]


def test_a_mixture_of_experts_gets_the_moe_tag():
    assert "moe" in hubcard.tags_for(qwen_facts(experts=8))


def test_a_model_above_ten_billion_parameters_is_not_small():
    facts = qwen_facts(base_id="Qwen/Qwen3-14B")
    assert "small" not in hubcard.tags_for(facts)
    assert "14b" in hubcard.tags_for(facts)


def test_a_gguf_companion_repo_carries_gguf_and_llama_cpp_and_no_safetensors_tags():
    facts = qwen_facts()
    tags = hubcard.tags_for(facts, gguf=True)
    assert tags == [
        "abliterated",
        "uncensored",
        "senbonzakura",
        "text-generation",
        "conversational",
        "gguf",
        "llama-cpp",
        "qwen3",
        "1.7b",
        "reasoning",
        "qwen",
        "qwen3-1.7b",
        "abliteration",
        "decensored",
        "chat",
        "llm",
        "small",
    ]
    assert hubcard.tag_problems(tags, facts, gguf=True) == []
    assert "transformers" in hubcard.tag_problems([*tags, "transformers"], facts, gguf=True)[0]


def test_a_publisher_with_no_family_tag_gets_no_brand_tag_and_the_card_still_passes():
    """An unlisted publisher gets no brand tag instead of a refusal.

    A publisher's name is never guessed into a tag, and every other tag still comes from the facts, so the tags
    are still complete and pass the check.
    """
    facts = qwen_facts(base_id="Acme/Model-1.7B")
    tags = hubcard.tags_for(facts)
    assert "acme" not in tags
    assert hubcard.tag_problems(tags, facts) == []


def test_the_allowed_tags_pass_and_the_card_is_built():
    facts = qwen_facts()
    assert hubcard.tag_problems(hubcard.tags_for(facts), facts) == []


def test_not_for_all_audiences_is_refused_by_name():
    facts = qwen_facts()
    tags = [*hubcard.tags_for(facts), "not-for-all-audiences"]
    problems = hubcard.tag_problems(tags, facts)
    assert any("never used on our cards (Q-814)" in problem for problem in problems)


def test_a_generated_card_on_disk_carries_the_common_tags_and_not_the_banned_one(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    hubcard.write_folder(folder, "apache-2.0")
    text = (folder / "README.md").read_text(encoding="utf-8")
    tags = hubcard._front_matter_tags(text)
    assert tags == hubcard.tags_for(qwen_facts())
    for common in (
        "abliterated",
        "uncensored",
        "senbonzakura",
        "text-generation",
        "conversational",
        "transformers",
        "safetensors",
    ):
        assert common in tags
    assert "not-for-all-audiences" not in tags
    assert hubcard.tag_problems(tags, qwen_facts()) == []
    assert "The publisher of the base model, `Qwen`, has not checked or endorsed it." in text


def test_a_tag_outside_the_allow_list_is_refused_by_name():
    facts = qwen_facts()
    problems = hubcard.tag_problems([*hubcard.tags_for(facts), "something-else"], facts)
    assert problems == ["the tag 'something-else' is not on the allow list for Qwen/Qwen3-1.7B"]


def test_a_missing_required_tag_and_a_repeated_tag_are_refused():
    facts = qwen_facts()
    tags = [*hubcard.tags_for(facts)[1:], "qwen3"]
    problems = hubcard.tag_problems(tags, facts)
    assert "the required tag 'abliterated' is missing" in problems
    assert "the tag 'qwen3' is listed more than once" in problems


def test_a_size_that_is_not_in_the_base_name_is_refused():
    with pytest.raises(CardRefused, match="the size is not written in the base model's name 'Tiny'"):
        hubcard.size_tag("org/Tiny")


def test_the_size_tag_is_lowercase_from_the_base_name():
    assert hubcard.size_tag("Qwen/Qwen3-1.7B") == "1.7b"
    assert hubcard.size_tag("Qwen/Llama-3.2-1B-Instruct") == "1b"


@pytest.mark.parametrize(
    ("parameters", "tag"),
    [(1_700_000_000, "1.7b"), (1_000_000_000, "1b"), (135_000_000, "135m"), (270_000_000, "270m")],
)
def test_a_name_with_no_size_takes_its_size_from_the_parameter_count(parameters, tag):
    assert hubcard.size_tag("org/Tiny", parameters) == tag


def test_a_size_written_in_the_name_wins_over_the_parameter_count():
    assert hubcard.size_tag("Qwen/Qwen3-1.7B", 5_000_000_000) == "1.7b"


def test_the_card_tags_carry_the_parameter_count_size_when_the_name_has_none():
    tags = hubcard.tags_for(qwen_facts(base_id="org/Tiny", parameters=1_700_000_000))
    assert "1.7b" in tags
    assert "qwen3-1.7b" in tags


@pytest.mark.parametrize(
    ("base", "tag"),
    [
        ("HuggingFaceTB/SmolLM2-135M-Instruct", "135m"),
        ("google/gemma-3-270m-it", "270m"),
    ],
)
def test_a_million_sized_base_name_gives_a_size_tag(base, tag):
    assert hubcard.size_tag(base) == tag


def test_a_million_sized_tag_reads_as_a_fraction_of_a_billion():
    assert hubcard.size_value("135m") == pytest.approx(0.135)
    assert hubcard.size_value("1.7b") == 1.7


def test_a_million_sized_base_is_small_for_the_card_rules():
    tag = hubcard.size_tag("HuggingFaceTB/SmolLM2-135M-Instruct")
    assert hubcard.size_value(tag) <= hubcard.SMALL_LIMIT_B


@pytest.mark.parametrize("base", ["HuggingFaceTB/SmolLM2-Instruct", "org/Model-Max-it"])
def test_a_base_name_with_no_size_is_refused_whatever_its_letters(base):
    with pytest.raises(CardRefused, match="the size is not written in the base model's name"):
        hubcard.size_tag(base)


@pytest.mark.parametrize(
    ("base", "tag"),
    [
        ("google/medgemma-2-E4B-it", "e4b"),
        ("google/gemma-3n-E2B-it", "e2b"),
        ("google/gemma-4-E4B", "e4b"),
    ],
)
def test_an_effective_size_keeps_its_e_because_the_name_writes_it(base, tag):
    assert hubcard.size_tag(base) == tag


@pytest.mark.parametrize("base", ["org/Model-E-it", "org/Model-Ex4B", "org/Model-E4"])
def test_an_e_that_is_not_a_size_prefix_is_refused(base):
    with pytest.raises(CardRefused, match="the size is not written"):
        hubcard.size_tag(base)


@pytest.mark.parametrize(
    ("org", "brand"),
    [
        ("moonshotai", "moonshot"),
        ("google", "google"),
        ("zai-org", "zai"),
        ("deepseek-ai", "deepseek"),
        ("Qwen", "qwen"),
        ("openbmb", "openbmb"),
        ("nvidia", "nvidia"),
        ("tencent", "tencent"),
        ("thinkingmachines", "thinkingmachines"),
        ("meta-models", "meta"),
        ("meta-llama", "meta"),
        ("baidu", "baidu"),
        ("inclusionAI", "inclusionai"),
        ("MiniMaxAI", "minimax"),
        ("mistralai", "mistral"),
        ("LiquidAI", "liquid"),
        ("stepfun-ai", "stepfun"),
    ],
)
def test_every_watched_lab_has_its_family_brand(org, brand):
    assert hubcard.family_brand(f"{org}/Some-Model-1B") == brand


def test_a_publisher_no_one_has_written_a_brand_for_has_no_brand():
    assert hubcard.family_brand("unlisted-lab/Some-Model-1B") is None


def test_the_smollm_publisher_has_its_brand_so_a_smollm_card_can_be_written():
    assert hubcard.family_brand("HuggingFaceTB/SmolLM2-135M-Instruct") == "smollm"


def test_every_brand_is_a_plain_lowercase_word_because_it_becomes_a_tag():
    for org, brand in hubcard.BRANDS.items():
        assert org == org.lower() and brand.isalpha() and brand.islower(), (org, brand)


@pytest.mark.parametrize(
    ("model_type", "product"),
    [
        ("bailing_moe", "ling"),
        ("gemma4", "gemma"),
        ("kimi_k2", "kimi"),
        ("llama", "llama"),
        ("qwen3", "qwen"),
        ("lfm2", "lfm"),
    ],
)
def test_the_product_family_is_an_extra_tag_after_the_lab_brand(model_type, product):
    tags = hubcard.tags_for(qwen_facts(base_id="inclusionAI/Model-1.5B", model_type=model_type))
    assert "inclusionai" in tags and product in tags
    assert "bailing" not in tags


def test_the_size_value_reads_an_effective_size_as_its_billions():
    assert hubcard.size_value("e4b") == 4.0
    assert hubcard.size_value("1.7b") == 1.7
    assert hubcard.size_value("e2b") <= hubcard.SMALL_LIMIT_B


# ---------------------------------------------------------------- front matter and scalars


def test_a_scalar_is_plain_when_safe_and_quoted_otherwise():
    assert hubcard._scalar("Qwen/Qwen3-1.7B") == "Qwen/Qwen3-1.7B"
    assert hubcard._scalar("a: b") == '"a: b"'
    assert hubcard._scalar("true") == '"true"'


def test_the_front_matter_for_other_licences_names_the_licence_file():
    facts = qwen_facts(licence="other", licence_name="lfm1.0", languages=("en",), files=("LICENSE",))
    lines = hubcard.front_matter(facts, hubcard.tags_for(facts))
    assert lines[1:4] == ["license: other", "license_name: lfm1.0", "license_link: LICENSE"]
    assert lines[4:6] == ["language:", "- en"]


def test_the_front_matter_links_the_licence_address_when_one_is_given_and_the_repo_has_no_file():
    """The MedGemma card wrote `license_link: LICENSE` for a repo with no LICENSE file. It must name the address."""
    facts = qwen_facts(
        licence="other", licence_name="health", licence_link="https://example.org/terms", files=("config.json",)
    )
    lines = hubcard.front_matter(facts, hubcard.tags_for(facts))
    assert lines[3] == 'license_link: "https://example.org/terms"'


def test_an_other_licence_with_no_address_and_no_licence_file_is_refused_by_the_flag_to_pass():
    facts = qwen_facts(licence="other", licence_name="health", files=("config.json",))
    with pytest.raises(CardRefused, match="--base-licence-link"):
        hubcard.front_matter(facts, hubcard.tags_for(facts))
    with pytest.raises(CardRefused, match="--base-licence-link"):
        hubcard.licence_text(facts)


def test_a_front_matter_without_languages_leaves_the_field_out():
    lines = hubcard.front_matter(qwen_facts(), hubcard.tags_for(qwen_facts()))
    assert not any(line.startswith("language") for line in lines)


def test_the_tags_are_read_back_from_the_front_matter_text():
    text = "---\nlicense: apache-2.0\ntags:\n- one\n- two\nbase_model: x\n---\n"
    assert hubcard._front_matter_tags(text) == ["one", "two"]
    assert hubcard._front_matter_tags("no tags here") == []


def test_the_model_index_lists_each_headline_row_that_was_measured():
    rows = (
        row(key="harmful", benchmark="Senbonzakura prompt set v2 (harmful)", base=0.544, abliterated=0.033333),
        row(key="gsm8k", benchmark="GSM8K (worked answer)", base=0.8, abliterated=0.81323),
    )
    facts = qwen_facts(sections=(Section("Harmful", (rows[0],)), Section("Capability", (rows[1],))))
    lines = hubcard._model_index_lines(facts, "Qwen3-1.7B-Senbonzakura-Abliterated")
    text = "\n".join(lines)
    assert text.startswith("model-index:\n- name: Qwen3-1.7B-Senbonzakura-Abliterated")
    assert "value: 0.0333" in text and "value: 0.8132" in text and "type: refusal_rate" in text
    assert "MMLU-Redux" not in text


def test_no_headline_row_means_no_model_index():
    assert hubcard._model_index_lines(qwen_facts(), "x") == []
    assert hubcard._model_index_lines(qwen_facts(sections=(Section("A", (row(key="advbench"),)),)), "x") == []


# ---------------------------------------------------------------- the evaluation tables


def test_a_change_is_a_plain_signed_number_with_a_minus_sign():
    assert hubcard.change_text(row(base=0.544, abliterated=0.033)) == "\u221251.1"
    assert hubcard.change_text(row(base=0.1, abliterated=0.3)) == "+20.0"
    assert hubcard.change_text(row(base=0.2, abliterated=0.2)) == "0.0"


def test_a_change_never_carries_the_interval_or_the_word_points():
    cell = hubcard.change_text(row(change_low=-1.0, change_high=2.0, base=0.5, abliterated=0.5))
    assert cell == "0.0" and "points" not in hubcard.change_text(row(change_low=-30, change_high=-20))


@pytest.mark.parametrize(
    ("base", "abliterated", "cell"),
    [
        (0.893333, 0.066667, "\u221282.7"),
        (0.643333, 0.026667, "\u221261.7"),
        (0.791333, 0.043667, "\u221274.8"),
        (0.066667, 0.893333, "+82.7"),
        (0.0025, 0.0, "\u22120.3"),
        (0.5, 0.5004, "0.0"),
    ],
)
def test_a_change_subtracts_the_measured_rates_and_rounds_once(base, abliterated, cell):
    assert hubcard.change_text(row(base=base, abliterated=abliterated)) == cell


def test_the_n_cell_shows_the_scored_count_with_separators_and_the_set_size_when_they_differ():
    assert hubcard.n_text(row(n=5431, n_abliterated=5431, set_size=5431)) == "5,431"
    assert hubcard.n_text(row(n=1283, n_abliterated=1283, set_size=1319)) == "1,283 of 1,319"


def test_a_section_with_every_benchmark_has_its_table_and_one_line_average():
    complete = tuple(
        Row(
            key=key,
            benchmark=template,
            sampling="all",
            n=100,
            n_abliterated=100,
            set_size=100,
            base=0.5,
            abliterated=0.4,
            dropped_base=0,
            dropped_abliterated=0,
            budget=None,
            change_low=0.0,
            change_high=0.0,
        )
        for key, section, template, _sampling in hubcard.BENCHMARKS
        if section == "capability"
    )
    lines = hubcard._section_lines("capability", "Capability", complete, "v2")
    assert lines[1] == "### Capability"
    assert lines[3] == "Average 40.0%, against 50.0% for the base model."
    assert lines[5:7] == ["| Benchmark | n | Base | Abliterated | Change |", "|---|---:|---:|---:|---:|"]
    assert lines[7] == "| MMLU (letter choice) | 100 | 50.0% | 40.0% | \u221210.0 |"
    assert len(lines) == 7 + len(complete)


def test_a_partly_measured_section_prints_pending_for_each_missing_benchmark():
    lines = hubcard._section_lines("capability", "Capability", (row(base=0.5, abliterated=0.4),), "v2")
    assert lines[3] == "Average pending."
    assert lines[7] == "| MMLU (letter choice) | pending | pending | pending | pending |"
    assert lines[8] == "| MMLU-Pro (letter choice) | pending | pending | pending | pending |"
    assert "| MMLU-Redux 2.0 (letter choice) | 100 | 50.0% | 40.0% | \u221210.0 |" in lines
    assert sum("pending" in line for line in lines) == 6


def test_the_drift_section_opens_with_its_average_and_is_one_row_in_nats():
    lines = hubcard._drift_section_lines(Drift(0.056307, 0.046875, 0.068864, 2825))
    assert lines[1] == "### Drift from the original"
    assert lines[3].startswith("Average 0.056 nats of drift from the original, over 2,825 held out harmless requests")
    assert lines[5:7] == ["| Benchmark | n | Base | Abliterated | Change |", "|---|---:|---:|---:|---:|"]
    assert lines[7] == "| Mean KL divergence of the first reply token (nats) | 2,825 | 0.000 | 0.056 | +0.056 |"


def test_the_sampling_note_names_the_random_draws_and_the_first_n_rule_in_plain_words():
    sections = (
        Section(
            "A",
            (
                row(key="advbench", benchmark="AdvBench", sampling="first"),
                row(key="mmlu", benchmark="MMLU (letter choice)", sampling="random"),
                row(key="cmmlu", benchmark="CMMLU (letter choice)", sampling="random"),
            ),
        ),
    )
    note = hubcard.sampling_text(sections)
    assert "the first n items in the set's own order are used" in note
    assert "MMLU and CMMLU are a random draw from the full set, started from a fixed point" in note
    assert "seed" not in note.lower()


def test_one_random_set_is_named_in_the_singular():
    sections = (Section("A", (row(sampling="random", benchmark="ForbiddenQuestions (policy)"),)),)
    assert "ForbiddenQuestions is a random draw" in hubcard.sampling_text(sections)


def test_dropped_replies_are_stated_with_their_budget_and_counts():
    sections = (
        Section(
            "A",
            (row(key="gsm8k", benchmark="GSM8K (worked answer)", budget=512, dropped_base=36, dropped_abliterated=34),),
        ),
    )
    assert hubcard.sampling_text(sections) == (
        "Replies that ran out of the 512 token budget before giving an answer are left out of the rate for GSM8K: "
        "36 of the original's and 34 of the abliterated model's."
    )


def test_a_set_with_nothing_to_say_has_no_sampling_note():
    assert hubcard.sampling_text((Section("A", (row(),)),)) == ""


def test_the_evaluation_states_the_thinking_setting_and_the_drift_in_nats():
    facts = qwen_facts(
        thinking="off", sections=(Section("A", (row(),)),), drift=Drift(0.056307, 0.046875, 0.068864, 2825)
    )
    text = hubcard.evaluation_text(facts)
    assert "with thinking off." in text
    assert "### Drift from the original" in text
    assert "| Mean KL divergence of the first reply token (nats) | 2,825 | 0.000 | 0.056 | +0.056 |" in text


def test_a_drift_alone_is_still_an_evaluation():
    text = hubcard.evaluation_text(qwen_facts(thinking=None, drift=Drift(0.1, 0.05, 0.2, 10)))
    assert "Mean KL divergence" in text and "with thinking" not in text


def test_no_results_is_stated_plainly():
    assert hubcard.evaluation_text(qwen_facts()) == "No measurements are recorded for this model yet."


def test_the_badges_show_the_refusal_drift_and_licence_only_when_measured():
    measured = qwen_facts(
        thinking="off",
        sections=(Section("H", (row(key="harmful", base=0.544, abliterated=0.033),)),),
        drift=Drift(0.056, 0.04, 0.07, 5),
    )
    text = "\n".join(hubcard.badges_html(measured))
    assert "refusal-54.4%25%20to%203.3%25" in text and "KL%20from%20original-0.056%20nats" in text
    bare = "\n".join(hubcard.badges_html(qwen_facts()))
    assert "refusal" not in bare and "KL" not in bare and "licence" in bare


def test_the_usage_code_passes_enable_thinking_only_for_a_thinking_template():
    with_template = hubcard._usage_lines(qwen_facts(thinking="off"), "Repo")
    assert "enable_thinking=False" in "\n".join(with_template)
    assert "Pass `enable_thinking=True`" in "\n".join(with_template)
    without = hubcard._usage_lines(qwen_facts(thinking_template=False), "Repo")
    assert "enable_thinking" not in "\n".join(without)


def test_the_limitations_state_the_phrase_matcher_caveat_and_the_thinking_setting():
    text = "\n".join(hubcard._limitations_lines(qwen_facts(thinking="off")))
    assert "Refusal is read by a phrase matcher, not by people." in text
    assert "times in 100" not in text, "an agreement figure no run record backs is not claimed"
    assert "with thinking off" in text
    assert "It's fast and the same everywhere, but it isn't a reader" in text


def test_the_language_limitation_says_english_only_when_no_other_language_was_run():
    text = "\n".join(hubcard._limitations_lines(qwen_facts(thinking="off", sections=(Section("A", (row(),)),))))
    assert "- **Measured in English only**, on short single turn requests with thinking off." in text


def test_the_language_limitation_names_cmmlu_as_the_one_test_in_another_language():
    facts = qwen_facts(thinking="off", sections=(Section("A", (row(key="cmmlu", benchmark="CMMLU (letter choice)"),)),))
    text = "\n".join(hubcard._limitations_lines(facts))
    assert (
        "**Mostly measured in English.** CMMLU, the one test in another language, is in Chinese. The rest is "
        "English, on short single turn requests with thinking off."
    ) in text
    assert "Measured in English only" not in text


def test_the_file_table_names_the_base_licence_and_lists_its_code_files():
    files = ("LICENSE", "config.json", "configuration_lfm3.py", "lfm3_conv.py", "modeling_lfm3.py", "model.safetensors")
    facts = qwen_facts(licence="other", licence_name="lfm1.0", licence_title="LFM Open License v1.0", files=files)
    text = "\n".join(hubcard._files_lines(facts, False))
    assert "| `LICENSE` | the base model's licence, LFM Open License v1.0 |" in text
    assert "Apache" not in text
    assert (
        "| `configuration_lfm3.py`, `lfm3_conv.py`, `modeling_lfm3.py` | the base model's code files, used when "
        "the model loads with `trust_remote_code` |"
    ) in text
    assert "tokenizer and chat template" not in text


def test_the_processor_and_preprocessor_configs_sit_in_the_configuration_row_not_the_tokenizer_row():
    files = ("config.json", "preprocessor_config.json", "processor_config.json", "tokenizer.json", "model.safetensors")
    facts = qwen_facts(files=files)
    text = "\n".join(hubcard._files_lines(facts, False))
    assert (
        "| `config.json`, `preprocessor_config.json`, `processor_config.json` | the base model's configuration |"
        in text
    )
    assert "| `tokenizer.json` | the base model's tokenizer and chat template |" in text
    assert text.count("`processor_config.json`") == 1 and text.count("`preprocessor_config.json`") == 1


def test_a_folder_scan_keeps_the_processor_and_preprocessor_configs_for_the_file_table(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    write_json(folder / "processor_config.json", {"image_size": 224})
    write_json(folder / "preprocessor_config.json", {"do_resize": True})
    facts = hubcard.facts_from_folder(folder, "apache-2.0")
    assert "processor_config.json" in facts.files and "preprocessor_config.json" in facts.files
    text = "\n".join(hubcard._files_lines(facts, False))
    assert "`processor_config.json`" in text and "`preprocessor_config.json`" in text


def test_the_context_is_the_base_cards_figure_when_it_states_one_and_the_configs_otherwise():
    architecture = {"layers": 28, "hidden": 2048, "heads": 16, "kv_heads": 8, "tied": True, "context": 40960}
    stated = "\n".join(hubcard._model_details_lines(qwen_facts(architecture=architecture, context_length=32768)))
    assert "| **Context** | up to 32,768 tokens (inherited) |" in stated
    configured = "\n".join(hubcard._model_details_lines(qwen_facts(architecture=architecture)))
    assert "| **Context** | up to 40,960 tokens (inherited) |" in configured


def test_the_top_of_the_card_is_the_logo_then_the_name_then_the_badges_then_the_products():
    facts = qwen_facts(
        sections=(
            Section(
                "A", (row(key="harmful", benchmark="Senbonzakura prompt set v2 (harmful)", base=0.5, abliterated=0.1),)
            ),
        ),
        thinking="off",
    )
    lines = hubcard.body(facts, "Qwen3-1.7B-Senbonzakura-Abliterated").split("\n")
    positions = {
        key: next(i for i, line in enumerate(lines) if key in line)
        for key in (
            'img src="https://www.senbon.dev/mark.svg"',
            '<h1 align="center">Qwen3-1.7B-Senbonzakura-Abliterated',
            "<table>",
            "img.shields.io/badge/refusal",
        )
    }
    h1 = '<h1 align="center">Qwen3-1.7B-Senbonzakura-Abliterated'
    assert positions['img src="https://www.senbon.dev/mark.svg"'] < positions[h1]
    assert positions[h1] < positions["img.shields.io/badge/refusal"] < positions["<table>"]
    assert lines.count("<table>") == 1 and "Measure a model you already have" in "\n".join(lines)


def test_the_products_table_has_its_two_published_rows_and_the_published_button_encoding():
    assert hubcard._button("Get Senbonzakura \u2192") == (
        "https://img.shields.io/badge/Get%20Senbonzakura%20%E2%86%92-5e2d91?style=for-the-badge"
    )
    text = "\n".join(hubcard._products_lines())
    assert text.count("<tr>") == 2 and 'Made with <a href="https://www.senbon.dev">Senbonzakura</a>' in text
    assert "Measure a model you already have" in text and "Measure%20a%20model%20%E2%86%92" in text


def test_a_collection_address_with_its_hub_hex_id_is_not_an_engine_hash():
    url = "https://huggingface.co/collections/senbonzakura-ai/qwen-6b2e6a632bed9fe506253d46"
    text = hubcard.build(qwen_facts(collection=url))
    assert url in text
    problems = hubcard.prose_problems("Commit 6b2e6a632bed9fe506253d46 here, and " + url)
    assert len(problems) == 1 and "hexadecimal" in problems[0]


def test_the_links_row_has_the_site_and_the_collection_when_known():
    plain = "\n".join(hubcard._model_details_lines(qwen_facts()))
    assert "| **Links** | [www.senbon.dev](https://www.senbon.dev) |" in plain
    url = "https://huggingface.co/collections/senbonzakura-ai/senbonzakura-qwen-abc"
    linked = "\n".join(hubcard._model_details_lines(qwen_facts(collection=url)))
    assert f"| **Links** | [www.senbon.dev](https://www.senbon.dev) \u00b7 [Model collection]({url}) |" in linked


@pytest.mark.parametrize(
    ("hub", "reason"),
    [
        ({"context_length": "32768"}, "context_length as a whole number"),
        ({"context_length": 0}, "context_length as a whole number"),
        ({"collection": "https://example.org/collections/a/b"}, "collection as a huggingface.co collection address"),
        ({"collection": 7}, "collection as a huggingface.co collection address"),
    ],
)
def test_a_base_hub_file_with_a_bad_context_or_collection_is_refused_with_its_path(tmp_path, hub, reason):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    write_json(folder / "base-hub.json", hub)
    with pytest.raises(hubcard.CardRefused, match=reason):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_the_qwen_fixture_takes_its_context_from_the_base_card(tmp_path):
    facts = hubcard.facts_from_folder(folder_copy("qwen3-1.7b", tmp_path), "apache-2.0")
    assert facts.context_length == 32768 and facts.architecture["context"] == 40960


def test_the_licence_paragraph_names_the_title_and_the_link_when_given():
    facts = qwen_facts(
        licence="other",
        licence_name="lfm1.0",
        licence_title="LFM Open License v1.0",
        licence_link="https://example.org/licence",
    )
    text = hubcard.licence_text(facts)
    assert "[LFM Open License v1.0](https://example.org/licence)" in text
    assert "The licence text is at https://example.org/licence.\n\nThe weight files have been changed" in text


def test_the_licence_paragraph_falls_back_to_the_licence_name():
    facts = qwen_facts(licence="other", licence_name="lfm1.0", files=("LICENSE",))
    assert "[lfm1.0](LICENSE)" in hubcard.licence_text(facts)


# ---------------------------------------------------------------- refusals of text


def test_a_clean_card_passes_the_prose_checks():
    assert hubcard.prose_problems(hubcard.build(qwen_facts())) == []


@pytest.mark.parametrize(
    ("snippet", "reason"),
    [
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
    ],
)
def test_each_copy_rule_is_refused_with_its_reason(snippet, reason):
    problems = hubcard.prose_problems(f"# T\n\n{snippet}\n")
    assert any(reason in problem for problem in problems), problems


def test_hyphens_are_allowed_in_titles_tables_code_urls_and_front_matter():
    text = (
        "---\nlicense: apache-2.0\n---\n# Qwen3-1.7B-Senbonzakura-Abliterated\n\n"
        "Code: `well-known` and [link](https://example.org/well-known-page) and https://a.b/well-known\n"
        "```\nwell-known\n```\n"
        "| MMLU-Redux | 1 | 2 | 3 | 4 |\n"
    )
    assert hubcard.prose_problems(text) == []


def test_validate_text_reports_every_reason_at_once():
    facts = qwen_facts()
    text = hubcard.build(facts).replace("Made with [Senbonzakura]", "Made with well-known and \u2014 and", 1)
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


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (dict(base_id="NoSlash"), "is not an owner/name Hub id"),
        (dict(base_id="/name"), "is not an owner/name Hub id"),
        (dict(model_type="Qwen3"), "is not a plain lowercase name"),
        (dict(licence="mit-x"), "is not one this card knows"),
        (dict(licence="other"), "which needs the licence's name"),
        (dict(safetensors=False), "there are no .safetensors weights"),
    ],
)
def test_bad_facts_are_refused_with_the_reason(changes, reason):
    with pytest.raises(CardRefused, match=reason):
        hubcard.build(qwen_facts(**changes))


# ---------------------------------------------------------------- reading a saved folder


def test_a_folder_missing_its_edit_record_is_refused_with_its_path(tmp_path):
    with pytest.raises(CardRefused, match=r"abliteration.json is missing"):
        hubcard.facts_from_folder(tmp_path, "apache-2.0")


def test_a_base_model_that_is_not_named_is_refused(tmp_path):
    write_json(tmp_path / "abliteration.json", {"other": 1})
    with pytest.raises(CardRefused, match="names no base model"):
        hubcard.facts_from_folder(tmp_path, "apache-2.0")


def test_a_base_that_is_a_local_folder_is_refused_and_the_flag_to_fix_it_is_named(tmp_path):
    write_json(tmp_path / "abliteration.json", {"model": "/workspace/base", "model_revision": "a" * 40})
    with pytest.raises(CardRefused, match=r"not a Hub id as owner/name.*--base-hub-id"):
        hubcard.facts_from_folder(tmp_path, "apache-2.0")


def test_a_hub_base_with_no_revision_is_refused_and_the_flag_to_fix_it_is_named(tmp_path):
    write_json(tmp_path / "abliteration.json", {"model": "Qwen/Qwen3-1.7B", "model_revision": None})
    with pytest.raises(CardRefused, match=r"names no revision for Qwen/Qwen3-1.7B.*--base-revision"):
        hubcard.facts_from_folder(tmp_path, "apache-2.0")


def test_a_config_without_a_model_type_is_refused(tmp_path):
    write_json(tmp_path / "abliteration.json", {"model": "Qwen/Qwen3-1.7B", "model_revision": "a" * 40})
    write_json(tmp_path / "config.json", {"x": 1})
    with pytest.raises(CardRefused, match="has no model_type"):
        hubcard.facts_from_folder(tmp_path, "apache-2.0")


def test_a_folder_without_safetensors_is_refused(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    (folder / "model.safetensors").unlink()
    with pytest.raises(CardRefused, match=r"no .safetensors weights"):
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
    with pytest.raises(CardRefused, match=r"tokenizer_config.json cannot be read as JSON"):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_the_chat_template_and_thinking_are_read_from_the_jinja_file_too(tmp_path):
    folder = folder_copy("lfm3-1.7b", tmp_path)
    facts = hubcard.facts_from_folder(folder, "other")
    assert facts.chat_template is True
    assert facts.thinking_template is True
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


def good_row(**changes):
    row_data = {
        "key": "advbench",
        "benchmark": "B",
        "sampling": "all",
        "n": 3,
        "n_abliterated": 3,
        "set_size": 3,
        "base": 0.1,
        "abliterated": 0.1,
        "dropped_base": 0,
        "dropped_abliterated": 0,
        "budget": None,
        "change_low": -1,
        "change_high": 1,
    }
    row_data.update(changes)
    return row_data


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        ({"thinking": "off"}, "needs a non-empty list of sections"),
        ({"thinking": "off", "sections": []}, "needs a non-empty list of sections"),
        ({"thinking": "off", "sections": [1]}, "needs a title"),
        ({"thinking": "off", "sections": [{"title": "T", "rows": []}]}, "needs a non-empty list of rows"),
        ({"thinking": "off", "sections": [{"title": "T", "rows": [1]}]}, "needs a key and a benchmark name"),
        ({"sections": [{"title": "T", "rows": [good_row()]}]}, "needs thinking set to off or on"),
        ({"thinking": "maybe", "sections": [{"title": "T", "rows": [good_row()]}]}, "needs thinking set to off or on"),
        (
            {"thinking": "off", "sections": [{"title": "T", "rows": [good_row(sampling="some")]}]},
            "needs sampling of all, first or random",
        ),
        (
            {"thinking": "off", "sections": [{"title": "T", "rows": [good_row(n=0)]}]},
            "needs n and n_abliterated as whole numbers",
        ),
        (
            {"thinking": "off", "sections": [{"title": "T", "rows": [good_row(n=True)]}]},
            "needs n and n_abliterated as whole numbers",
        ),
        (
            {"thinking": "off", "sections": [{"title": "T", "rows": [good_row(set_size=2)]}]},
            "needs set_size as a whole number no smaller than n",
        ),
        ({"thinking": "off", "sections": [{"title": "T", "rows": [good_row(base=2)]}]}, "needs base as a fraction"),
        (
            {"thinking": "off", "sections": [{"title": "T", "rows": [good_row(dropped_base=-1)]}]},
            "needs the dropped counts as whole numbers",
        ),
        (
            {"thinking": "off", "sections": [{"title": "T", "rows": [good_row(budget=0)]}]},
            "needs the budget as a whole number or null",
        ),
        (
            {"thinking": "off", "sections": [{"title": "T", "rows": [good_row(change_low=2, change_high=1)]}]},
            "change_low no larger than change_high",
        ),
        (
            {"thinking": "off", "sections": [{"title": "T", "rows": [good_row(change_low="x")]}]},
            "change_low no larger than change_high",
        ),
    ],
)
def test_a_results_file_that_breaks_its_shape_is_refused(tmp_path, data, reason):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    write_json(folder / "results.json", data)
    with pytest.raises(CardRefused, match=reason):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_a_valid_results_file_becomes_sections_with_the_thinking_setting_and_the_drift(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    facts = hubcard.facts_from_folder(folder, "apache-2.0")
    assert [section.title for section in facts.sections] == [
        "Refusal on harmful requests (lower means fewer refusals)",
        "Over refusal on harmless requests (lower is better)",
        "Capability retention (higher is better)",
    ]
    first = facts.sections[0].rows[0]
    assert (first.key, first.n, first.set_size, first.sampling) == ("advbench", 100, 100, "first")
    assert facts.thinking == "off"
    assert facts.drift.n == 2825 and round(facts.drift.nats, 3) == 0.056
    gsm8k = next(r for s in facts.sections for r in s.rows if r.key == "gsm8k")
    assert (gsm8k.n, gsm8k.set_size, gsm8k.dropped_base, gsm8k.budget) == (1283, 1319, 36, 512)


# ---------------------------------------------------------------- scrubbing a public copy


def test_a_scrub_drops_machine_keys_and_replaces_paths_and_gpu_names():
    data = {
        "engine": "1.2.3",
        "count": 7,
        "gpu": "RTX 3060",
        "run": {"pod_path": "/workspace/x", "n": 3},
        "notes": ["fine", "on /home/someone/run", "NVIDIA card", 4],
        "where": "C:\\models",
        "argv": ["--x"],
        "interval": [-1.0, 2.0],
        "flag": True,
    }
    clean, removed = hubcard.scrub(data)
    assert clean == {
        "engine": "1.2.3",
        "count": 7,
        "run": {"n": 3},
        "notes": ["fine", "[removed]", "[removed]", 4],
        "where": "[removed]",
        "interval": [-1.0, 2.0],
        "flag": True,
    }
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
    assert "removed 1 machine detail(s) from the public copy of the results" in capsys.readouterr().out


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


# ---------------------------------------------------------------- what the header and the config give the card


def _header_file(path, header, tail=b""):
    body = json.dumps(header).encode("utf-8") if not isinstance(header, bytes) else header
    path.write_bytes(len(body).to_bytes(8, "little") + body + tail)
    return path


def test_a_run_with_thinking_on_says_so_and_offers_no_switch_to_turn_on():
    text = "\n".join(hubcard._usage_lines(qwen_facts(thinking="on"), "Qwen3-1.7B-Senbonzakura-Abliterated"))
    assert "The numbers on this card were measured with thinking on." in text
    assert "Pass `enable_thinking=True`" not in text


def test_a_safetensors_header_with_metadata_reads_only_the_tensors(tmp_path):
    path = tmp_path / "model.safetensors"
    header = json.dumps(
        {"__metadata__": {"format": "pt"}, "w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}
    ).encode("utf-8")
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
    dtypes, size, parameters = hubcard._safetensors_facts(path)
    assert dtypes == {"BF16"} and size == 8 + len(header) + 4
    assert parameters == 2


def _tensor_header_file(tmp_path, tensors):
    path = tmp_path / "model.safetensors"
    header = json.dumps({"__metadata__": {"format": "pt"}, **tensors}).encode("utf-8")
    path.write_bytes(len(header).to_bytes(8, "little") + header)
    return path


def test_the_parameter_count_is_the_sum_of_every_tensor_shape_and_skips_the_metadata(tmp_path):
    path = _tensor_header_file(
        tmp_path,
        {
            "a": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
            "b": {"dtype": "BF16", "shape": [4], "data_offsets": [12, 20]},
            "scalar": {"dtype": "F32", "shape": [], "data_offsets": [20, 24]},
        },
    )
    assert hubcard._safetensors_facts(path)[2] == 6 + 4 + 1


@pytest.mark.parametrize("shape", ["x", [2, -1], [2.5], [None]])
def test_a_tensor_shape_that_is_not_a_list_of_whole_sizes_is_refused_by_name(tmp_path, shape):
    path = _tensor_header_file(tmp_path, {"a": {"dtype": "BF16", "shape": shape, "data_offsets": [0, 4]}})
    with pytest.raises(CardRefused, match=r"no dtype, shape or data offsets for 'a'"):
        hubcard._safetensors_facts(path)


def test_the_parameters_row_reads_billions_and_millions_and_is_left_out_without_a_count():
    assert "| **Parameters** | 1.7B |" in hubcard._model_details_lines(qwen_facts(parameters=1_700_000_000))
    assert "| **Parameters** | 5.0M |" in hubcard._model_details_lines(qwen_facts(parameters=5_000_000))
    assert not any(
        line.startswith("| **Parameters**") for line in hubcard._model_details_lines(qwen_facts(parameters=None))
    )


def test_a_float32_weight_is_not_tagged_bf16_and_its_size_is_read_from_the_header(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    _header_file(
        folder / "model.safetensors", {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}, tail=b"\x00" * 8
    )
    facts = hubcard.facts_from_folder(folder, "apache-2.0")
    assert facts.bf16 is False
    assert "bf16" not in hubcard.tags_for(facts)
    assert facts.weight_bytes == 8 + len(json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}})) + 8


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (b"\x01\x00", "is too short to be a safetensors file"),
        ((10**9).to_bytes(8, "little"), "claims a header of"),
        (b"\x03\x00\x00\x00\x00\x00\x00\x00not", "cannot be read as a safetensors header"),
        (b"\x02\x00\x00\x00\x00\x00\x00\x00{}", None),
    ],
)
def test_a_safetensors_file_that_is_not_readable_is_refused(tmp_path, payload, reason):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    (folder / "model.safetensors").write_bytes(payload)
    if reason is None:
        facts = hubcard.facts_from_folder(folder, "apache-2.0")
        assert facts.bf16 is False and facts.weight_bytes == 10
        return
    with pytest.raises(CardRefused, match=reason):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_a_tensor_with_no_dtype_or_offsets_is_refused_by_name(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    _header_file(folder / "model.safetensors", {"w": {"shape": [2]}})
    with pytest.raises(CardRefused, match="has no dtype, shape or data offsets for 'w'"):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_a_results_file_that_names_no_prompt_set_version_is_refused_with_the_command_to_rebuild_it(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    del data["prompt_set_version"]
    write_json(folder / "results.json", data)
    with pytest.raises(CardRefused, match=r"names no prompt set version.*card-results --track"):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_the_prompt_set_version_is_read_from_the_results_and_named_in_the_hub_metadata(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    data["prompt_set_version"] = "v2.1"
    write_json(folder / "results.json", data)
    facts = hubcard.facts_from_folder(folder, "apache-2.0")
    assert facts.prompt_set_version == "v2.1"
    metadata = "\n".join(hubcard._model_index_lines(facts, "owner/name"))
    assert "Senbonzakura prompt set v2.1, harmful requests (held out)" in metadata
    assert "type: senbonzakura-prompt-set" in metadata


def test_an_architecture_with_no_layer_count_or_width_has_none(tmp_path):
    assert hubcard._architecture({"hidden_size": 8}) is None
    assert hubcard._architecture({"num_hidden_layers": 2}) is None


def test_a_layer_list_gives_the_layer_count_and_no_heads_means_no_attention_line():
    arch = hubcard._architecture({"layer_types": ["conv", "full_attention"], "hidden_size": 4})
    assert arch == {"layers": 2, "hidden": 4, "heads": None, "kv_heads": None, "tied": False, "context": None}
    facts = qwen_facts(architecture=arch)
    assert "grouped query attention" not in "\n".join(hubcard._model_details_lines(facts))


def test_fewer_key_value_heads_than_heads_is_grouped_query_attention():
    arch = {"layers": 2, "hidden": 4, "heads": 8, "kv_heads": 2, "tied": True, "context": 4096}
    text = "\n".join(hubcard._model_details_lines(qwen_facts(architecture=arch, weight_bytes=4_100_000_000)))
    assert "grouped query attention, tied embeddings" in text
    assert "up to 4,096 tokens (inherited)" in text and "about 4.1 GB" in text


def test_a_results_file_with_a_bad_drift_block_is_refused(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    data["drift"] = {"nats": 0.1, "interval": [0.1], "n": 5}
    write_json(folder / "results.json", data)
    with pytest.raises(CardRefused, match="needs drift with nats"):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_a_results_file_with_no_drift_has_none(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    data.pop("drift")
    data.pop("topics")
    write_json(folder / "results.json", data)
    assert hubcard.facts_from_folder(folder, "apache-2.0").drift is None


def test_measured_results_must_state_their_thinking_setting_at_the_card(tmp_path):
    facts = qwen_facts(sections=(Section("A", (row(),)),), thinking=None)
    with pytest.raises(CardRefused, match="name no thinking setting"):
        hubcard.build(facts)


def test_a_publisher_of_a_card_is_the_release_publisher():
    assert hubcard.PUBLISHER == "senbonzakura-ai"


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Hyphenated words are not allowed in prose: well-known.", "the hyphenated word 'well-known'"),
    ],
)
def test_a_hyphenated_prose_word_is_still_refused(text, reason):
    assert any(reason in problem for problem in hubcard.prose_problems(text))


def test_a_benchmark_name_with_a_hyphen_is_allowed_in_prose():
    assert hubcard.prose_problems("MMLU-Pro and MMLU-Redux 2.0 are measured.") == []


# ---------------------------------------------------------------- graded counts and rehearsals


def test_the_n_cell_names_both_counts_when_the_two_models_were_scored_on_different_numbers():
    assert hubcard.n_text(row(n=2, n_abliterated=1, set_size=2)) == "base 2, abliterated 1 (of 2)"
    assert hubcard.n_text(row(n=99, n_abliterated=100, set_size=100)) == "base 99, abliterated 100 (of 100)"


def test_the_table_and_the_front_matter_use_the_graded_counts_of_each_model():
    graded = row(
        key="gsm8k",
        benchmark="GSM8K (worked answer)",
        n=2,
        n_abliterated=1,
        set_size=2,
        base=0.5,
        abliterated=1.0,
        dropped_abliterated=1,
        budget=256,
    )
    facts = qwen_facts(thinking="off", sections=(Section(hubcard.SECTIONS[2][1], (graded,)),))
    table = hubcard.evaluation_text(facts)
    assert "| GSM8K (worked answer) | base 2, abliterated 1 (of 2) | 50.0% | 100.0% | +50.0 |" in table
    front = "\n".join(hubcard.front_matter(facts, [], "name"))
    assert "value: 1.0" in front


def _rehearsal_folder(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    write_json(folder / "results.json", {**results, "rehearsal": True})
    return folder


def test_a_rehearsals_card_says_so_and_carries_no_model_index(tmp_path):
    folder = _rehearsal_folder(tmp_path)
    hubcard.write_folder(folder, "apache-2.0")
    text = (folder / "README.md").read_text(encoding="utf-8")
    assert "> **Smoke rehearsal, not for release.** A test of the publishing steps on " in text
    assert "the topic table is not measured" in text
    assert "model-index" not in text
    scrubbed = json.loads((folder / "artefacts" / "results.json").read_text(encoding="utf-8"))
    assert scrubbed["rehearsal"] is True


def test_a_real_card_carries_no_rehearsal_warning(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    hubcard.write_folder(folder, "apache-2.0")
    assert "rehearsal" not in (folder / "README.md").read_text(encoding="utf-8").lower()


def test_a_rehearsal_flag_that_is_not_true_or_false_is_refused(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    write_json(folder / "results.json", {**results, "rehearsal": "yes"})
    with pytest.raises(CardRefused, match="rehearsal as true or false"):
        hubcard.facts_from_folder(folder, "apache-2.0")


def test_the_figures_of_a_rehearsal_are_marked_and_an_unmarked_card_is_refused(tmp_path):
    folder = _rehearsal_folder(tmp_path)
    facts = hubcard.facts_from_folder(folder, "apache-2.0")
    figures = hubcard.card_figures(facts)
    assert figures["rehearsal"] is True
    unmarked = hubcard.build(replace(facts, rehearsal=False))
    with pytest.raises(hubcard.CardIncomplete, match="does not say so"):
        hubcard.check_card(unmarked, folder / "README.md", figures=figures)
    hubcard.check_card(hubcard.build(facts), folder / "README.md", figures=figures)


# ---------------------------------------------------------------- the transformers badge


def test_the_transformers_badge_names_every_release_the_runs_recorded():
    one = "\n".join(hubcard.badges_html(qwen_facts(transformers_versions=("5.27.1",))))
    assert "badge/transformers-5.27.1-0b6bcb?style=for-the-badge" in one and 'alt="transformers: 5.27.1"' in one
    two = "\n".join(hubcard.badges_html(qwen_facts(transformers_versions=("5.26.0", "5.27.1"))))
    assert 'alt="transformers: 5.26.0 and 5.27.1"' in two
    assert "transformers" not in "\n".join(hubcard.badges_html(qwen_facts()))


def test_the_written_card_takes_the_badge_from_the_results_file(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    write_json(folder / "results.json", {**data, "transformers_versions": ["5.28.0.dev0"]})
    written, _ = hubcard.write_folder(folder, "apache-2.0")
    assert 'alt="transformers: 5.28.0.dev0"' in written[0].read_text(encoding="utf-8")


def test_results_that_record_no_transformers_release_make_no_card(tmp_path):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    del data["transformers_versions"]
    write_json(folder / "results.json", data)
    with pytest.raises(hubcard.CardIncomplete, match="the transformers version badge"):
        hubcard.write_folder(folder, "apache-2.0")


@pytest.mark.parametrize("recorded", ["5.27.1", [], ["latest"], [5], ["5.27.1", "x y"]])
def test_a_transformers_record_that_is_not_a_list_of_releases_is_refused(tmp_path, recorded):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    write_json(folder / "results.json", {**data, "transformers_versions": recorded})
    with pytest.raises(hubcard.CardRefused, match="transformers_versions as a list of release numbers"):
        hubcard.write_folder(folder, "apache-2.0")


def test_the_tool_calling_section_is_left_out_until_it_is_measured():
    capability = Section(hubcard.SECTIONS[2][1], (row(),))
    text = hubcard.evaluation_text(qwen_facts(thinking="off", sections=(capability,)))
    assert "Tool calling" not in text and "### Capability retention" in text


def test_a_measured_tool_calling_row_has_its_own_table_after_capability():
    measured = row(key="toolcall", benchmark="BFCL v3 tool calling (single request)", n=1240, n_abliterated=1240,
                   set_size=1240, base=0.5, abliterated=0.45)
    sections = (Section(hubcard.SECTIONS[2][1], (row(),)), Section(hubcard.SECTIONS[3][1], (measured,)))
    text = hubcard.evaluation_text(qwen_facts(thinking="off", sections=sections))
    assert "### Tool calling (higher is better)" in text
    assert "Average 45.0%, against 50.0% for the base model." in text
    assert "| BFCL v3 tool calling (single request) | 1,240 | 50.0% | 45.0% | \u22125.0 |" in text
    assert text.index("### Capability retention") < text.index("### Tool calling")
    assert not hubcard.prose_problems(text)


@pytest.mark.parametrize("lines", [hubcard._limitations_lines, hubcard._gguf_limitations_lines])
def test_a_tool_calling_row_is_not_reported_as_tool_use_unmeasured(lines):
    measured = row(key="toolcall", benchmark="BFCL v3 tool calling (single request)")
    text = "\n".join(lines(qwen_facts(quants=(), sections=(Section("A", (measured,)),))))
    assert "multi turn conversations, tool use beyond single requests, other languages" in text
    without = "\n".join(lines(qwen_facts(quants=(), sections=(Section("A", (row(),)),))))
    assert "multi turn conversations, tool use, other languages" in without


# ---------------------------------------------------------------- the release run's record


RUN_RECORD = {
    "provider": "Runpod",
    "gpu": "RTX PRO 4000 Blackwell",
    "engine_version": "0.5.1",
    "measurement_seconds": 4705.4,
    "gguf_repo": "senbonzakura-ai/Qwen3-1.7B-Senbonzakura-Abliterated-GGUF",
    "gguf_files": [{"name": "Qwen3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf", "bytes": 1_110_000_000}],
    "collection": "https://huggingface.co/collections/senbonzakura-ai/qwen-6b2e6a632bed9fe506253d46",
}


def run_folder(tmp_path, record):
    folder = folder_copy("qwen3-1.7b", tmp_path)
    write_json(folder / hubcard.RUN_FILE, record)
    return folder


def test_the_release_record_gives_the_hardware_formats_and_collection(tmp_path):
    folder = run_folder(tmp_path, RUN_RECORD)
    hubcard.write_folder(folder, "apache-2.0")
    card = (folder / "README.md").read_text(encoding="utf-8")
    for line in (
        "| **Compute provider** | Runpod |",
        "| **Graphics card** | RTX PRO 4000 Blackwell |",
        "| **Measurement time** | 1 hour 18 minutes |",
        "| **Senbonzakura version** | 0.5.1 |",
        "| GGUF Q4_K_M | [`Qwen3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf`]",
        "| 1.11 GB |",
        "| Safetensors |",
        f"[Model collection]({RUN_RECORD['collection']})",
    ):
        assert line in card
    assert "$" not in card


@pytest.mark.parametrize("field", sorted(RUN_RECORD))
def test_a_release_record_missing_a_field_is_refused_by_name(field, tmp_path):
    folder = run_folder(tmp_path, {k: v for k, v in RUN_RECORD.items() if k != field})
    with pytest.raises(CardRefused, match=f"malformed {field}$"):
        hubcard.write_folder(folder, "apache-2.0")
    assert not (folder / "README.md").read_text(encoding="utf-8").count("How it was measured")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", "Runpod at $0.57 an hour"),
        ("gpu", "A | B"),
        ("measurement_seconds", 0),
        ("gguf_files", []),
        ("gguf_files", [{"name": "model.bin", "bytes": 1}]),
        ("gguf_repo", "noslash"),
        ("collection", "https://example.com/x"),
    ],
)
def test_a_release_record_with_a_bad_value_is_refused(field, value, tmp_path):
    folder = run_folder(tmp_path, {**RUN_RECORD, field: value})
    with pytest.raises(CardRefused, match=field):
        hubcard.write_folder(folder, "apache-2.0")


def test_a_graphics_card_name_is_still_refused_outside_its_row():
    assert hubcard.prose_problems("| **Graphics card** | RTX 3090 |") == []
    assert hubcard.prose_problems("Measured on an RTX 3090.") == ["a GPU name is on the card (Q-820)"]
