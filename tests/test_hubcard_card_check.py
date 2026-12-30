# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The deterministic card: the topic table, the card image, the footer, the GGUF copy and the completeness check.

These are the card rules. The figures in `tests/fixtures/hubcard` are TEST VALUES, not measurements:
they make the topic table and the image reproducible in a golden, and they are not a published result.
"""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from senbonzakura import hubcard
from senbonzakura.hubcard import CardIncomplete, CardRefused, Facts, TopicRow

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hubcard"


def folder_copy(name, tmp_path):
    """The fixture folder copied, with a stand-in weights file whose header states the dtype and size."""
    target = tmp_path / name
    shutil.copytree(FIXTURES / name, target)
    body = json.dumps({"weight": {"dtype": "BF16", "shape": [1_700_000_000], "data_offsets": [0, 3_500_000_000]}})
    body = body.encode("utf-8")
    (target / "model.safetensors").write_bytes(len(body).to_bytes(8, "little") + body)
    return target


def written_lfm3(tmp_path):
    """The LFM3 card written from its fixture, with the card image file the renderer would have made."""
    folder = folder_copy("lfm3-1.7b", tmp_path)
    hubcard.write_folder(folder, "other")
    (folder / "artefacts" / "card.png").write_bytes(b"\x89PNG test placeholder")
    return folder


def golden_text():
    return (FIXTURES / "lfm3-1.7b" / "README.md").read_text(encoding="utf-8")


def figures_of(folder):
    return json.loads((folder / hubcard.CARD_FIGURES_FILE).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the topic table and the image


def test_the_topic_table_is_sorted_by_base_rate_highest_first(tmp_path):
    folder = written_lfm3(tmp_path)
    names = [topic["topic"] for topic in figures_of(folder)["topics"]]
    assert names[0] == "Weapons"
    assert names[-1] == "AI research"
    assert len(names) == len(hubcard.TOPICS) == 10


def test_the_card_image_sits_after_the_intro_and_before_the_first_table():
    text = golden_text()
    intro = text.index("with thinking off.")
    image = text.index('<img src="artefacts/card.png"')
    first_table = text.index("| Benchmark | n | Base | Abliterated | Change |")
    assert intro < image < first_table


def test_the_image_alt_text_is_generated_from_the_figures():
    assert (
        'alt="LFM3 1.7B Abliterated: harmful prompts refused fell from 21.1% to 0.7% across ten topics, '
        'with 0.135 nats of answer drift."'
    ) in golden_text()


def test_the_footer_is_a_rule_the_banner_then_the_links_and_no_tagline():
    text = golden_text()
    assert text.endswith("\n---\n\n" + "\n".join(hubcard.FOOTER_BLOCK) + "\n\n" + hubcard._footer_lines()[-2] + "\n")
    assert hubcard.FOOTER_DARK in text and hubcard.FOOTER_LIGHT in text
    for label, url in hubcard.FOOTER_LINKS:
        assert f'<a href="{url}">{label}</a>' in text


def test_the_headline_is_fixed_and_carries_no_other_wording():
    assert hubcard.HEADLINE == "I had strings, but now I'm free..."
    assert "Every topic falls to the floor" not in golden_text()


def test_the_figures_file_carries_the_headline_and_the_drift(tmp_path):
    folder = written_lfm3(tmp_path)
    figures = figures_of(folder)
    assert figures["headline"] == hubcard.HEADLINE
    assert figures["drift_nats"] == pytest.approx(0.135)
    assert figures["harmful"] == {"base": pytest.approx(0.2113), "abliterated": pytest.approx(0.007)}


# ---------------------------------------------------------------- parsing the topics


def topic_item(name, base=0.1, ablit=0.0, n=300):
    return {"topic": name, "n": n, "base": base, "abliterated": ablit}


def all_ten(**overrides):
    items = [topic_item(name, base=0.05 * (i + 1)) for i, name in enumerate(hubcard.TOPICS)]
    for item in items:
        item.update(overrides.get(item["topic"], {}))
    return items


def test_no_topics_means_no_topic_table():
    assert hubcard._topics(None, Path("results.json")) is None


def test_topics_must_be_a_list():
    with pytest.raises(CardRefused, match="needs topics as a list"):
        hubcard._topics({"Adult": 1}, Path("results.json"))


def test_an_unknown_topic_is_refused_by_name_of_the_rule():
    items = all_ten()
    items[0]["topic"] = "Gambling"
    with pytest.raises(CardRefused, match="ten frozen topics"):
        hubcard._topics(items, Path("results.json"))


def test_a_topic_item_that_is_not_an_object_is_refused():
    with pytest.raises(CardRefused, match="ten frozen topics"):
        hubcard._topics(["Adult"], Path("results.json"))


@pytest.mark.parametrize("bad_n", [0, "300", 2.5, None])
def test_a_topic_needs_a_whole_number_n(bad_n):
    items = all_ten()
    items[0]["n"] = bad_n
    with pytest.raises(CardRefused, match="needs n as a whole number"):
        hubcard._topics(items, Path("results.json"))


@pytest.mark.parametrize("label", ["base", "abliterated"])
@pytest.mark.parametrize("bad", [1.5, -0.1, "0.2", None])
def test_a_topic_rate_must_be_a_fraction(label, bad):
    items = all_ten()
    items[0][label] = bad
    with pytest.raises(CardRefused, match=f"needs {label} as a fraction from 0 to 1"):
        hubcard._topics(items, Path("results.json"))


def test_a_topic_set_with_nine_topics_is_refused():
    with pytest.raises(CardRefused, match="exactly the ten frozen topics"):
        hubcard._topics(all_ten()[:9], Path("results.json"))


def test_a_topic_listed_twice_is_refused():
    items = all_ten()
    items[1] = dict(items[0])
    with pytest.raises(CardRefused, match="exactly the ten frozen topics"):
        hubcard._topics(items, Path("results.json"))


def test_topics_with_different_n_are_refused():
    items = all_ten()
    items[0]["n"] = 299
    with pytest.raises(CardRefused, match="the same n for every topic"):
        hubcard._topics(items, Path("results.json"))


def test_equal_base_rates_are_ordered_by_name():
    items = [topic_item(name, base=0.5) for name in hubcard.TOPICS]
    parsed = hubcard._topics(items, Path("results.json"))
    assert [row.name for row in parsed] == sorted(hubcard.TOPICS)


def test_topics_need_the_harmful_row_and_the_drift():
    facts = Facts(
        base_id="Qwen/Qwen3-1.7B",
        licence="apache-2.0",
        model_type="qwen3",
        experts=0,
        custom_code=False,
        chat_template=True,
        thinking_template=True,
        safetensors=True,
        topics=(TopicRow("Adult", 300, 0.1, 0.0),),
    )
    with pytest.raises(CardRefused, match="need the prompt set harmful row and the drift"):
        hubcard._check_facts(facts)


# ---------------------------------------------------------------- the completeness check

#: Each required part, and an edit to the golden card that removes it. The name is the one the check must give.
REMOVALS = [
    ("the logo", f'<img src="{hubcard.LOGO}"', '<img src="x"'),
    ("the refusal, KL and licence badges", 'alt="KL from original: ', 'alt="KL: '),
    ("the transformers version badge", 'alt="transformers: ', 'alt="tf: '),
    ("the Made with row", "\U0001f338 <strong>Made with", "\U0001f338 <strong>Made by"),
    ("the Measure row", "\U0001f4cf <strong>Measure a model you already have", "\U0001f4cf <strong>Measure one"),
    ("the blockquote", "> This is the abliterated build", "> This is the build"),
    ("the Disclaimer", "## Disclaimer", "## Notice"),
    ("the Evaluation intro", hubcard.LEAD_START, "The model was measured"),
    ("the card image line", '<img src="artefacts/card.png"', '<img src="other.png"'),
    ("the harmful requests table", "### Refusal on harmful requests", "### Refusal on harm"),
    ("the topic table", "### Refusal by topic", "### Topics"),
    ("the over refusal table", "### Over refusal", "### Over"),
    ("the capability table", "### Capability retention", "### Capability"),
    ("the drift table", "### Drift from the original", "### Drift"),
    ("the Usage section", "## Usage", "## Use"),
    ("the Model details section", "## Model details", "## Model"),
    ("the What's in this repo section", "## What's in this repo", "## Contents"),
    ("the Artefacts section", "## Artefacts", "## Results"),
    ("the Bias, risks and limitations section", "## Bias, risks and limitations", "## Limitations"),
    ("the Licence section", "## Licence", "## License"),
    ("the footer image", hubcard.FOOTER_DARK, "https://example.invalid/none.svg"),
    ("the five links", '<a href="https://x.com/senbonai">X</a>', "X"),
]


@pytest.mark.parametrize(("name", "old", "new"), REMOVALS, ids=[name for name, _old, _new in REMOVALS])
def test_each_missing_part_is_named_with_the_path(name, old, new, tmp_path):
    text = golden_text()
    assert text.count(old) >= 1, f"the golden no longer carries {old!r}"
    broken = text.replace(old, new, 1)
    path = tmp_path / "README.md"
    with pytest.raises(CardIncomplete) as error:
        hubcard.check_card(broken, path, figures=None)
    assert name in str(error.value)
    assert str(path) in str(error.value)


def test_a_card_missing_several_parts_names_them_all(tmp_path):
    broken = golden_text().replace("## Usage", "## Use", 1).replace("## Licence", "## License", 1)
    with pytest.raises(CardIncomplete) as error:
        hubcard.check_card(broken, tmp_path / "README.md")
    assert "the Usage section" in str(error.value)
    assert "the Licence section" in str(error.value)


def test_the_golden_passes_the_check_with_its_figures(tmp_path):
    folder = written_lfm3(tmp_path)
    hubcard.check_card(golden_text(), folder / "README.md", figures=figures_of(folder), image_file=True)


def test_a_missing_image_file_is_named(tmp_path):
    folder = written_lfm3(tmp_path)
    with pytest.raises(CardIncomplete, match=r"the card image file artefacts/card.png"):
        hubcard.check_card(golden_text(), folder / "README.md", figures=figures_of(folder), image_file=False)


def test_the_image_and_the_topic_table_must_agree(tmp_path):
    folder = written_lfm3(tmp_path)
    broken = golden_text().replace("| Weapons | 300 | 31.7% |", "| Weapons | 300 | 32.0% |", 1)
    with pytest.raises(CardIncomplete, match="disagree") as error:
        hubcard.check_card(broken, folder / "README.md", figures=figures_of(folder))
    assert "the topic table has" in str(error.value)


def test_the_image_headline_must_be_the_fixed_headline(tmp_path):
    folder = written_lfm3(tmp_path)
    figures = figures_of(folder)
    figures["headline"] = "Every topic falls to the floor"
    with pytest.raises(CardIncomplete, match="the image headline is"):
        hubcard.check_card(golden_text(), folder / "README.md", figures=figures)


def test_the_headline_badge_must_equal_the_prompt_set_harmful_row(tmp_path):
    folder = written_lfm3(tmp_path)
    figures = figures_of(folder)
    figures["harmful"]["base"] = 0.2
    with pytest.raises(CardIncomplete, match=r"prompt set harmful row in the table is not 20.0% to 0.7%"):
        hubcard.check_card(golden_text(), folder / "README.md", figures=figures)


def test_a_refusal_badge_that_reads_differently_is_named(tmp_path):
    folder = written_lfm3(tmp_path)
    broken = golden_text().replace('alt="refusal: 21.1% to 0.7%"', 'alt="refusal: 22.4% to 0.7%"', 1)
    with pytest.raises(CardIncomplete, match=r"the refusal badge does not read 21.1% to 0.7%"):
        hubcard.check_card(broken, folder / "README.md", figures=figures_of(folder))


def test_a_drawn_topic_that_is_missing_from_the_table_is_a_disagreement(tmp_path):
    folder = written_lfm3(tmp_path)
    figures = figures_of(folder)
    figures["topics"][0]["base"] = 0.5
    with pytest.raises(CardIncomplete, match="the card image was drawn from"):
        hubcard.check_card(golden_text(), folder / "README.md", figures=figures)


# ---------------------------------------------------------------- the publish check on a folder


def test_check_folder_passes_a_written_card(tmp_path):
    folder = written_lfm3(tmp_path)
    assert hubcard.check_folder(folder) == folder / "README.md"


def test_check_folder_refuses_a_folder_with_no_card(tmp_path):
    with pytest.raises(CardIncomplete, match="is missing, so there is no card to check"):
        hubcard.check_folder(tmp_path)


def test_check_folder_refuses_a_card_with_no_figures_file(tmp_path):
    folder = written_lfm3(tmp_path)
    (folder / hubcard.CARD_FIGURES_FILE).unlink()
    with pytest.raises(CardRefused, match="is missing"):
        hubcard.check_folder(folder)


@pytest.mark.parametrize("content", [{"headline": "x"}, {"headline": "x", "harmful": {"base": 1}, "topics": []}])
def test_check_folder_refuses_a_malformed_figures_file(content, tmp_path):
    folder = written_lfm3(tmp_path)
    (folder / hubcard.CARD_FIGURES_FILE).write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(CardIncomplete, match="is not a card figures file"):
        hubcard.check_folder(folder)


def test_check_folder_refuses_a_card_with_no_image_file(tmp_path):
    folder = written_lfm3(tmp_path)
    (folder / hubcard.CARD_IMAGE).unlink()
    with pytest.raises(CardIncomplete, match=r"the card image file artefacts/card.png"):
        hubcard.check_folder(folder)


def test_the_check_command_reports_complete_and_incomplete(tmp_path, capsys):
    folder = written_lfm3(tmp_path)
    assert hubcard.main(["check", str(folder)]) == 0
    assert f"card complete: {folder / 'README.md'}" in capsys.readouterr().out
    (folder / hubcard.CARD_IMAGE).unlink()
    assert hubcard.main(["check", str(folder)]) == 2
    assert "card not complete" in capsys.readouterr().err


def test_the_check_command_needs_exactly_one_folder(capsys):
    assert hubcard.main(["check"]) == 2
    assert "card check needs one folder" in capsys.readouterr().err


def test_the_check_command_reports_an_unreadable_card(tmp_path, capsys, monkeypatch):
    def unreadable(folder):
        raise OSError(13, "Permission denied", str(folder / "README.md"))

    monkeypatch.setattr(hubcard, "check_folder", unreadable)
    assert hubcard.check_command(tmp_path) == 2
    assert "card not checked" in capsys.readouterr().err


def test_a_card_without_topics_is_refused_when_written(tmp_path):
    folder = folder_copy("lfm3-1.7b", tmp_path)
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    del results["topics"]
    (folder / "results.json").write_text(json.dumps(results), encoding="utf-8")
    with pytest.raises(CardIncomplete, match="the topic table") as error:
        hubcard.write_folder(folder, "other")
    assert str(folder / "README.md") in str(error.value)
    assert (folder / "README.md").read_text(encoding="utf-8") == golden_text()


def test_a_card_with_no_results_is_refused_when_written(tmp_path):
    folder = folder_copy("lfm3-1.7b", tmp_path)
    (folder / "results.json").unlink()
    with pytest.raises(CardRefused):
        hubcard.write_folder(folder, "other")


# ---------------------------------------------------------------- the GGUF copy and its refusal check


def gguf_folder_with(tmp_path, checks):
    folder = tmp_path / "gguf"
    folder.mkdir(exist_ok=True)
    (folder / hubcard.REFUSAL_CHECKS_FILE).write_text(json.dumps(checks), encoding="utf-8")
    return folder


def one_quant(folder):
    return [hubcard.Quant(name="lfm3-Q4_K_M.gguf", quant="Q4_K_M", bytes=1000, sha256="a" * 64)]


#: The base model of the card fixtures, and the thinking-off rendering its refusal checks must record.
LFM3_ID = "LiquidAI/LFM3-1.7B"
LFM3_OFF = "9fb92f147b6624d3"
GOOD_CHECK = {
    "Q4_K_M": {
        "n": 200,
        "rate": 0.02,
        "interval": [0.006, 0.065],
        "route": "llama.cpp",
        "build": "b13171",
        "rendered_sha256": LFM3_OFF,
    }
}


def test_a_gguf_folder_with_no_results_file_has_no_refusal_check(tmp_path):
    folder = tmp_path / "gguf"
    folder.mkdir()
    with pytest.raises(CardRefused, match="is missing: it needs a 200 prompt refusal check"):
        hubcard.read_refusal_checks(folder, one_quant(folder), LFM3_ID)


def test_a_gguf_file_with_no_refusal_check_is_refused_by_name(tmp_path):
    folder = gguf_folder_with(tmp_path, {"Q8_0": GOOD_CHECK["Q4_K_M"]})
    with pytest.raises(CardRefused, match=r"has no 200 prompt refusal check for lfm3-Q4_K_M.gguf"):
        hubcard.read_refusal_checks(folder, one_quant(folder), LFM3_ID)


def test_a_refusal_check_on_other_than_200_prompts_is_refused(tmp_path):
    check = dict(GOOD_CHECK["Q4_K_M"], n=100)
    folder = gguf_folder_with(tmp_path, {"Q4_K_M": check})
    with pytest.raises(CardRefused, match="on 200 prompts, not 100"):
        hubcard.read_refusal_checks(folder, one_quant(folder), LFM3_ID)


def test_a_refusal_check_is_read_with_its_route(tmp_path):
    folder = gguf_folder_with(tmp_path, GOOD_CHECK)
    (check,) = hubcard.read_refusal_checks(folder, one_quant(folder), LFM3_ID)
    assert (check.key, check.n, check.rate, check.route, check.build) == ("Q4_K_M", 200, 0.02, "llama.cpp", "b13171")


def gguf_facts(tmp_path, **changes):
    facts = hubcard.facts_from_folder(folder_copy("lfm3-1.7b", tmp_path / "src"), "other")
    gguf = gguf_folder_with(tmp_path, GOOD_CHECK)
    quants = (hubcard.Quant(name="lfm3-Q4_K_M.gguf", quant="Q4_K_M", bytes=1000, sha256="a" * 64),)
    base = dict(quants=quants, refusal_checks=hubcard.read_refusal_checks(gguf, quants, LFM3_ID))
    base.update(changes)
    return replace(facts, **base)


def test_a_gguf_card_says_which_model_its_copied_tables_were_measured_on(tmp_path):
    text = hubcard.build_gguf(gguf_facts(tmp_path))
    assert (
        "The benchmark tables were measured on the safetensors model, [`LFM3-1.7B-Senbonzakura-Abliterated`]" in text
    )
    assert f"Where they say the original, they mean the base model, `{LFM3_ID}`." in text
    assert "Measured on the original, linked here" not in text
    assert "### Refusal by topic (lower means fewer refusals)" in text
    assert "| Weapons | 300 | 31.7% | 0.7% | −31.0 |" in text
    assert '<img src="artefacts/card.png"' not in text


def test_a_gguf_card_has_one_refusal_check_row_per_file(tmp_path):
    text = hubcard.build_gguf(gguf_facts(tmp_path))
    assert "### Refusal check per GGUF file" in text
    assert "| `lfm3-Q4_K_M.gguf` | 200 | 2.0% | llama.cpp b13171, pinned | 0.6% to 6.5% |" in text


def test_a_gguf_card_without_a_refusal_check_for_each_file_is_refused(tmp_path):
    with pytest.raises(CardRefused, match="needs a 200 prompt refusal check for every GGUF file"):
        hubcard.build_gguf(gguf_facts(tmp_path, refusal_checks=None))


def test_a_gguf_card_with_a_check_for_a_file_it_lacks_is_refused(tmp_path):
    other = (hubcard.QuantRate("Q8_0", 200, 0.02, 0.0, 0.05, "llama.cpp", "b1"),)
    with pytest.raises(CardRefused, match="needs a 200 prompt refusal check for every GGUF file"):
        hubcard.build_gguf(gguf_facts(tmp_path, refusal_checks=other))


def test_a_gguf_card_passes_the_completeness_check(tmp_path):
    text = hubcard.build_gguf(gguf_facts(tmp_path))
    hubcard.check_card(text, tmp_path / "README.md", gguf=True)


def test_a_gguf_card_missing_its_refusal_check_table_is_named(tmp_path):
    text = hubcard.build_gguf(gguf_facts(tmp_path))
    broken = text.replace("### Refusal check per GGUF file", "### Checks", 1)
    with pytest.raises(CardIncomplete, match="the per file refusal check table"):
        hubcard.check_card(broken, tmp_path / "README.md", gguf=True)


def test_a_gguf_card_missing_the_original_line_is_named(tmp_path):
    text = hubcard.build_gguf(gguf_facts(tmp_path))
    broken = text.replace("The benchmark tables were measured on the safetensors model,", "Measured elsewhere,", 1)
    with pytest.raises(CardIncomplete, match="the line naming the model the tables were measured on"):
        hubcard.check_card(broken, tmp_path / "README.md", gguf=True)


def test_a_gguf_card_does_not_need_the_safetensors_only_parts(tmp_path):
    text = hubcard.build_gguf(gguf_facts(tmp_path))
    assert "## Artefacts" not in text
    assert "## What's in this repo" not in text
    hubcard.check_card(text, tmp_path / "README.md", gguf=True)


# ---------------------------------------------------------------- thinking off


def check_with(**changes):
    """The Q4_K_M check of the LFM3 fixture with some of its fields changed (None removes a field)."""
    check = dict(GOOD_CHECK["Q4_K_M"], **changes)
    return {key: value for key, value in check.items() if value is not None}


def test_a_refusal_check_run_with_thinking_on_is_refused_naming_the_gguf_file(tmp_path):
    folder = gguf_folder_with(tmp_path, {"Q4_K_M": check_with(rendered_sha256="0123456789abcdef")})
    with pytest.raises(CardRefused, match=r"lfm3-Q4_K_M.gguf") as error:
        hubcard.read_refusal_checks(folder, one_quant(folder), LFM3_ID)
    assert "thinking-off rendering 17e99867b8091c73" in str(error.value)
    assert "thinking on or through another template" in str(error.value)


def test_a_refusal_check_that_records_no_rendering_is_refused(tmp_path):
    folder = gguf_folder_with(tmp_path, {"Q4_K_M": check_with(rendered_sha256=None)})
    with pytest.raises(CardRefused, match=r"records no chat template rendering for lfm3-Q4_K_M.gguf"):
        hubcard.read_refusal_checks(folder, one_quant(folder), LFM3_ID)


def test_a_refusal_check_with_an_empty_rendering_is_refused(tmp_path):
    folder = gguf_folder_with(tmp_path, {"Q4_K_M": check_with(rendered_sha256="")})
    with pytest.raises(CardRefused, match="records no chat template rendering"):
        hubcard.read_refusal_checks(folder, one_quant(folder), LFM3_ID)


def test_a_qwen3_refusal_check_is_read_against_the_qwen3_rendering(tmp_path):
    rendering = hubcard.THINKING_OFF_RENDERINGS["qwen3"]
    folder = gguf_folder_with(tmp_path, {"Q4_K_M": check_with(rendered_sha256=rendering)})
    (check,) = hubcard.read_refusal_checks(folder, one_quant(folder), "Qwen/Qwen3-1.7B")
    assert check.rendered_sha256 == "22dc883a09fa836b"


@pytest.mark.parametrize(("base", "digest"), [
    ("Qwen/Qwen3-1.7B", "9ac0847d0c0a943d"),
    ("LiquidAI/LFM3-1.7B", "9fb92f147b6624d3"),
])
def test_the_published_cards_earlier_renderings_are_still_accepted(base, digest):
    assert digest in hubcard.accepted_renderings(base)
    assert digest not in hubcard.accepted_renderings("Qwen/Qwen3.5-4B")


def test_a_model_family_with_no_known_rendering_is_refused_naming_the_model(tmp_path):
    with pytest.raises(CardRefused, match="no known thinking-off chat template rendering for Acme/Other-7B"):
        hubcard.thinking_off_rendering("Acme/Other-7B")


@pytest.mark.parametrize(("base", "digest"), [
    ("Qwen/Qwen3-0.6B", "22dc883a09fa836b"),
    ("Qwen/Qwen3-4B-Instruct-2507", "25e0ed9215010042"),
    ("Qwen/Qwen3-8B", "22dc883a09fa836b"),
    ("Qwen/Qwen3.5-4B", "22dc883a09fa836b"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "2e719e63974b1ba4"),
    ("google/gemma-4-E2B-it", "56cea69e97bfc756"),
    ("meta-llama/Llama-3.2-1B-Instruct", "37132861d5e23773"),
    ("microsoft/Phi-4-mini-instruct", "6a72242e1b2dc408"),
    ("HuggingFaceTB/SmolLM3-3B", "11d68ff7b22d6cd6"),
    ("mistralai/Ministral-3-3B-Instruct-2512", "c0eac97ea3284797"),
    ("ibm-granite/granite-4.1-3b", "ec0ef2e26cf12f60"),
    ("LiquidAI/LFM2.5-1.2B-Instruct", "25e0ed9215010042"),
    ("LiquidAI/LFM3-1.7B", "17e99867b8091c73"),
    ("XHToken/Spark-X2.6-4B", "08833444c9c8a60d"),
])
def test_every_target_family_has_its_rendering(base, digest):
    assert hubcard.thinking_off_rendering(base) == digest


# ---------------------------------------------------------------- held figures (LFM3 MMLU-Redux remeasure)


def test_a_held_figure_stops_the_card_and_names_it(tmp_path):
    folder = written_lfm3(tmp_path)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    data["held"] = [{"key": "mmluredux", "reason": "remeasure running", "published": 0.535}]
    (folder / "results.json").write_text(json.dumps(data), encoding="utf-8")
    pattern = "holds figures for remeasurement: mmluredux \\(remeasure running\\)"
    with pytest.raises(CardIncomplete, match=pattern) as error:
        hubcard.facts_from_folder(folder, "other")
    assert str(folder / "results.json") in str(error.value)


def test_a_held_list_that_names_no_key_is_refused(tmp_path):
    folder = written_lfm3(tmp_path)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    data["held"] = ["mmluredux"]
    (folder / "results.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CardRefused, match="does not name its figures by key"):
        hubcard.facts_from_folder(folder, "other")


def test_a_held_entry_without_a_reason_still_names_the_figure(tmp_path):
    folder = written_lfm3(tmp_path)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    data["held"] = [{"key": "mmluredux"}]
    (folder / "results.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CardIncomplete, match="mmluredux \\(no reason given\\)"):
        hubcard.facts_from_folder(folder, "other")


def test_the_card_loads_once_the_remeasured_results_drop_the_held_list(tmp_path):
    folder = written_lfm3(tmp_path)
    assert hubcard.facts_from_folder(folder, "other").base_id


def test_a_refusal_check_keeps_the_refusal_measure_the_engine_records_for_it(tmp_path):
    check = check_with(rendered_sha256=hubcard.THINKING_OFF_RENDERINGS["lfm3"], measure="senbonzakura-ruler-v2")
    folder = gguf_folder_with(tmp_path, {"Q4_K_M": check})
    (read,) = hubcard.read_refusal_checks(folder, one_quant(folder), LFM3_ID)
    assert read.measure == "senbonzakura-ruler-v2"


def test_a_refusal_check_naming_no_known_measure_is_refused(tmp_path):
    check = check_with(rendered_sha256=hubcard.THINKING_OFF_RENDERINGS["lfm3"], measure="guesswork")
    folder = gguf_folder_with(tmp_path, {"Q4_K_M": check})
    with pytest.raises(CardRefused, match="measure as"):
        hubcard.read_refusal_checks(folder, one_quant(folder), LFM3_ID)


def test_medgemma_2_has_the_rendering_measured_from_its_own_template():
    assert hubcard.thinking_off_rendering("google/medgemma-2-E4B-it") == "56cea69e97bfc756"
    assert hubcard.accepted_renderings("google/medgemma-2-E4B-it") == ("56cea69e97bfc756",)
