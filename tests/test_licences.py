# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""What each base licence asks of a card and its folder, the refused licences, and the template renderings."""
import hashlib

import pytest

from senbonzakura import hubcard, licences, score
from senbonzakura.hubcard import CardRefused


def facts(licence, base="Qwen/Qwen3-8B", model_type="qwen3", files=("LICENSE",), **over):
    given = {"base_id": base, "licence": licence, "model_type": model_type, "experts": 0, "custom_code": False,
             "chat_template": True, "thinking_template": False, "safetensors": True, "files": files}
    given.update(over)
    return hubcard.Facts(**given)


def test_the_bundled_apache_text_is_the_published_one():
    assert hashlib.sha256(licences.APACHE_TEXT.read_bytes()).hexdigest() == licences.APACHE_SHA256


@pytest.mark.parametrize("licence", ["apache-2.0", "mit", "llama3.2", "lfm1.0"])
def test_each_supported_licence_passes_the_facts_check(licence):
    base = "meta-llama/Llama-3.2-1B-Instruct" if licence == "llama3.2" else "Qwen/Qwen3-8B"
    hubcard._check_facts(facts(licence, base=base))


@pytest.mark.parametrize(("licence", "base", "model_type"), [
    ("gemma", "google/gemma-3-1b-it", "gemma3_text"),
    ("apache-2.0", "google/gemma-3-4b-it", "gemma3"),
    ("other", "google/medgemma-1.5-4b-it", "gemma3"),
    ("gemma", "google/gemma-2-2b-it", "gemma2"),
])
def test_gemma_3_and_the_gemma_terms_are_refused_with_the_reason(licence, base, model_type):
    with pytest.raises(CardRefused, match="bans attempts to override or circumvent safety filters"):
        hubcard._check_facts(facts(licence, base=base, model_type=model_type, licence_name="health"))


def test_gemma_4_is_not_refused():
    hubcard._check_facts(facts("apache-2.0", base="google/gemma-4-E2B-it", model_type="gemma4"))


def test_an_unknown_licence_is_refused_by_name():
    with pytest.raises(CardRefused, match="tongyi"):
        hubcard._check_facts(facts("tongyi"))


def test_a_llama_model_must_be_named_llama():
    with pytest.raises(CardRefused, match="beginning with Llama"):
        hubcard._check_facts(facts("llama3.2", base="NousResearch/Hermes-3-3B"))


def test_the_llama_card_says_built_with_llama_and_names_its_files():
    made = facts("llama3.2", base="meta-llama/Llama-3.2-1B-Instruct", files=("LICENSE.txt",))
    assert hubcard._banner_lines(made)[0] == '<p align="center"><strong>Built with Llama</strong></p>'
    text = hubcard.licence_text(made)
    assert "[Llama 3.2 Community License](LICENSE.txt)" in text
    assert "Built with Llama." in text and "https://www.llama.com/llama3_2/use-policy" in text
    assert hubcard._licence_and_language_lines(made) == ["license: llama3.2"]


@pytest.mark.parametrize("made", [facts("lfm1.0"), facts("other", licence_name="lfm1.0")])
def test_the_lfm_card_states_the_revenue_limit_and_the_change(made):
    assert hubcard._banner_lines(made) == []
    text = hubcard.licence_text(made)
    assert "annual revenue is 10 million US dollars or more" in text
    assert "qualified non profit" in text and "have been changed" in text
    assert hubcard._licence_and_language_lines(made)[:3] == [
        "license: other", "license_name: lfm1.0", "license_link: LICENSE"]


HAI = "health-ai-developer-foundations"


def medgemma(**over):
    return facts("other", licence_name=HAI, base="google/medgemma-2-E4B-it", model_type="gemma4", **over)


def test_the_bundled_health_ai_text_is_the_published_one():
    assert hashlib.sha256(licences.HAI_DEF_TEXT.read_bytes()).hexdigest() == licences.HAI_DEF_SHA256


def test_the_medgemma_card_passes_on_the_restrictions_and_the_change():
    made = medgemma()
    hubcard._check_facts(made)
    text = hubcard.licence_text(made)
    assert "[health-ai-developer-foundations](LICENSE)" in text and "have been changed" in text
    assert "Section 3.2" in text and licences.HAI_DEF_POLICY_URL in text and "`NOTICE` file" in text
    assert hubcard._licence_and_language_lines(made)[:2] == ["license: other", f"license_name: {HAI}"]


def test_a_health_ai_model_without_a_licence_file_gets_the_terms_and_the_notice(tmp_path):
    for _ in range(2):
        assert licences.write_required_files(tmp_path, HAI) is None
    assert (tmp_path / "LICENSE").read_bytes() == licences.HAI_DEF_TEXT.read_bytes()
    notice = (tmp_path / "NOTICE").read_text(encoding="utf-8")
    assert notice.startswith(
        "HAI-DEF is provided under and subject to the Health AI Developer Foundations Terms of Use found at "
        "https://developers.google.com/health-ai-developer-foundations/terms\n\n")
    assert notice.count("HAI-DEF is provided under") == 1
    assert "modified the model weight files" in notice and licences.HAI_DEF_POLICY_URL in notice


@pytest.mark.parametrize("base", ["google/txgemma-2b-predict", "someone/medgemma-2-E4B-it"])
def test_only_medgemma_is_taken_under_the_health_ai_terms(base):
    with pytest.raises(CardRefused, match="google/medgemma- models only"):
        hubcard._check_facts(facts("other", licence_name=HAI, base=base, model_type="gemma4"))


def test_a_gemma_3_medgemma_is_still_refused():
    with pytest.raises(CardRefused, match="bans attempts"):
        hubcard._check_facts(facts("other", licence_name=HAI, base="google/medgemma-1.5-4b-it", model_type="gemma3"))


def test_a_licence_with_no_base_limit_takes_any_base():
    assert licences.base_refusal("anyone/anything", "apache-2.0") is None
    assert licences.base_refusal("anyone/anything", "tongyi") is None


def test_apache_text_is_added_when_the_base_ships_none(tmp_path):
    assert licences.write_required_files(tmp_path, "apache-2.0") is None
    assert (tmp_path / "LICENSE").read_text(encoding="utf-8") == licences.APACHE_TEXT.read_text(encoding="utf-8")


def test_a_base_licence_file_is_left_alone(tmp_path):
    (tmp_path / "LICENSE").write_text("theirs\n")
    assert licences.write_required_files(tmp_path, "apache-2.0") is None
    assert (tmp_path / "LICENSE").read_text() == "theirs\n"


@pytest.mark.parametrize("key", ["mit", "llama3.2", "lfm1.0"])
def test_a_licence_with_the_publishers_own_line_is_never_made_up(tmp_path, key):
    assert "has no LICENSE file" in licences.write_required_files(tmp_path, key)
    assert list(tmp_path.iterdir()) == []


def test_the_llama_notice_is_written_once_and_keeps_the_bases_own_text(tmp_path):
    (tmp_path / "LICENSE.txt").write_text("agreement\n")
    (tmp_path / "NOTICE").write_text("their line\n")
    for _ in range(2):
        assert licences.write_required_files(tmp_path, "llama3.2") is None
    notice = (tmp_path / "NOTICE").read_text(encoding="utf-8")
    assert notice == f"their line\n\n{licences.LLAMA_NOTICE}\n"


def test_an_unknown_key_writes_nothing(tmp_path):
    assert licences.write_required_files(tmp_path, "health") is None
    assert list(tmp_path.iterdir()) == []


def test_the_longest_family_name_wins(monkeypatch):
    monkeypatch.setattr(hubcard, "THINKING_OFF_RENDERINGS", {"qwen3": "a", "qwen3.5": "b"})
    assert hubcard.thinking_off_rendering("Qwen/Qwen3.5-4B") == "b"
    assert hubcard.thinking_off_rendering("Qwen/Qwen3-8B") == "a"


@pytest.mark.parametrize(("before", "after"), [
    ("Today Date: 26 Jul 2024", "Today Date: DATE"),
    ("Today Date: 30 December 2026\n", "Today Date: DATE\n"),
    ("The current date is 2026-12-30.", "The current date is DATE."),
    ('resolve dates (e.g. "yesterday" is 2026-12-29) and', 'resolve dates (e.g. "yesterday" is DATE) and'),
    ("Born on 12 March 1990", "Born on 12 March 1990"),
])
def test_only_the_clock_dates_are_taken_out_of_a_rendering(before, after):
    assert score.stable_rendering(before) == after
