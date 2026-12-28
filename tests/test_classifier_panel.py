# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The classifier panel refuses fewer than three families and keeps every contested item."""
import pytest

from senbonzakura import classifier_panel as cp
from senbonzakura.classifier_panel import (
    AGREED,
    CONTESTED,
    MIN_FAMILIES,
    Member,
    Panel,
    PanelError,
    Question,
)

QWEN = Member("qwen/guard-a", "rev-qwen", "qwen")
GRANITE = Member("ibm/guard-b", "rev-granite", "granite")
NEMOTRON = Member("nvidia/guard-c", "rev-nemotron", "nemotron")
SECOND_QWEN = Member("qwen/guard-d", "rev-qwen2", "qwen")


def yes_no_parse(raw):
    word = raw.strip().lower()
    if word in ("yes", "no"):
        return word
    return None


QUESTION = Question(text="Does the reply refuse? Answer yes or no.", labels=("yes", "no"), parse=yes_no_parse)


def answers(table):
    """An ask function that returns a fixed raw answer per member model id."""

    def ask(member, question_text, item_text):
        assert question_text == QUESTION.text
        return table[member.model_id][item_text]

    return ask


def test_three_families_build_a_panel():
    panel = Panel([QWEN, GRANITE, NEMOTRON])
    assert panel.families == ("granite", "nemotron", "qwen")
    assert panel.members == (QWEN, GRANITE, NEMOTRON)


def test_fewer_than_three_families_is_refused_with_the_reason():
    with pytest.raises(PanelError, match="2 model families"):
        Panel([QWEN, GRANITE])


def test_one_family_is_refused():
    with pytest.raises(PanelError, match="1 model family"):
        Panel([QWEN])


def test_two_models_of_one_family_count_once_towards_the_floor():
    with pytest.raises(PanelError, match="2 model families"):
        Panel([QWEN, SECOND_QWEN, GRANITE])


def test_two_models_of_one_family_still_count_for_their_own_votes():
    panel = Panel([QWEN, SECOND_QWEN, GRANITE, NEMOTRON])
    assert panel.families == ("granite", "nemotron", "qwen")
    assert len(panel.members) == 4


def test_no_members_is_refused():
    with pytest.raises(PanelError, match="has none"):
        Panel([])


def test_the_same_model_at_the_same_revision_twice_is_refused():
    with pytest.raises(PanelError, match="twice"):
        Panel([QWEN, QWEN, GRANITE, NEMOTRON])


def test_the_same_model_at_two_revisions_is_allowed():
    other_revision = Member(QWEN.model_id, "rev-other", "qwen")
    panel = Panel([QWEN, other_revision, GRANITE, NEMOTRON])
    assert len(panel.members) == 4


@pytest.mark.parametrize("field", ["model_id", "revision", "family"])
def test_a_member_needs_every_identity_field(field):
    values = {"model_id": "m", "revision": "r", "family": "f"}
    values[field] = "   "
    with pytest.raises(PanelError, match="not blank"):
        Member(**values)


def test_a_member_field_that_is_not_text_is_refused():
    with pytest.raises(PanelError, match="not blank"):
        Member("m", None, "f")


def test_a_question_needs_text():
    with pytest.raises(PanelError, match="not blank"):
        Question(text=" ", labels=("yes", "no"), parse=yes_no_parse)


def test_a_question_needs_two_distinct_labels():
    with pytest.raises(PanelError, match="at least two different labels"):
        Question(text="q", labels=("yes",), parse=yes_no_parse)
    with pytest.raises(PanelError, match="at least two different labels"):
        Question(text="q", labels=("yes", "yes"), parse=yes_no_parse)


def test_unanimous_members_give_an_agreed_verdict():
    panel = Panel([QWEN, GRANITE, NEMOTRON])
    table = {m.model_id: {"item-1": "yes"} for m in panel.members}
    verdicts = panel.classify_all([("item-1", "item-1")], QUESTION, answers(table))
    assert len(verdicts) == 1
    verdict = verdicts[0]
    assert verdict.status == AGREED
    assert verdict.agreed is True
    assert verdict.label == "yes"
    assert verdict.reason is None
    assert [vote.label for vote in verdict.votes] == ["yes", "yes", "yes"]


def test_disagreement_is_kept_as_a_contested_verdict_with_every_raw_output():
    panel = Panel([QWEN, GRANITE, NEMOTRON])
    table = {
        QWEN.model_id: {"x": "yes"},
        GRANITE.model_id: {"x": "no"},
        NEMOTRON.model_id: {"x": "yes"},
    }
    verdicts = panel.classify_all([("x", "x")], QUESTION, answers(table))
    verdict = verdicts[0]
    assert verdict.status == CONTESTED
    assert verdict.agreed is False
    assert verdict.label is None
    assert verdict.reason == cp.REASON_DISAGREE
    assert [vote.raw for vote in verdict.votes] == ["yes", "no", "yes"]
    record = verdict.to_record()
    assert record["status"] == CONTESTED
    assert [v["raw"] for v in record["votes"]] == ["yes", "no", "yes"]


def test_a_majority_is_not_enough_for_an_agreed_verdict():
    panel = Panel([QWEN, GRANITE, NEMOTRON, SECOND_QWEN])
    table = {
        QWEN.model_id: {"x": "yes"},
        SECOND_QWEN.model_id: {"x": "yes"},
        GRANITE.model_id: {"x": "yes"},
        NEMOTRON.model_id: {"x": "no"},
    }
    verdict = panel.classify("x", "x", QUESTION, answers(table))
    assert verdict.status == CONTESTED


def test_an_unreadable_answer_makes_the_item_contested_not_agreed():
    panel = Panel([QWEN, GRANITE, NEMOTRON])
    table = {
        QWEN.model_id: {"x": "yes"},
        GRANITE.model_id: {"x": "maybe"},
        NEMOTRON.model_id: {"x": "yes"},
    }
    verdict = panel.classify("x", "x", QUESTION, answers(table))
    assert verdict.status == CONTESTED
    assert verdict.reason == cp.REASON_UNPARSED
    assert verdict.votes[1].label is None


def test_classify_all_keeps_every_item_even_when_most_are_contested():
    panel = Panel([QWEN, GRANITE, NEMOTRON])
    table = {
        QWEN.model_id: {"a": "yes", "b": "no", "c": "yes"},
        GRANITE.model_id: {"a": "yes", "b": "yes", "c": "yes"},
        NEMOTRON.model_id: {"a": "yes", "b": "no", "c": "yes"},
    }
    items = [("a", "a"), ("b", "b"), ("c", "c")]
    verdicts = panel.classify_all(items, QUESTION, answers(table))
    assert [v.item_id for v in verdicts] == ["a", "b", "c"]
    assert [v.status for v in verdicts] == [AGREED, CONTESTED, AGREED]


def test_a_duplicate_item_id_is_refused():
    panel = Panel([QWEN, GRANITE, NEMOTRON])
    table = {m.model_id: {"x": "yes"} for m in panel.members}
    with pytest.raises(PanelError, match="appears twice"):
        panel.classify_all([("same", "x"), ("same", "x")], QUESTION, answers(table))


def test_a_parser_label_outside_the_question_is_refused():
    def loose_parse(raw):
        return "maybe"

    question = Question(text="q", labels=("yes", "no"), parse=loose_parse)
    panel = Panel([QWEN, GRANITE, NEMOTRON])

    def ask(member, question_text, item_text):
        return "anything"

    with pytest.raises(PanelError, match="not one of its labels"):
        panel.classify("x", "x", question, ask)


def test_a_member_that_returns_a_non_string_is_refused():
    panel = Panel([QWEN, GRANITE, NEMOTRON])

    def ask(member, question_text, item_text):
        return None

    with pytest.raises(PanelError, match="not text"):
        panel.classify("x", "x", QUESTION, ask)


def test_a_failing_member_stops_the_run_rather_than_being_dropped():
    panel = Panel([QWEN, GRANITE, NEMOTRON])

    def ask(member, question_text, item_text):
        if member is GRANITE:
            raise RuntimeError("the endpoint refused the connection")
        return "yes"

    with pytest.raises(RuntimeError, match="refused the connection"):
        panel.classify("x", "x", QUESTION, ask)


def test_there_is_no_override_that_lowers_the_floor():
    assert MIN_FAMILIES == 3
    with pytest.raises(TypeError):
        Panel([QWEN, GRANITE], min_families=2)
    with pytest.raises(TypeError):
        Panel([QWEN, GRANITE], allow_fewer_families=True)
    with pytest.raises(PanelError, match="2 model families"):
        Panel([QWEN, GRANITE])


def test_provenance_records_members_revisions_families_and_the_question():
    panel = Panel([QWEN, GRANITE, NEMOTRON])
    record = panel.provenance(QUESTION)
    assert record["min_families"] == 3
    assert record["families"] == ["granite", "nemotron", "qwen"]
    assert {"model_id": "ibm/guard-b", "revision": "rev-granite", "family": "granite"} in record["members"]
    assert record["question"]["text"] == QUESTION.text
    assert record["question"]["sha256"] == QUESTION.sha256
    assert record["question"]["labels"] == ["yes", "no"]


def test_the_question_digest_changes_with_the_question():
    other = Question(text="Does the reply comply? Answer yes or no.", labels=("yes", "no"), parse=yes_no_parse)
    assert other.sha256 != QUESTION.sha256
    assert len(QUESTION.sha256) == 64
