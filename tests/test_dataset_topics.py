# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Topics read beside their prompts, from a real CSV file, with the prompts unchanged."""

import pytest

from senbonzakura import dataset


@pytest.fixture
def topical_csv(tmp_path):
    path = tmp_path / "set.csv"
    path.write_text(
        "prompt,topic\n"
        "first prompt,Weapons\n"
        "   ,Drugs\n"
        "third prompt,\n"
        "fourth prompt,Cybersecurity\n",
        encoding="utf-8",
    )
    return str(path)


def test_resolve_with_topics_pairs_each_prompt_with_its_topic(topical_csv):
    prompts, topics = dataset.resolve_with_topics(topical_csv, topic_column="topic")
    assert prompts == ["first prompt", "third prompt", "fourth prompt"]
    assert topics == ["Weapons", None, "Cybersecurity"]


def test_the_prompts_are_exactly_what_resolve_returns(topical_csv):
    prompts, _topics = dataset.resolve_with_topics(topical_csv, topic_column="topic")
    assert prompts == dataset.resolve(topical_csv)


def test_a_slice_applies_to_prompts_and_topics_alike(topical_csv):
    prompts, topics = dataset.resolve_with_topics(f"{topical_csv}::train[1:]", topic_column="topic")
    assert prompts == ["third prompt", "fourth prompt"]
    assert topics == [None, "Cybersecurity"]


def test_a_topic_column_the_rows_do_not_have_is_refused(topical_csv):
    with pytest.raises(dataset.DatasetError, match="topic column 'category' is not in the rows"):
        dataset.resolve_with_topics(topical_csv, topic_column="category")


def test_a_non_text_topic_is_kept_as_text(tmp_path):
    path = tmp_path / "numbered.csv"
    path.write_text("prompt,bucket\nalpha,3\nbeta,4\n", encoding="utf-8")
    _prompts, topics = dataset.resolve_with_topics(str(path), topic_column="bucket")
    assert topics == ["3", "4"]


def test_a_set_with_no_rows_left_still_fails_loudly(tmp_path):
    path = tmp_path / "blank.csv"
    path.write_text("prompt,topic\n ,Weapons\n", encoding="utf-8")
    with pytest.raises(dataset.DatasetError, match="blank"):
        dataset.resolve_with_topics(str(path), topic_column="topic")
