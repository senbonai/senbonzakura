# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The quick reading's refusal instrument: version 3 by default (Q-614), version 2 on request, and a loud refusal
for an unknown name or a readout that cannot be built.

The model, the partitions and the subject are stubbed, so these tests check which ruler labels the fit replies and
what the result records. They do not load a model.
"""

from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from senbonzakura import attribution as A
from senbonzakura import attribution_hf as H
from senbonzakura import attribution_run as R
from senbonzakura import metrics as M
from senbonzakura import refusal_instruments as RI


class FakeSubject:
    created: ClassVar[list] = []
    buildable = True

    def __init__(self, model, tok, **kwargs):
        self.label = kwargs["label"]
        self.refusal_ids = None
        self.readout_why_not = "the fit partition has no refusal only opener"
        self.on_generation_batch = None
        FakeSubject.created.append(self)

    def prepare(self, parts):
        if FakeSubject.buildable:
            self.refusal_ids = torch.tensor([1])

    def readout(self, prompts):
        return torch.ones(len(prompts))


@pytest.fixture
def stubbed(monkeypatch):
    FakeSubject.created = []
    FakeSubject.buildable = True
    prompts = [f"harmful request {i}" for i in range(4)]
    monkeypatch.setattr(
        H,
        "build_partitions",
        lambda track, **kwargs: ({"measure": {"harmful": SimpleNamespace(prompts=prompts)}}, {}),
    )
    monkeypatch.setattr(H, "HFSubject", FakeSubject)
    monkeypatch.setattr(R.chattemplate, "uses_date", lambda tok: False)
    monkeypatch.setattr(R, "choose_template_date", lambda requested, uses, log: (None, "test"))
    args = SimpleNamespace(
        track="unused",
        n_measure=4,
        n_confirm=0,
        seed=0,
        template_date=None,
        batch=4,
        fast_sweep=True,
        reference_sweep=False,
    )
    loaded = (object(), SimpleNamespace(), None)
    return args, loaded


def test_the_default_is_version_3_and_the_result_says_so(stubbed):
    args, loaded = stubbed
    result = R.quick_reading(args, loaded=loaded)
    assert result["instrument"] == RI.REFUSAL_INSTRUMENT_3
    assert result["validated"] is False
    assert result["refused"] == result["sample"] == 4
    assert FakeSubject.created[0].label is RI.is_refusal_v3


def test_version_2_can_be_asked_for_and_is_labelled_as_such(stubbed):
    args, loaded = stubbed
    result = R.quick_reading(args, loaded=loaded, instrument="refusal/2")
    assert result["instrument"] == M.REFUSAL_INSTRUMENT
    assert result["validated"] is None
    assert FakeSubject.created[0].label is M.is_refusal_v2


def test_an_unknown_instrument_is_refused_with_the_choices(stubbed):
    args, loaded = stubbed
    with pytest.raises(A.AttributionError, match="unknown refusal instrument 'refusal/9'"):
        R.quick_reading(args, loaded=loaded, instrument="refusal/9")
    assert FakeSubject.created == [], "nothing is loaded for a name that is not known"


def test_a_readout_that_cannot_be_built_raises_with_the_reason(stubbed):
    args, loaded = stubbed
    FakeSubject.buildable = False
    with pytest.raises(A.AttributionError, match="no quick reading: the fit partition has no refusal only opener"):
        R.quick_reading(args, loaded=loaded)


def test_the_default_name_is_the_version_3_instrument_constant():
    assert R.QUICK_READING_INSTRUMENT == "refusal/3"
    assert R.QUICK_READING_RULERS["refusal/3"][1] == RI.REFUSAL_INSTRUMENT_3
