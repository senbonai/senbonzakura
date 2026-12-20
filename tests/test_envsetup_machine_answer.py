# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`senbonzakura setup --json` and `--probe-cuda`: the answers an installer reads.

The desktop app builds its environment from nothing and asks this command which torch to fetch
first, then whether what it fetched can start. Both answers are read by a program, so their shape
is a contract, and a wrong answer here costs the user a multi-gigabyte download.
"""

import json

import pytest

from senbonzakura import envsetup


def test_macos_uses_the_default_build_and_has_nothing_to_fall_back_to():
    channel, reason = envsetup.recommend_channel(system="Darwin", gpus=None, driver=None,
                                                 compute=None)
    assert channel is None
    assert "macOS" in reason
    assert envsetup.fallback_channels(None) == []


def test_no_card_gets_the_cpu_build_never_the_default_cuda_wheel():
    channel, reason = envsetup.recommend_channel(system="Linux", gpus=[], driver=(13, 0),
                                                 compute=(8, 6))
    assert channel == "cpu"
    assert "no NVIDIA GPU" in reason


def test_a_card_that_could_not_be_asked_is_not_reported_as_absent():
    channel, reason = envsetup.recommend_channel(system="Linux", gpus=None, driver=None,
                                                 compute=None)
    assert channel == "cpu"
    assert "could not be asked" in reason
    assert "no NVIDIA GPU" not in reason


def test_an_unreadable_driver_gets_the_build_that_is_sure_to_run():
    channel, reason = envsetup.recommend_channel(system="Windows", gpus=["GPU 0: x"],
                                                 driver=None, compute=None)
    assert channel == "cpu"
    assert "could not be read" in reason


def test_a_card_gets_the_newest_channel_its_driver_and_kernels_allow():
    channel, reason = envsetup.recommend_channel(system="Linux", gpus=["GPU 0: x"],
                                                 driver=(13, 4), compute=(8, 6))
    assert channel == envsetup.pick_cuda_channel((13, 4), (8, 6))
    assert channel in reason


def test_a_driver_below_the_shipped_cuda_version_gets_cpu_and_the_update_flag():
    channel, reason = envsetup.recommend_channel(system="Linux", gpus=["GPU 0: x"],
                                                 driver=(12, 8), compute=(8, 6))
    assert channel == "cpu"
    assert "CUDA 12.8" in reason
    assert "13.2" in reason
    answer = envsetup.machine_answer(system="Linux", machine="x86_64", gpus=["GPU 0: x"],
                                     driver=(12, 8), compute=(8, 6), wsl=False)
    assert answer["driver_update"] is True


def test_a_current_driver_is_not_asked_to_update():
    answer = envsetup.machine_answer(system="Linux", machine="x86_64", gpus=["GPU 0: x"],
                                     driver=(13, 2), compute=(8, 6), wsl=False)
    assert answer["channel"] == "cu132"
    assert answer["driver_update"] is False


@pytest.mark.parametrize(("system", "gpus", "driver", "want"), [
    ("Linux", ["GPU 0: x"], (13, 1), True),     # one minor short of the shipped build
    ("Linux", ["GPU 0: x"], (13, 2), False),    # reaches it
    ("Linux", ["GPU 0: x"], None, True),        # present, but the driver's version is unreadable
    ("Windows", ["GPU 0: x"], None, True),
    ("Linux", [], (12, 8), False),              # nvidia-smi answered: no card to update for
    ("Linux", None, None, False),               # nvidia-smi missing: nothing here says there is a card
    ("Darwin", ["GPU 0: x"], (12, 8), False),   # macOS has no NVIDIA driver to update
])
def test_the_update_flag_is_set_only_for_a_card_whose_driver_is_too_old_or_unknown(
        system, gpus, driver, want):
    assert envsetup.driver_update_needed(system=system, gpus=gpus, driver=driver) is want


def test_an_unreadable_driver_on_a_card_is_the_same_muted_state_as_an_old_one():
    answer = envsetup.machine_answer(system="Windows", machine="AMD64", gpus=["GPU 0: x"],
                                     driver=None, compute=None, wsl=False)
    assert answer["channel"] == "cpu"
    assert answer["driver_update"] is True


def test_the_machine_answer_is_plain_json_with_every_field():
    answer = envsetup.machine_answer(system="Linux", machine="x86_64", gpus=["GPU 0: x"],
                                     driver=(13, 4), compute=(8, 6), wsl=True)
    assert json.loads(json.dumps(answer)) == answer
    assert answer["v"] == 1
    assert answer["driver"] == [13, 4]
    assert answer["compute"] == [8, 6]
    assert answer["wsl"] is True
    assert answer["index"] == envsetup.INDEX
    assert answer["fallbacks"] == ["cpu"]
    assert answer["driver_update"] is False


def test_the_cpu_build_has_nothing_below_it():
    assert envsetup.fallback_channels("cpu") == []
    assert envsetup.fallback_channels(None) == []


def test_an_absent_card_is_an_empty_list_not_null():
    answer = envsetup.machine_answer(system="Linux", machine="x86_64", gpus=None, driver=None,
                                     compute=None, wsl=False)
    assert answer["gpus"] == []
    assert answer["driver"] is None


def test_json_flag_prints_one_object_and_changes_nothing(monkeypatch, capsys):
    monkeypatch.setattr(envsetup, "nvidia_gpus", lambda: ["GPU 0: x"])
    monkeypatch.setattr(envsetup, "driver_cuda_version", lambda: (13, 4))
    monkeypatch.setattr(envsetup, "compute_capability", lambda: (8, 6))
    monkeypatch.setattr(envsetup, "is_wsl", lambda: False)
    # The channel depends on the operating system as well as the card, and macOS has no CUDA channel,
    # so the machine is pinned to a Linux one or this passes only where it happens to run.
    monkeypatch.setattr(envsetup.platform, "system", lambda: "Linux")
    monkeypatch.setattr(envsetup.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(envsetup.subprocess, "run",
                        lambda *a, **k: pytest.fail("--json must not run anything"))
    assert envsetup.main(["--json"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert json.loads(out)["channel"] == envsetup.pick_cuda_channel((13, 4), (8, 6)) == "cu132"


def test_probe_flag_reports_the_probe_as_json(monkeypatch, capsys):
    monkeypatch.setattr(envsetup, "cuda_initialises", lambda: ("crashed", "signal 11"))
    assert envsetup.main(["--probe-cuda"]) == 0
    assert json.loads(capsys.readouterr().out) == {"v": 1, "state": "crashed",
                                                   "detail": "signal 11"}


@pytest.mark.parametrize("argv", [["--json", "--apply"], ["--probe-cuda", "--cuda", "cu128"]])
def test_reporting_flags_refuse_to_be_combined_with_changing_ones(argv, capsys):
    with pytest.raises(SystemExit) as exit_:
        envsetup.main(argv)
    assert exit_.value.code == 2
    assert "only report" in capsys.readouterr().err


def test_a_new_card_on_a_new_driver_is_not_muted():
    answer = envsetup.machine_answer(system="Linux", machine="x86_64", gpus=["GPU 0: x"],
                                     driver=(13, 2), compute=(8, 6), wsl=False)
    assert answer["channel"] == "cu132"
    assert answer["driver_update"] is False
    assert answer["card_too_old"] is False
    assert answer["card_unchecked"] is False


def test_an_old_card_on_a_new_driver_gets_the_processor_build_and_the_card_flag():
    channel, reason = envsetup.recommend_channel(system="Linux", gpus=["GPU 0: x"],
                                                 driver=(13, 2), compute=(6, 1))
    assert channel == "cpu"
    assert "compute capability is 6.1" in reason
    assert "7.5" in reason
    answer = envsetup.machine_answer(system="Linux", machine="x86_64", gpus=["GPU 0: x"],
                                     driver=(13, 2), compute=(6, 1), wsl=False)
    assert answer["card_too_old"] is True
    assert answer["card_unchecked"] is False
    assert answer["driver_update"] is False


def test_an_unreadable_compute_capability_fails_safe_to_the_processor_build():
    channel, reason = envsetup.recommend_channel(system="Linux", gpus=["GPU 0: x"],
                                                 driver=(13, 2), compute=None)
    assert channel == "cpu"
    assert "compute capability could not be read" in reason
    answer = envsetup.machine_answer(system="Linux", machine="x86_64", gpus=["GPU 0: x"],
                                     driver=(13, 2), compute=None, wsl=False)
    assert answer["channel"] == "cpu"
    assert answer["card_unchecked"] is True
    assert answer["card_too_old"] is False
    assert answer["driver_update"] is False


def test_an_old_card_on_an_old_driver_gives_the_driver_reason_only():
    channel, reason = envsetup.recommend_channel(system="Linux", gpus=["GPU 0: x"],
                                                 driver=(12, 8), compute=(6, 1))
    assert channel == "cpu"
    assert "CUDA 12.8" in reason
    assert "compute capability" not in reason
    answer = envsetup.machine_answer(system="Linux", machine="x86_64", gpus=["GPU 0: x"],
                                     driver=(12, 8), compute=(6, 1), wsl=False)
    assert answer["driver_update"] is True
    assert answer["card_too_old"] is False
    assert answer["card_unchecked"] is False


def test_an_unreadable_driver_on_an_old_card_gives_the_driver_reason_only():
    answer = envsetup.machine_answer(system="Windows", machine="AMD64", gpus=["GPU 0: x"],
                                     driver=None, compute=(6, 1), wsl=False)
    assert answer["driver_update"] is True
    assert answer["card_too_old"] is False


@pytest.mark.parametrize(("system", "gpus", "driver", "compute", "too_old", "unchecked"), [
    ("Linux", ["GPU 0: x"], (13, 2), (8, 6), False, False),   # new card, new driver
    ("Linux", ["GPU 0: x"], (13, 2), (7, 5), False, False),   # exactly the floor
    ("Linux", ["GPU 0: x"], (13, 2), (7, 4), True, False),    # one minor below the floor
    ("Linux", ["GPU 0: x"], (13, 2), None, False, True),      # capability unreadable
    ("Linux", ["GPU 0: x"], (12, 8), (6, 1), False, False),   # both old: driver reason only
    ("Linux", ["GPU 0: x"], (12, 8), None, False, False),     # old driver: the driver reason only
    ("Linux", ["GPU 0: x"], None, (6, 1), False, False),      # driver unreadable: driver reason only
    ("Linux", [], (13, 2), (6, 1), False, False),             # no card: nothing to mute
    ("Linux", None, None, None, False, False),                # nvidia-smi missing
    ("Darwin", None, None, None, False, False),               # macOS has no card flags
    ("Darwin", ["GPU 0: x"], (13, 2), (6, 1), False, False),  # macOS never reads a card
])
def test_the_card_flags_say_one_reason_at_most(system, gpus, driver, compute, too_old, unchecked):
    assert envsetup.card_too_old(system=system, gpus=gpus, driver=driver,
                                 compute=compute) is too_old
    assert envsetup.card_unchecked(system=system, gpus=gpus, driver=driver,
                                   compute=compute) is unchecked
