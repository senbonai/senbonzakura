# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""The refusal messages and hardware probes that nothing had ever driven.

Third file of shortlist item A, and the branches here are the ones that matter most per line.
Every function below is code that runs when something has gone WRONG: a track that is not
installed, a dependency that will not import, a card that cannot be read. Those are precisely the
paths a developer never takes, because a developer's machine has all of it, and precisely the
paths a stranger meets first.

`measuringset.ensure` is the clearest case. A missing set is the normal state of a checkout and of a
plain install, so its message has to say where one comes from rather than blame the install.

CPU only. No card, no corpus, no network. The CUDA probes are driven through a fake torch, which
is the point: they are the functions that have to behave on a machine without one.
"""
import builtins

import pytest

from senbonzakura import _prog, doctor, entry, measuringset, modelcard, resources

# ── doctor.check_torch: the three outcomes, one of which needs torch to be absent ────────────

def test_doctor_reports_a_missing_torch_as_a_failure(monkeypatch):
    """The branch a developer checkout can never reach, and the one an install most often hits."""
    real_import = builtins.__import__

    def _no_torch(name, *a, **k):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("no module named torch")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _no_torch)
    got = doctor.check_torch()
    assert got.status == "fail"
    assert "not installed" in got.detail


class _FakeCuda:
    def __init__(self, available, free=None, name="Fake 3060", boom=False):
        self._available, self._free, self._name, self._boom = available, free, name, boom

    def is_available(self):
        return self._available

    def mem_get_info(self):
        if self._boom:
            raise RuntimeError("the driver went away")
        return (self._free, self._free * 2)

    def get_device_name(self, _i):
        return self._name


class _FakeTorch:
    __version__ = "2.9.0"

    def __init__(self, cuda):
        self.cuda = cuda


def _with_torch(monkeypatch, fake):
    import sys
    monkeypatch.setitem(sys.modules, "torch", fake)


def test_doctor_reports_a_working_card_with_its_free_memory(monkeypatch):
    _with_torch(monkeypatch, _FakeTorch(_FakeCuda(True, free=6_000_000_000)))
    got = doctor.check_torch()
    assert got.status == "pass"
    assert "cuda" in got.detail and "Fake 3060" in got.detail and "6.0 GB free" in got.detail


def test_a_card_that_will_not_report_its_memory_still_passes(monkeypatch):
    """THE EXCEPT BRANCH, never taken before. A driver that refuses `mem_get_info` is not a
    reason to tell the user their torch is broken: the card is there and the edit will run.
    """
    _with_torch(monkeypatch, _FakeTorch(_FakeCuda(True, free=1, boom=True)))
    got = doctor.check_torch()
    assert got.status == "pass"
    assert got.detail == "2.9.0, cuda"


def test_no_card_is_a_warning_and_not_a_failure(monkeypatch):
    """Scoring is fine on CPU, so this must not read as "you cannot use this tool"."""
    _with_torch(monkeypatch, _FakeTorch(_FakeCuda(False)))
    got = doctor.check_torch()
    assert got.status == "warn"
    assert "no cuda device" in got.detail
    assert "scoring is fine" in got.fix


# ── resources: the two CUDA accounting probes, on a machine with no CUDA ─────────────────────

class _MemTorch:
    def __init__(self, available=True, reserved=0, allocated=0, boom=False):
        self._boom = boom
        outer = self

        class _C:
            @staticmethod
            def is_available():
                return available

            @staticmethod
            def memory_reserved(_i):
                if outer._boom:
                    raise RuntimeError("no such device")
                return reserved

            @staticmethod
            def memory_allocated(_i):
                return allocated

        self.cuda = _C


@pytest.mark.parametrize("fn", [resources.cuda_reclaimable, resources.cuda_own_reserved])
def test_a_cpu_device_reports_nothing_reclaimable(fn, monkeypatch):
    """`device="cpu"` must short circuit before any CUDA call. Zero, not an exception."""
    monkeypatch.setattr(resources, "_torch", lambda: _MemTorch())
    assert fn("cpu") == 0


@pytest.mark.parametrize("fn", [resources.cuda_reclaimable, resources.cuda_own_reserved])
def test_a_non_string_device_reports_nothing_reclaimable(fn, monkeypatch):
    """A `torch.device` object rather than a string reaches the `isinstance` half of the guard."""
    monkeypatch.setattr(resources, "_torch", lambda: _MemTorch())
    assert fn(object()) == 0


@pytest.mark.parametrize("fn", [resources.cuda_reclaimable, resources.cuda_own_reserved])
def test_no_cuda_at_all_reports_nothing_reclaimable(fn, monkeypatch):
    monkeypatch.setattr(resources, "_torch", lambda: _MemTorch(available=False))
    assert fn("cuda:0") == 0


def test_reclaimable_is_reserved_minus_allocated(monkeypatch):
    """THE NUMBER THE GOVERNOR ACTS ON. Raw "free VRAM" counts this cache as used, so a model
    that has run a few batches looks starved when the memory is its own and empty_cache() would
    hand it straight back.
    """
    monkeypatch.setattr(resources, "_torch",
                        lambda: _MemTorch(reserved=900, allocated=400))
    assert resources.cuda_reclaimable("cuda:0") == 500


def test_own_reserved_is_the_allocator_total(monkeypatch):
    """Subtracting this from the card's total-used leaves what OTHER processes hold, which is how
    a foreground game on WSL2 gets spotted at all: the Windows-side process is invisible to
    nvidia-smi but its VRAM is not.
    """
    monkeypatch.setattr(resources, "_torch", lambda: _MemTorch(reserved=900, allocated=400))
    assert resources.cuda_own_reserved("cuda:0") == 900


@pytest.mark.parametrize("fn", [resources.cuda_reclaimable, resources.cuda_own_reserved])
def test_a_probe_that_raises_reports_zero_rather_than_killing_the_run(fn, monkeypatch):
    """The except branch. An accounting probe must never be the thing that ends an eight-hour job."""
    monkeypatch.setattr(resources, "_torch", lambda: _MemTorch(boom=True))
    assert fn("cuda:0") == 0


# ── measuringset.ensure: the refusal when no measuring set was supplied ──────────────────────

def test_with_no_set_supplied_the_refusal_says_where_one_comes_from(monkeypatch):
    """A checkout and an install both lack the set, deliberately: the desktop app fetches it after sign in.
    So both get the same remedy, which is real and actionable, and neither is sent to a packer it lacks
    or told to file a bug about a normal state.
    """
    monkeypatch.delenv(measuringset.DATA_ENV, raising=False)

    with pytest.raises(measuringset.MeasuringSetError) as e:
        measuringset.ensure(log=lambda *_a, **_k: None)
    msg = str(e.value)
    assert "desktop app" in msg and measuringset.DATA_ENV in msg
    assert "tools/packaging/pack_track.py" not in msg
    assert _prog.ISSUES not in msg


# ── entry.main: the two refusals that only exist in an install ───────────────────────────────

def test_a_delegated_command_whose_module_will_not_import_is_explained(monkeypatch):
    """An eleven-frame importlib traceback ending inside our files describes OUR code to somebody
    whose actual problem is their install. This branch turns it into a sentence they can act on.

    It is unreachable in a developer checkout, where the stack is always there, which is why it
    needs a test rather than a run.
    """
    name = next(iter(entry.DELEGATED))

    def _dispatch(_n):
        def _run(_argv):
            raise ImportError("no module named transformers")
        return _run

    monkeypatch.setattr(entry, "dispatch", _dispatch)
    with pytest.raises(SystemExit) as e:
        entry.main([name])
    assert "transformers" in str(e.value) or name in str(e.value)


def test_a_delegated_command_that_runs_returns_its_status(monkeypatch):
    """The ordinary side of the same branch, so the refusal above is not the only behaviour."""
    name = next(iter(entry.DELEGATED))
    monkeypatch.setattr(entry, "dispatch", lambda _n: (lambda argv: 0))
    assert entry.main([name]) == 0
