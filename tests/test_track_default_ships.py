# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`--track default` works for the people who install this, or the release does not go out.

WHAT WAS WRONG, measured 2026-09-10

A wheel built from a plain clone carries neither `senbonzakura/data/default-track.bin` nor
`senbonzakura/data/corpora.bin`, because both are generated artefacts kept out of git on purpose.
It installs, imports and answers `--help` happily, and then `--track default` fails for everyone
who installed it. The documentation offers that flag as the shortest path to a first run and the
tool's own not-found hint recommends it, so the failure lands on exactly the person least equipped
to work out why.

This is a defect waiting for the next release rather than one live on the index: the published
0.3.0 predates the bundled track entirely, with seven modules, no `bundled` module and no
`--track default` to fail. That was checked after the first version of this file asserted the
opposite, which is the same move the file is about.

The mechanism was already understood and already written down. RELEASING.md says the two blobs are
generated artefacts kept out of git on purpose, that a wheel built from a plain clone "installs
happily, imports happily, answers `--help` happily, and then fails `--track default` for every
person who installs it", and that "`--release` is the part that is easy to skip and expensive to
skip".

That last sentence is the whole defect. The gate existed and worked; the only thing standing
between a hollow wheel and PyPI was somebody remembering to type a flag.

THE TWO HALVES FIXED HERE

A flag can be forgotten and a version cannot, so the artefact is asked rather than the operator:
a wheel naming this project at a release version faces the release checks whether or not anyone
typed `--release`.

And when an install does turn out to be hollow, the message it gives has to be the right one. A
source checkout and an installed wheel need opposite advice, and both used to get one sentence
that pointed a wheel user at a tool their install had never contained.
"""
import zipfile
from pathlib import Path

import pytest
from artefacts import needs_track

import tools.ci.check_wheel as cw
from senbonzakura import bundled


def _wheel(tmp_path, name, entries=()):
    p = tmp_path / name
    with zipfile.ZipFile(p, "w") as z:
        stem = name.split("-py3")[0]
        z.writestr(f"{stem}.dist-info/WHEEL", "Wheel-Version: 1.0\nTag: py3-none-any\n")
        z.writestr(f"{stem}.dist-info/METADATA", "Metadata-Version: 2.1\n")
        for e in entries:
            z.writestr(e, "x")
    return p


# ── the flag that was easy to forget ─────────────────────────────────────────────────

def test_our_wheel_at_a_release_version_is_a_release_artefact():
    assert cw.is_release_artefact(Path("senbonzakura-0.4.0-py3-none-any.whl"))
    assert cw.is_release_artefact(Path("senbonzakura-1.0-py3-none-any.whl"))


@pytest.mark.parametrize("name", [
    "senbonzakura-0.4.0.dev0-py3-none-any.whl",     # what a clean checkout builds
    "senbonzakura-0.4.0rc1-py3-none-any.whl",       # a pre-release is allowed to be thin
    "senbonzakura-0.4.0.dev1+local-py3-none-any.whl",
])
def test_a_pre_release_of_ours_is_not_forced_into_release_mode(name):
    assert not cw.is_release_artefact(Path(name))


@pytest.mark.parametrize("name", [
    "pkg-0.0.0-py3-none-any.whl",        # the synthetic wheels this tool is pointed at
    "ok-1.2.3-py3-none-any.whl",
    "senbonzakura_extras-1.0-py3-none-any.whl",
])
def test_somebody_else_s_wheel_is_left_alone(name):
    """The check is about OUR release artefact. Fixtures carry no corpora and are not supposed to."""
    assert not cw.is_release_artefact(Path(name))


# ── one distribution, and the checker's old wheel is not ours to wave through ───────────────

def _licensed(tmp_path, name, licences=("LICENSE",), entries=()):
    """A wheel carrying licence files where `license-files` actually puts them."""
    stem = name.split("-py3")[0]
    return _wheel(tmp_path, name,
                  entries=tuple(f"{stem}.dist-info/licenses/{n}" for n in licences) + tuple(entries))


def test_the_checkers_old_wheel_is_no_longer_counted_as_one_of_ours():
    """The checker ships inside `senbonzakura` now, so `senbonzakura-check` is not a distribution
    this tree builds, and its wheel is not detected as one of this project's release artefacts.
    While it was, both were, so neither depended on somebody remembering the flag.
    """
    assert not cw.is_release_artefact(Path("senbonzakura_check-0.4.0-py3-none-any.whl"))
    assert cw.is_release_artefact(Path("senbonzakura-0.4.0-py3-none-any.whl"))


def test_a_stray_checker_wheel_on_the_release_path_is_held_to_the_strict_table(tmp_path, capsys):
    """The checker's narrow table went with its distribution, so its old wheel gets the strict one.

    That table existed because of a measured defect, 2026-09-12: `--release` over the checker's
    wheel demanded a packed track, two corpora blobs and three licence files for material it did
    not ship, so a two-distribution release could not be published at all. There is one
    distribution now, and an unrecognised name gets the abliterator's table, so a stale checker
    wheel left in an output directory is refused at the release gate rather than waved through.
    """
    w = _licensed(tmp_path, "senbonzakura_check-0.4.0-py3-none-any.whl")
    assert cw.main([str(w), "--release"]) == 1
    assert "THIRD-PARTY-NOTICES.md" in capsys.readouterr().out


def test_the_checker_still_owes_the_licence_of_the_work(tmp_path, capsys):
    """A wheel that ships no licence text is refused, under whatever name it arrives. This held for
    the checker's narrow table while it had one, and holds under the strict table now.
    """
    w = _wheel(tmp_path, "senbonzakura_check-0.4.0-py3-none-any.whl")
    assert cw.main([str(w), "--release"]) == 1
    assert "does not carry LICENSE" in capsys.readouterr().out


def test_the_abliterator_still_owes_every_one_of_its_four_licences(tmp_path, capsys):
    """The other half of the same change: splitting the table must not have thinned this one."""
    w = _licensed(tmp_path, "senbonzakura-0.4.0-py3-none-any.whl")
    assert cw.main([str(w), "--release"]) == 1
    out = capsys.readouterr().out
    for owed in ("THIRD-PARTY-NOTICES.md", "THIRD-PARTY-CORPORA.md", "APACHE-2.0.txt"):
        assert owed in out, f"{owed} stopped being required"
    assert "capability-gsm8k.jsonl" in out


def test_an_unrecognised_wheel_under_release_gets_the_strict_table(tmp_path, capsys):
    """A wheel whose name we do not know is held to the abliterator's requirements.

    The conservative direction on purpose. If an unknown name fell through to the narrow
    table, a real release wheel could escape every data and attribution check by misspelling
    its own distribution name.
    """
    assert cw.main([str(_wheel(tmp_path, "mystery-1.0-py3-none-any.whl")), "--release"]) == 1
    assert "capability-gsm8k.jsonl" in capsys.readouterr().out


def test_a_hollow_release_wheel_is_refused_with_no_flag_at_all(tmp_path, capsys):
    """THE DEFECT. This is the shape of the wheel that reached PyPI as 0.3.0."""
    w = _wheel(tmp_path, "senbonzakura-0.4.0-py3-none-any.whl")
    assert cw.main([str(w)]) == 1
    out = capsys.readouterr().out
    assert "release checks  ON" in out, "the reader must be told why it was stricter than asked"
    assert "capability-gsm8k.jsonl" in out


@pytest.mark.parametrize("blob", ["default-track.bin", "corpora.bin"])
@pytest.mark.parametrize("name", ["senbonzakura-0.4.0.dev0-py3-none-any.whl",
                                  "senbonzakura-0.4.0-py3-none-any.whl"])
def test_a_wheel_carrying_the_measuring_set_is_refused_at_any_version(tmp_path, capsys, blob, name):
    """The measuring set ships inside the desktop app. A wheel of the open engine carrying it would
    publish it, and a development wheel handed to somebody publishes it just as well.
    """
    w = _wheel(tmp_path, name, entries=(f"senbonzakura/data/{blob}",))
    assert cw.main([str(w)]) == 1
    out = capsys.readouterr().out
    assert f"senbonzakura/data/{blob} is the measuring set" in out


def test_the_platform_wheel_layout_is_refused_too(tmp_path, capsys):
    w = _wheel(tmp_path, "senbonzakura-0.4.0.dev0-py3-none-any.whl",
               entries=("senbonzakura-0.4.0.dev0.data/purelib/senbonzakura/data/default-track.bin",))
    assert cw.main([str(w)]) == 1
    assert "is the measuring set" in capsys.readouterr().out


def test_the_same_wheel_at_a_dev_version_passes(tmp_path):
    """A wheel built from a clean checkout is fine for CI and must not be failed here."""
    assert cw.main([str(_wheel(tmp_path, "senbonzakura-0.4.0.dev0-py3-none-any.whl"))]) == 0


# ── the message an install with no track gives ───────────────────────────────────────

def test_with_no_set_supplied_the_reader_is_told_where_it_comes_from(monkeypatch, tmp_path):
    """No checkout and no plain install carries the measuring set, so neither is a fault: the
    message names the desktop app, the folder to supply and the way to build a track instead, and
    sends nobody to a packer or a bug tracker.
    """
    monkeypatch.delenv(bundled.DATA_ENV, raising=False)
    monkeypatch.setattr(bundled, "is_available", lambda: False)
    monkeypatch.setattr(bundled, "_cache_is_current", lambda t: False)
    monkeypatch.setattr(bundled, "cache_dir", lambda: tmp_path / "cache")
    with pytest.raises(bundled.BundledTrackError) as e:
        bundled.ensure(log=lambda *a, **k: None)
    msg = str(e.value)
    assert "desktop app" in msg
    assert bundled.DATA_ENV in msg
    assert "track build" in msg
    assert "pack_track.py" not in msg
    assert bundled.ISSUES not in msg, "a missing set is not a bug report"


def test_the_checkout_test_asks_for_the_packer_rather_than_for_git():
    """A `git archive` extract and an sdist are both source trees with no repository.

    What decides the advice is whether the command in the message exists to be run, so that is
    what is asked. This repository has the packer, so it reads as a checkout.
    """
    assert bundled.running_from_a_checkout()


# ── the hint the tool gives when a track is missing ──────────────────────────────────

def test_the_hint_offers_the_bundled_track_only_when_it_is_there(monkeypatch, tmp_path):
    """It said "the one bundled in this install" without asking this install.

    On the wheel published as 0.3.0 there is no bundled track, so the tool recommended a flag it
    could not honour and the user's next command failed for a second reason. An unverified hint is
    a guess in the imperative mood.
    """
    from argparse import Namespace

    from senbonzakura import cli

    args = Namespace(track=str(tmp_path / "nope"))

    monkeypatch.setattr(bundled, "is_available", lambda: True)
    with pytest.raises(SystemExit) as e:
        cli._preflight_datasets(args)
    assert "--track default" in str(e.value)

    monkeypatch.setattr(bundled, "is_available", lambda: False)
    with pytest.raises(SystemExit) as e:
        cli._preflight_datasets(args)
    msg = str(e.value)
    # THE PROPERTY, not the phrasing. This used to pin the exact sentence, which made it fail on
    # 2026-09-16 when the message was rewritten even though the behaviour was correct. What must
    # hold is that a flag this install cannot honour is NOT put in the imperative at the reader,
    # and that they are still told how to get a track.
    # Mentioning `--track default` in order to RULE IT OUT is correct prose; recommending it is
    # the defect. So the property is that it is explicitly negated, not that it is absent.
    assert "no bundled track" in msg, "the reader should be told why that route is closed"
    assert "will not help" in msg, "and that the flag is ruled out rather than offered"
    assert "senbonzakura track" in msg, "and given the route that is open"


# ── the extraction's own cleanup paths, which nothing exercised ──────────────────────

def test_a_stamp_that_cannot_be_read_is_treated_as_no_cache(monkeypatch, tmp_path):
    """An unreadable stamp means the question cannot be answered, so the cache is rebuilt.

    Trusting a cache whose stamp could not be read is how half a track gets used as a whole one.
    """
    target = tmp_path / "cache"
    target.mkdir()
    stamp = target / bundled.STAMP_NAME
    stamp.write_text("whatever", encoding="utf-8")

    def boom(*a, **k):
        raise OSError("stamp unreadable")

    monkeypatch.setattr(Path, "read_text", boom)
    assert bundled._cache_is_current(target) is False


@needs_track
def test_an_interrupted_extraction_leaves_no_half_track_behind(monkeypatch, tmp_path):
    """The leftover `.unpacking` directory is cleared before a retry, not extracted on top of.

    Exercises the branch where a previous run died mid-extraction: the stamp is written last, so
    the half-written cache fails its check and is redone rather than trusted.
    """
    cache = tmp_path / "cache"
    stale = cache.with_name(cache.name + ".unpacking")
    stale.mkdir(parents=True)
    (stale / "leftover").write_text("from a run that died", encoding="utf-8")

    monkeypatch.setattr(bundled, "cache_dir", lambda: cache)
    monkeypatch.setattr(bundled, "_reset_notice_for_tests", lambda: None)
    bundled._state["notified"] = True
    got = bundled.ensure(log=lambda *a, **k: None)
    assert got == cache
    assert not stale.exists(), "the interrupted extraction was left on disk"
    assert (cache / bundled.STAMP_NAME).is_file(), "the stamp is written last, and it is missing"
    assert not (cache / "leftover").exists(), "the half-written tree was extracted on top of"
