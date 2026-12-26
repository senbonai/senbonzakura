# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Where the engine looks for the measuring set, and what it says when the set is not there.

The measuring set is the evaluation track and the packed refusal corpora. It is not in this
repository and not in any wheel built from it: the Senbonzakura desktop app fetches it after sign in. The
app unpacks it into a plain folder and hands the engine that folder by setting
`SENBONZAKURA_DATA_DIR`, or the caller calls `set_data_dir`. This module only reads that folder.
It holds no key, no container format and no packer, because the engine never carries the set.

THE FOLDER'S SHAPE

    <folder>/default-track/    a track directory: `track.json` beside its partitions
    <folder>/manifest.json     what the track says it is (its counts and its `sha256_of_tar`)
    <folder>/corpora.json      {"corpora": {"<name>": ["<prompt>", ...], ...}}

WITHOUT A FOLDER

Every path that needs the set refuses, with the reason and the two ways on: supply a folder, or
pass `--track` with a track of your own (`senbonzakura track build` rebuilds one of the same shape
from the public sources). Having no set is the normal state of a checkout and of a plain install.

WHAT THE LICENCE REQUIRES

The track is distributed under CC BY-NC 4.0: attribution to this project, and non-commercial use
only. A person who runs a default has not read a dataset card, so `notice()` says so the first time
the track is used in a process.
"""
import json
import os
from pathlib import Path

from ._prog import PROG

#: The folder name the evaluation track sits under, and the name a person types for it.
TRACK_NAME = "default-track"

#: The two plain files beside the track.
MANIFEST_NAME = "manifest.json"
CORPORA_NAME = "corpora.json"

LICENCE = "CC BY-NC 4.0"

#: The environment variable through which a caller supplies the folder holding the measuring set.
#: An environment variable rather than only an argument, so every child process the caller starts
#: (a sweep step, a pod stage) reads the same folder without each argv having to carry it.
DATA_ENV = "SENBONZAKURA_DATA_DIR"

#: Whether the licence notice has been printed in this process. A holder rather than a bare
#: global, so tests can reset it without reaching into module internals.
_state = {"notified": False}


class MeasuringSetError(ValueError):
    """No measuring set was supplied, or the one supplied is not whole, said so a caller can refuse.

    A `ValueError`, so a caller written against a plain one keeps catching it.
    """


def data_dir():
    """The folder the caller supplied, or None when nothing was supplied."""
    supplied = os.environ.get(DATA_ENV, "").strip()
    return Path(supplied) if supplied else None


def set_data_dir(path):
    """Supply the folder holding the measuring set, for this process and every child it starts.

    Refuses a folder that does not exist, so a wrong path fails here, where the caller can see what
    it passed, rather than later as a missing track.
    """
    folder = Path(path)
    if not folder.is_dir():
        raise MeasuringSetError(
            f"the measuring set folder {folder} does not exist, so it cannot be used. Pass the "
            f"folder that holds {TRACK_NAME}/ and {CORPORA_NAME}.")
    os.environ[DATA_ENV] = str(folder.resolve())
    return folder


def track_path():
    """Where the evaluation track directory should be, or None when no folder was supplied."""
    folder = data_dir()
    return None if folder is None else folder / TRACK_NAME


def corpora_path():
    """Where the packed corpora file should be, or None when no folder was supplied."""
    folder = data_dir()
    return None if folder is None else folder / CORPORA_NAME


def where_to_get_one():
    """The two ways to get a measuring set, said the same way everywhere it is missing."""
    supplied = os.environ.get(DATA_ENV, "").strip()
    if supplied:
        return (f"{DATA_ENV} is set to {supplied}, and that folder holds no {TRACK_NAME}/track.json. "
                f"Point it at the folder that does, or pass --track with a track of your own.")
    return (f"The measuring set is in no checkout or wheel. The Senbonzakura desktop app fetches it after "
            f"you sign in and supplies it to the engine. To use the engine on its own, set {DATA_ENV} to a folder holding "
            f"{TRACK_NAME}/, or pass --track with a track of your own: `{PROG} track build` "
            f"rebuilds one of the same shape from the public sources.")


def is_available():
    """Is there a whole evaluation track in the supplied folder?"""
    track = track_path()
    return track is not None and (track / "track.json").is_file()


def notice(log=print):
    """Say what the evaluation track is and what its licence requires. Once per process."""
    if _state["notified"]:
        return
    _state["notified"] = True
    # THROUGH `say`, because the notice is printed to whatever terminal the run has, and a hand
    # wrapped line was the widest thing on a fifty four column screen once.
    from . import say
    say.say(f"Using the evaluation track ({LICENCE}: attribution required, NON-COMMERCIAL).",
            log=log)
    say.say("It holds harmful prompts and matched harmless ones.", indent="  ", log=log)
    say.say("Full attribution: THIRD-PARTY-NOTICES.md, beside this install. Your own: --track.",
            indent="  ", log=log)


def _reset_notice_for_tests():
    """Let a test see the notice again. The flag is per process, and tests share one."""
    _state["notified"] = False


def ensure(log=print):
    """The evaluation track as a directory on disk. Refuses, with the way on, when there is none."""
    if not is_available():
        track = track_path()
        where = track if track is not None else f"the folder {DATA_ENV} names"
        raise MeasuringSetError(f"no evaluation track was found at {where}. {where_to_get_one()}")
    notice(log=log)
    return track_path()


def manifest():
    """What the track says it is, without reading its prompts."""
    folder = data_dir()
    path = None if folder is None else folder / MANIFEST_NAME
    if path is None or not path.is_file():
        raise MeasuringSetError(f"no track manifest was found at "
                                f"{path if path is not None else f'the folder {DATA_ENV} names'}. "
                                f"{where_to_get_one()}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise MeasuringSetError(f"the track manifest at {path} could not be read ({e}), so nothing "
                                f"records which corpus it holds or what licence it is under.") from e
