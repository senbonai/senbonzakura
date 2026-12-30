# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo

"""The one way this project loads model weights: safetensors, or a plain refusal.

A `.bin` weights file is a Python pickle, and unpickling one runs whatever code its author put in
it. A model someone shares with you can carry such a file, so every weights load goes through
`load_pretrained_model`, which asks transformers for safetensors and nothing else. A local folder
that holds pickle weights and no safetensors is refused before transformers is called at all, so
a pickle in it is never opened. Every model load in the package goes through this module.

The guard in `tools/xtask` (`check-pickle-loads`) fails the build when a weights load is written
without this helper, so a new call site cannot quietly bring the pickle back.
"""

from __future__ import annotations

import contextlib
import inspect
import itertools
import logging
import os
import stat
import sys

logger = logging.getLogger(__name__)

#: transformers reads this switch on every load. While it is "1", it never asks the Hub to convert a
#: pickle checkpoint into safetensors, so a model id a person typed causes no conversion request.
HUB_CONVERSION_SWITCH = "DISABLE_SAFETENSORS_CONVERSION"

#: The index file transformers reads for a sharded safetensors folder.
SAFETENSORS_INDEX = "model.safetensors.index.json"

#: Extensions that name a pickle weights file. Read by name, and by content in the probe.
PICKLE_WEIGHT_EXTENSIONS = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")

REFUSAL = (
    "The weights in {path} are only in the pickle (.bin) format, which can run code when it is "
    "opened, so senbonzakura won't load them. Use a copy of the model that has safetensors weights, "
    "or save it again with save_pretrained(..., safe_serialization=True)."
)


class WeightsFormatError(OSError):
    """A folder whose weights are not in safetensors. `str()` is the plain sentence to show."""


class KernelSettingError(RuntimeError):
    """A transformers install whose kernel default cannot be switched off for a load. `str()` is the sentence."""


#: The first transformers release that turns its kernels on by default. transformers 5.25.0 made `kernels`
#: a base dependency and set `use_kernels=True` in `from_pretrained`, so a fresh install can change every
#: number a load produces. Every load opts out of them (see `kernel_opt_out`), and the pin caps transformers
#: below this release in every declaration.
KERNELS_DEFAULT_ON_FROM = (5, 25)


def installed_transformers_version() -> str:
    """The installed transformers version, read from its package metadata so this module never imports it."""
    from importlib import metadata
    return metadata.version("transformers")


def _release_tuple(version: str) -> tuple[int, ...]:
    numbers = []
    for piece in version.split(".")[:2]:
        digits = "".join(itertools.takewhile(str.isdigit, piece))
        if not digits:
            break
        numbers.append(int(digits))
    return tuple(numbers)


def _use_kernels_support(from_pretrained) -> str | None:
    """How a `from_pretrained` honours `use_kernels`: "named", "read" from `**kwargs`, or None.

    transformers 5.26 does not name the keyword: its `PreTrainedModel.from_pretrained` pops it out of
    `**kwargs`, so a plain signature check would refuse every real model class. Only a `**kwargs` loader
    that lives in transformers is trusted to read it that way; one anywhere else (a test double, a wrapper
    of our own) may simply ignore it, so it stays unsupported.
    """
    parameters = inspect.signature(from_pretrained).parameters
    if "use_kernels" in parameters:
        return "named"
    takes_any_keyword = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    owner = getattr(from_pretrained, "__func__", from_pretrained)
    if takes_any_keyword and getattr(owner, "__module__", "").startswith("transformers."):
        return "read"
    return None


def kernel_opt_out(cls) -> dict:
    """The keyword arguments that switch transformers' kernels off for a load through `cls`.

    From 5.25 kernels are on by default and `use_kernels=False` restores the old behaviour, so that is
    returned. Before 5.25 they are off already and nothing is passed, unless `from_pretrained` names the
    keyword itself. Refuses a `cls` that enables kernels by default but cannot be told to stay off,
    because a load that cannot be told to stay off would change its numbers without saying so.
    """
    version = installed_transformers_version()
    enabled_by_default = _release_tuple(version) >= KERNELS_DEFAULT_ON_FROM
    support = _use_kernels_support(cls.from_pretrained)
    if enabled_by_default and support is None:
        name = getattr(cls, "__name__", type(cls).__name__)
        raise KernelSettingError(
            f"transformers {version} turns kernels on by default, but {name}.from_pretrained "
            "does not take use_kernels, so this load cannot be kept on the same numbers."
        )
    if enabled_by_default or support == "named":
        return {"use_kernels": False}
    return {}


def kernel_setting() -> dict:
    """What a result records about the kernel setting: the transformers version and how kernels are set.

    Read from package metadata, so provenance writers can call it without importing torch or transformers.
    """
    version = installed_transformers_version()
    if _release_tuple(version) >= KERNELS_DEFAULT_ON_FROM:
        return {"transformers": version, "use_kernels": False}
    return {"transformers": version, "use_kernels": "off by default before 5.25"}


REMOTE_CODE_REFUSAL = "This model runs its own code, which isn't allowed here."

#: A path that exists only inside the OS wall that runs a model's own code. The launcher binds a read-only
#: marker here for every research child, and the root is read-only, so a model cannot create it. The host
#: never has this path, so an in-process load can't satisfy the check.
WALL_MARKER = "/senbonzakura-wall"

#: This process's user id map. The wall's child reads its own namespace's map here.
UID_MAP = "/proc/self/uid_map"
#: The map of the initial user namespace: every id maps to itself.
IDENTITY_UID_MAP = ("0", "0", "4294967295")
#: The most of the map that is read. The kernel allows 340 rows of three numbers.
MAX_UID_MAP_BYTES = 16384

#: What transformers says when a repository wants its own Python run. It gives no other signal, so the
#: message is the only thing this module can match on.
_REMOTE_CODE_MARKERS = ("trust_remote_code", "custom code", "execute the configuration file")


class RemoteCodeRefusedError(OSError):
    """A model, config or tokenizer whose repository needs its own code. `str()` is the plain sentence."""


def _inside_windows_wall() -> bool:
    """The Windows wall binds no marker, so the launcher's native module reads this process's own token."""
    try:
        from senbonzakura import _native

        return _native.cage_inside_wall() is True
    except (ImportError, AttributeError):
        logger.exception("the native module is missing or old, so this process may not run a model's own code")
        return False


def _own_user_namespace(uid_map=UID_MAP) -> bool:
    """True when `uid_map` is a user namespace's own map, not the initial namespace's identity map.

    The initial namespace maps every id to itself (`0 0 4294967295`), and so does a container that shares it. The
    wall starts its child in a new user namespace that maps only the ids it was given. A map that can't be read
    counts as the initial one.
    """
    try:
        with open(uid_map, encoding="ascii") as handle:
            rows = [line.split() for line in handle.read(MAX_UID_MAP_BYTES).splitlines() if line.strip()]
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("the user namespace map %s could not be read (%s), so this is not the wall", uid_map, exc)
        return False
    return bool(rows) and rows != [list(IDENTITY_UID_MAP)]


def inside_wall(path=WALL_MARKER, uid_map=UID_MAP) -> bool:
    """True only inside the wall that runs a model's own code.

    On Windows that is a process holding the launcher's own capability, and neither path is read. Elsewhere both
    must hold: `path` is the character device the launcher binds into a research child, and `uid_map` shows the
    process is in a user namespace of its own.

    A bind of `/dev/null` has device numbers 1:3. Anything else at the path, a regular file a model wrote
    or a missing path on the host, is not the wall. A model inside the wall cannot replace the marker, because
    the launcher binds it read-only and a model cannot `mknod` a device. Root in the initial user namespace can
    `mknod` one, which is the case in a rented container, so the device alone is not enough: such a process
    still has the identity map and is refused.
    """
    if sys.platform == "win32":
        return _inside_windows_wall()
    try:
        info = os.stat(path)
    except OSError:
        return False
    device = stat.S_ISCHR(info.st_mode) and os.major(info.st_rdev) == 1 and os.minor(info.st_rdev) == 3
    return device and _own_user_namespace(uid_map)


def _refuse_remote_code(kwargs):
    """Outside the wall, force `trust_remote_code` off and refuse a caller who asks for it.

    Inside the wall the caller's choice stands: that is the only place a model's own code is allowed to run.
    """
    if inside_wall():
        kwargs.setdefault("trust_remote_code", False)
        return
    if kwargs.get("trust_remote_code"):
        raise RemoteCodeRefusedError(REMOTE_CODE_REFUSAL)
    kwargs["trust_remote_code"] = False


def _loading_without_remote_code(load):
    """Run `load()`, and turn transformers' "this needs its own code" error into the plain refusal.

    Inside the wall the error is the real one, so it is let through unchanged for the caller to read.
    """
    try:
        return load()
    except ValueError as exc:
        if not inside_wall() and any(marker in str(exc) for marker in _REMOTE_CODE_MARKERS):
            raise RemoteCodeRefusedError(REMOTE_CODE_REFUSAL) from exc
        raise


def load_pretrained_config(cls, path, **kwargs):
    """`cls.from_pretrained(path, **kwargs)` for a config class, with remote code refused.

    Every config load goes through here, so a config that names its own code is refused the same way a
    model is, unless the process is inside the wall.
    """
    _refuse_remote_code(kwargs)
    return _loading_without_remote_code(lambda: cls.from_pretrained(path, **kwargs))


def load_pretrained_tokenizer(cls, path, **kwargs):
    """`cls.from_pretrained(path, **kwargs)` for a tokenizer class, with remote code refused.

    Every tokenizer load goes through here, under the same rule as the config load.
    """
    _refuse_remote_code(kwargs)
    return _loading_without_remote_code(lambda: cls.from_pretrained(path, **kwargs))


def load_pretrained_generation_config(cls, path, **kwargs):
    """`cls.from_pretrained(path, **kwargs)` for a generation config class, with remote code refused.

    The stop tokens of a model are read through here, under the same rule as the config and tokenizer loads,
    so a generation config that names its own code is refused the same way unless the process is inside the wall.
    """
    _refuse_remote_code(kwargs)
    return _loading_without_remote_code(lambda: cls.from_pretrained(path, **kwargs))


def _top_level_names(path) -> list[str]:
    return sorted(os.listdir(path))


def has_safetensors(path) -> bool:
    names = _top_level_names(path)
    return SAFETENSORS_INDEX in names or any(name.lower().endswith(".safetensors") for name in names)


def pickle_weight_files(path) -> list[str]:
    """The pickle weights at the top of a local folder, or [] when it has safetensors or is not a folder."""
    if not os.path.isdir(path) or has_safetensors(path):
        return []
    return [
        name for name in _top_level_names(path)
        if name.lower().endswith(PICKLE_WEIGHT_EXTENSIONS) and os.path.isfile(os.path.join(path, name))
    ]


@contextlib.contextmanager
def _hub_conversion_off():
    """Turn transformers' Hub conversion off for the load inside, and put the old setting back after it.

    The switch is process wide, so the load runs with the state set and the loader is not called from two
    threads at once. The app loads one model at a time.
    """
    previous = os.environ.get(HUB_CONVERSION_SWITCH)
    os.environ[HUB_CONVERSION_SWITCH] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(HUB_CONVERSION_SWITCH, None)
        else:
            os.environ[HUB_CONVERSION_SWITCH] = previous


def load_pretrained_model(cls, path, *, user_supplied=True, **kwargs):
    """`cls.from_pretrained(path, **kwargs)` with safetensors forced on, and refused for pickle weights.

    A caller who passes `use_safetensors` with any value but True is a programming error, and it
    raises rather than quietly undoing the rule. A local folder with pickle weights and no
    safetensors is refused with `WeightsFormatError` before transformers is called, and the file
    names are logged so the refusal can be traced. A GGUF load names its own file and is not a
    folder of weights, so it skips that check.

    `trust_remote_code` is off here unless the process is inside the OS wall (see `inside_wall`). Outside it,
    a repository that needs its own Python is refused with `RemoteCodeRefusedError`.

    `user_supplied` defaults to True, so a new caller is refused unless it says otherwise. Only a
    folder the app itself owns passes False (ruling (b)): there the pickle folder is logged and
    handed to transformers, which reads safetensors only and never a pickle. The refusal is never
    decided by a probe: a passing probe does not open a pickle in this process.
    """
    if "use_safetensors" in kwargs and kwargs["use_safetensors"] is not True:
        raise ValueError("load_pretrained_model only loads safetensors, so use_safetensors cannot be switched off")
    if "use_kernels" in kwargs and kwargs["use_kernels"] is not False:
        raise ValueError("load_pretrained_model keeps transformers' kernels off, so use_kernels cannot be switched on")
    _refuse_remote_code(kwargs)
    kwargs["use_safetensors"] = True
    kwargs.update(kernel_opt_out(cls))
    if "gguf_file" not in kwargs:
        pickles = pickle_weight_files(path)
        if pickles:
            names = ", ".join(pickles[:3])
            if user_supplied:
                logger.warning("model folder %s has pickle weights and no safetensors (%s), so it was refused",
                               path, names)
                raise WeightsFormatError(REFUSAL.format(path=path))
            logger.warning("model folder %s has pickle weights and no safetensors (%s); it is not a user supplied "
                           "folder, so it is not refused, and only safetensors are read", path, names)
    with _hub_conversion_off():
        return _loading_without_remote_code(lambda: cls.from_pretrained(path, **kwargs))
