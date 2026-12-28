# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
r"""Set a saved model's base provenance after the fact, verified against the Hub before anything is written.

A run that loads its base from a downloaded folder records the folder, not the Hub repo and commit it came from
(see `stamps.model_identity`). Re-running the whole abliteration to record that costs GPU hours, so this module
fixes the record instead, and only when the local base is provably the Hub's checkpoint at that commit:

- the Hub's file list at the commit is read as metadata (`model_info` with file metadata). No weight is downloaded;
- every file the Hub lists must be present locally and must match: its sha256 when the Hub stores it through LFS,
  otherwise its git blob id, which is the SHA-1 of `blob <size>\\0` followed by the bytes;
- a weight file the Hub does not list is refused, because it could be an edited copy in the Hub's clothes.
  Other extra files are listed as not checked, and they never stop the write.

ANY MISMATCH REFUSES, and then nothing is written. The record gains the Hub id and the commit, and a block named
`provenance_set_after_the_fact` says when it was set, how it was verified, and how many files were checked.
"""

import datetime
import hashlib
import json
from pathlib import Path

from .crashsafe import atomic_write

RECORD_NAME = "abliteration.json"
#: The download's own bookkeeping, which is not part of the checkpoint.
SKIPPED_DIRS = frozenset({".cache"})
#: Files that are weights. A weight the Hub does not list is refused, not ignored.
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt", ".pth")
CHUNK = 1 << 20
_HEX40 = frozenset("0123456789abcdef")


class ProvenanceRefused(Exception):  # noqa: N818 - public name that callers catch; renaming it is a separate decision
    """The provenance was not set, and the reason is plain. `reasons` holds one line per problem."""

    def __init__(self, reasons):
        self.reasons = list(reasons)
        super().__init__(" ".join(self.reasons))


def hub_info(repo, revision):
    """The Hub's metadata for `repo` at `revision`, with its file list. Metadata only; no weight is fetched."""
    from huggingface_hub import HfApi

    return HfApi().model_info(repo, revision=revision, files_metadata=True)


def _lfs_sha256(lfs):
    if lfs is None:
        return None
    if isinstance(lfs, dict):
        return lfs.get("sha256")
    return getattr(lfs, "sha256", None)


def hub_files(info):
    """The Hub's file list from a `model_info` result: {relative path: {size, sha256, blob}}."""
    out = {}
    for sibling in info.siblings or []:
        out[sibling.rfilename] = {"size": sibling.size, "sha256": _lfs_sha256(sibling.lfs),
                                  "blob": sibling.blob_id}
    return out


def local_files(base_folder):
    """Every file under `base_folder` as {relative path with forward slashes: path}.

    The download's own bookkeeping is skipped.
    """
    root = Path(base_folder)
    found = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if relative.parts and relative.parts[0] in SKIPPED_DIRS:
            continue
        found[relative.as_posix()] = path
    return found


def _digests(path, size):
    """(sha256, git blob id) of one file, read once, in chunks."""
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(b"blob " + str(size).encode("ascii") + b"\0")  # noqa: S324 - git blob ids are SHA-1 by definition
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            sha256.update(chunk)
            blob.update(chunk)
    return sha256.hexdigest(), blob.hexdigest()


def local_digests(base_folder):
    """{relative path: {size, sha256, blob}} for every local file, each read once."""
    out = {}
    for relative, path in local_files(base_folder).items():
        size = path.stat().st_size
        sha256, blob = _digests(path, size)
        out[relative] = {"size": size, "sha256": sha256, "blob": blob}
    return out


def verify_base(base_folder, repo, revision, info=None):
    """Check the local base against the Hub at `revision`. Returns a summary, or raises ProvenanceRefused.

    `info` is the Hub's metadata; it is fetched when not given. The check is the whole decision, so it refuses
    with every problem it finds rather than the first.
    """
    reasons = []
    if not isinstance(revision, str) or len(revision) != 40 or not set(revision) <= _HEX40:
        raise ProvenanceRefused([(f"the revision {revision!r} is not a full 40 character commit hash, so it cannot be "
                                 "checked against the Hub's file list. Give the commit, not a branch name")])
    if not isinstance(repo, str) or repo.count("/") != 1 or not all(repo.split("/")):
        raise ProvenanceRefused([f"the base {repo!r} is not a Hub id as owner/name"])
    if not Path(base_folder).is_dir():
        raise ProvenanceRefused([f"the base folder {base_folder} is not a folder"])
    if info is None:
        try:
            info = hub_info(repo, revision)
        except Exception as error:  # re-raised with the reason; nothing is written on this path
            raise ProvenanceRefused(
                [f"the Hub could not list {repo} at {revision} ({type(error).__name__}: {error})"]
            ) from error
    if info.sha != revision:
        reasons.append(f"the Hub resolved {revision} to {info.sha}, so the commit given is not the one listed")
    remote = hub_files(info)
    local = local_digests(base_folder)

    for name, want in sorted(remote.items()):
        have = local.get(name)
        if have is None:
            reasons.append(f"{name} is listed by the Hub at {revision} but is not in the base folder")
            continue
        if want["sha256"] is not None:
            if have["sha256"] != want["sha256"]:
                reasons.append(f"{name} does not match the Hub: its sha256 is {have['sha256']}, the Hub's is "
                               f"{want['sha256']}")
        elif want["blob"] is not None and have["blob"] != want["blob"]:
            reasons.append(f"{name} does not match the Hub: its git blob id is {have['blob']}, the Hub's is "
                           f"{want['blob']}")
        elif want["sha256"] is None and want["blob"] is None:
            reasons.append(f"the Hub gives no checksum for {name}, so it cannot be verified")
    unlisted_weights = sorted(n for n in local if n not in remote and n.endswith(WEIGHT_SUFFIXES))
    reasons.extend(
        f"{name} is a weight file the Hub does not list at {revision}, so the folder is not that checkpoint"
        for name in unlisted_weights
    )
    if reasons:
        raise ProvenanceRefused(reasons)
    unchecked = sorted(n for n in local if n not in remote)
    return {"revision": revision, "hub_commit": info.sha, "files_checked": len(remote),
            "weights_checked": sum(1 for n in remote if n.endswith(WEIGHT_SUFFIXES)),
            "not_checked": unchecked}


def set_after_the_fact(model_folder, base_folder, repo, revision, *, info=None, now=None):
    """Verify the local base, then write its Hub id and commit into the record. Returns the summary written.

    Nothing is written unless `verify_base` passes. A record that already names a different checkpoint is
    refused, because a record is never silently re-pointed.
    """
    record_path = Path(model_folder) / RECORD_NAME
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ProvenanceRefused(
            [f"{record_path} is missing, so there is no record to set the provenance in"]
        ) from error
    except (OSError, json.JSONDecodeError) as error:
        raise ProvenanceRefused([f"{record_path} cannot be read as JSON ({type(error).__name__}: {error})"]) from error
    if not isinstance(record, dict):
        raise ProvenanceRefused([f"{record_path} is not a JSON object"])
    existing = record.get("model_revision")
    if existing not in (None, revision):
        raise ProvenanceRefused([f"the record already names revision {existing}, and it is not changed to {revision}"])
    summary = verify_base(base_folder, repo, revision, info=info)
    when = (now or datetime.datetime.now(datetime.UTC)).replace(microsecond=0).isoformat()
    record["model"] = repo
    record["model_id"] = repo
    record["model_revision"] = revision
    record["provenance_set_after_the_fact"] = {
        "when": when,
        "how": ("each file the base folder holds was checked against the Hub's file list at this commit: the sha256 "
                "of a file the Hub stores through LFS, otherwise its git blob id. The weights were not downloaded."),
        "hub_commit": summary["hub_commit"],
        "files_checked": summary["files_checked"],
        "weights_checked": summary["weights_checked"],
        "not_checked": summary["not_checked"],
    }
    with atomic_write(record_path) as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return summary
