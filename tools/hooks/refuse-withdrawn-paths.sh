#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
#
# Refuses any history that holds a withdrawn file. Such a file was taken out of every commit, and one
# push from an old clone would put it back.
#
#   refuse-withdrawn-paths.sh --all       every ref and HEAD of this repository (CI)
#   refuse-withdrawn-paths.sh [remote url]   as a git pre-push hook, refs on stdin
#
# Exit 0: clean. Exit 1: a withdrawn file is in the history. Exit 2: the history could not be read.
set -uo pipefail
export GIT_NO_REPLACE_OBJECTS=1

WITHDRAWN=(docs/guide/what-we-got-wrong.md)

cannot() {
    echo "withdrawn files: could not check the history: $1" >&2
    exit 2
}

# Arguments are what `git rev-list` should walk. Returns 1 when any of it holds a withdrawn file.
check() {
    local hit
    hit=$(timeout 300 git rev-list --full-history --max-count=1 "$@" -- "${WITHDRAWN[@]}") ||
        cannot "git rev-list failed for $*"
    [ -z "$hit" ] && return 0
    echo "withdrawn files: refused. Commit ${hit} touches ${WITHDRAWN[*]}." >&2
    echo "  This clone predates a history rewrite. Clone the repository again and move your work" >&2
    echo "  across as patches." >&2
    return 1
}

shallow=$(git rev-parse --is-shallow-repository) || cannot "this is not a git repository"
[ "$shallow" = false ] || cannot "the clone is shallow, so older commits can't be seen"

if [ "${1:-}" = --all ]; then
    check --all HEAD
    exit
fi

status=0
while read -r _ local_sha _ _; do
    # An all zero id is a deleted ref, which carries no history.
    case $local_sha in *[!0]*) check "$local_sha" || status=1 ;; esac
done
exit "$status"
