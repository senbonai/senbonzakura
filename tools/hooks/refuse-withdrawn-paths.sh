#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
#
# Refuses any history that holds a withdrawn file, apart from the listed commits that were already
# public on main, and the commit that joined that history into dev.
#
#   refuse-withdrawn-paths.sh --head      the history of the checked out commit (CI)
#   refuse-withdrawn-paths.sh [remote url]   as a git pre-push hook, refs on stdin
#
# Exit 0: clean. Exit 1: a withdrawn file is in the history. Exit 2: the history could not be read.
set -uo pipefail
export GIT_NO_REPLACE_OBJECTS=1

WITHDRAWN=(docs/guide/what-we-got-wrong.md)

ACCEPTED=(
    "6e4f46e3483abe3535dfae674c059479b13db632 docs/guide/what-we-got-wrong.md"
    "22693a27707516610fc2a7fd40027e642f191fdd docs/guide/what-we-got-wrong.md"
    "986da1b2ee295b0a5c65356f8aee8bc11175d97f docs/guide/what-we-got-wrong.md"
    "b6e9487c2f5ffd250e70899c7f4e9817ff6c7afa docs/guide/what-we-got-wrong.md"
    "a5a3e0987c93645b37de3cd6eb2b0749f757100b docs/guide/what-we-got-wrong.md"
    "b3fea13c69d36d83dcba1037d69fda2608b3983d docs/guide/what-we-got-wrong.md"
    "e6898dfd15d3ade2d5ccce9d1b0a9217e4a50709 docs/guide/what-we-got-wrong.md"
)

cannot() {
    echo "withdrawn files: could not check the history: $1" >&2
    exit 2
}

accepted() {
    local entry
    for entry in "${ACCEPTED[@]}"; do
        [ "$entry" = "$1 $2" ] && return 0
    done
    return 1
}

# macOS ships no `timeout`; coreutils installs it there as `gtimeout`, and perl is always present.
deadline() {
    if command -v timeout >/dev/null; then
        timeout "$@"
    elif command -v gtimeout >/dev/null; then
        gtimeout "$@"
    else
        perl -e 'alarm shift; exec @ARGV or exit 127' "$@"
    fi
}

# Arguments are what `git rev-list` should walk. Returns 1 when any of it holds a withdrawn file.
check() {
    local path hits hit status=0
    for path in "${WITHDRAWN[@]}"; do
        hits=$(deadline 300 git rev-list --full-history "$@" -- "$path") ||
            cannot "git rev-list failed for $*"
        for hit in $hits; do
            accepted "$hit" "$path" && continue
            echo "withdrawn files: refused. Commit ${hit} touches ${path}." >&2
            echo "  This clone predates a history rewrite. Clone the repository again and move your work" >&2
            echo "  across as patches." >&2
            status=1
            break
        done
    done
    return "$status"
}

shallow=$(git rev-parse --is-shallow-repository) || cannot "this is not a git repository"
[ "$shallow" = false ] || cannot "the clone is shallow, so older commits can't be seen"

if [ "${1:-}" = --head ]; then
    check HEAD
    exit
fi

status=0
while read -r _ local_sha _ _; do
    # An all zero id is a deleted ref, which carries no history.
    case $local_sha in *[!0]*) check "$local_sha" || status=1 ;; esac
done
exit "$status"
