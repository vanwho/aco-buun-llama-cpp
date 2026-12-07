#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    printf 'Usage: %s <new-worktree> [candidate-branch]\n' "$0" >&2
    exit 2
fi

refresh_worktree=$1
refresh_branch=${2:-refresh/buun-$(date +%Y%m%d-%H%M%S)}
git check-ref-format --branch "$refresh_branch" >/dev/null

# Fetch without importing upstream's release tags into the ACO namespace.
git fetch --no-tags origin refs/heads/main:refs/remotes/origin/main
git fetch --no-tags upstream refs/heads/master:refs/remotes/upstream/master
git push --no-follow-tags origin refs/remotes/upstream/master:refs/heads/upstream-buun

git worktree add -b "$refresh_branch" -- "$refresh_worktree" origin/main
if ! git -C "$refresh_worktree" -c rerere.enabled=true merge --no-ff --no-edit upstream/master; then
    printf 'Resolve and test the refresh in %s on %s.\n' "$refresh_worktree" "$refresh_branch" >&2
    exit 1
fi
printf 'Refresh candidate %s is ready for tests in %s.\n' "$refresh_branch" "$refresh_worktree"
