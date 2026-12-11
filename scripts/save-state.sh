#!/usr/bin/env bash
set -euo pipefail

parent_file="$RUNNER_TEMP/paper-parent"
blob=$(git hash-object -w "$PAPER_DB")
tree=$(printf '100644 blob %s\tpaper.sqlite3\n' "$blob" | git mktree)
parent=()
if [[ -f "$parent_file" ]]; then
    read -r previous < "$parent_file"
    if [[ $(git rev-parse "$previous^{tree}") == "$tree" ]]; then
        exit 0
    fi
    parent=(-p "$previous")
fi

export GIT_AUTHOR_NAME='Paper Trader'
export GIT_AUTHOR_EMAIL='github-actions[bot]@users.noreply.github.com'
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME"
export GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
commit=$(git commit-tree "$tree" "${parent[@]}" -m "Save paper trading state")
git push --quiet paper-store "$commit:refs/heads/paper-state"
printf '%s\n' "$commit" > "$parent_file"
