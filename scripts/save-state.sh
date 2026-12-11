#!/usr/bin/env bash
set -euo pipefail

parent_file="$RUNNER_TEMP/paper-parent"
test -s "$PAPER_DB"
tree=$(
    for file in "$PAPER_DB" "${PAPER_DB%.sqlite3}-ETH.sqlite3"; do
        if [[ -s "$file" ]]; then
            blob=$(git hash-object -w "$file") || exit 1
            printf '100644 blob %s\t%s\n' "$blob" "$(basename "$file")"
        fi
    done | git mktree
)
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
