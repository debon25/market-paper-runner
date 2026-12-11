#!/usr/bin/env bash
set -euo pipefail

shift_minutes="${PAPER_SHIFT_MINUTES:-55}"
if [[ ! "$shift_minutes" =~ ^(0|[1-9][0-9]?)$ ]] || ((shift_minutes > 55)); then
    echo "Shift duration must be from 0 to 55 minutes." >&2
    exit 1
fi

run_cycle() {
    local asset failed=0
    for asset in BTC ETH SOL; do
        if python3 -m trader --asset "$asset" --db "$PAPER_DB" tick >/dev/null; then
            echo "$asset market cycle succeeded."
        else
            echo "::warning::$asset market cycle failed. The next cycle will retry."
            failed=1
        fi
    done
    bash scripts/save-state.sh || return $?
    for asset in BTC ETH SOL; do
        python3 -m trader --asset "$asset" --db "$PAPER_DB" notify || failed=1
    done
    bash scripts/save-state.sh || return $?
    return "$failed"
}

deadline=$((SECONDS + shift_minutes * 60))
while true; do
    next_cycle=$((SECONDS + 300))
    result=0
    run_cycle || result=$?
    if ((shift_minutes == 0)); then
        exit "$result"
    fi
    if ((result != 0)); then
        echo "::warning::Cycle incomplete. Saved state will be used on retry."
    fi
    remaining=$((next_cycle - SECONDS))
    if ((next_cycle >= deadline)); then
        if ((shift_minutes <= 5)); then
            exit "$result"
        fi
        break
    fi
    if ((remaining > 0)); then
        sleep "$remaining"
    fi
done
