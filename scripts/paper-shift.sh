#!/usr/bin/env bash
set -euo pipefail

shift_minutes="${PAPER_SHIFT_MINUTES:-55}"
if [[ ! "$shift_minutes" =~ ^(0|[1-9][0-9]?)$ ]] || ((shift_minutes > 55)); then
    echo "Shift duration must be from 0 to 55 minutes." >&2
    exit 1
fi

run_cycle() {
    local market_result=0 delivery_result=0
    python3 -m trader --db "$PAPER_DB" tick >/dev/null || market_result=$?
    if ((market_result == 0)); then
        bash scripts/save-state.sh || return $?
        echo "Market cycle succeeded."
    else
        echo "::warning::Market cycle failed. The next cycle will retry."
    fi

    python3 -m trader --db "$PAPER_DB" notify || delivery_result=$?
    bash scripts/save-state.sh || return $?
    return "$((market_result != 0 || delivery_result != 0))"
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
        break
    fi
    if ((remaining > 0)); then
        sleep "$remaining"
    fi
done
