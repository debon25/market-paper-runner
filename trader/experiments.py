"""Independent paper accounts for prospective four-hour experiments."""

from dataclasses import replace
from statistics import mean

from .engine import account, decide
from .market import HOUR


NAMES = {"trend": "По тренду", "reverse": "Против тренда", "learn": "С учётом опыта"}


def select_strategy(scores):
    eligible = {key: mean(values) for key, values in scores.items() if len(values) >= 3}
    if not eligible:
        return next(iter(scores), "wait")
    best = max(eligible, key=eligible.get)
    return best if eligible[best] > 0 else "wait"


def experiment_tick(state, bars, quote, rules):
    if "lab" not in state:
        state["lab"] = {
            "wallets": {name: account(rules.initial_usd) for name in NAMES},
            "scores": {"trend": [], "reverse": []},
            "next_entry": 0,
        }
    lab = state["lab"]
    settings = replace(rules, allocation=min(rules.allocation, 0.05))
    ts = bars[-1].ts
    ready = len(bars) >= 5 and ts - bars[-5].ts == 4 * HOUR
    # A missed exit must settle before another comparison can start.
    flat = all(not wallet["qty"] for wallet in lab["wallets"].values())
    can_enter = ready and flat and ts >= lab["next_entry"]
    move = bars[-1].close / bars[-5].close - 1 if ready else 0
    trend = 1 if move > 0 else -1
    directions = {"trend": trend, "reverse": -trend, "wait": 0}
    available = {key: scores for key, scores in lab["scores"].items()
                 if not lab["wallets"][key]["halted"]}
    choice = select_strategy(available)
    if can_enter and move:
        lab["next_entry"] = ts + 5 * HOUR
        lab["choice"] = choice
    results = {}
    for name, wallet in lab["wallets"].items():
        strategy = lab.get("choice", choice) if name == "learn" else name
        direction = directions[strategy] if can_enter and move else 0
        entry = wallet["entry"]
        close = entry and ts - entry["ts"] >= 4 * HOUR
        decision = decide(wallet, 0 if close else None, quote, settings, ts,
                          probe_direction=direction)
        decision.update(strategy=strategy, move=move, probe_direction=direction)
        trade = decision["trade"]
        if not wallet["halted"]:
            if trade:
                decision["reason"] = "завершение проверки" if close else "проверка гипотезы"
            elif not entry and not direction:
                decision["reason"] = "нет прибыльного правила" if can_enter and move else "ожидание входа"
        if trade and "pnl" in trade:
            trade["return"] = trade["pnl"] / entry["cost"]
        if trade and "pnl" in trade and name in lab["scores"]:
            scores = lab["scores"][name]
            scores.append(trade["pnl"] / entry["cost"])
            del scores[:-12]
        results[name] = decision
    return results, settings
