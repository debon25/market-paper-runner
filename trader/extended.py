"""Paper challengers H–O. No access to real orders or promotion."""
import math
from dataclasses import replace
from heapq import nsmallest
from statistics import mean

from .engine import account, decide, equity
from .market import HOUR
from .model import HORIZON, features, predict

LIMITS = {"hold12": 12, "hold24": 24, "hold48": 48, "adaptive_exit": None,
          "net": 24, "trend": 24, "reversal": 12, "catboost": 24}
EXTRA = tuple(LIMITS)


def cat_signal(samples, x):
    if x is None or len(samples) < 100:
        return None
    from catboost import CatBoostRegressor
    model = CatBoostRegressor(iterations=60, depth=4, learning_rate=0.06,
                              l2_leaf_reg=6, random_seed=17, thread_count=1,
                              verbose=False, allow_writing_files=False)
    model.fit([row for row, _ in samples], [y for _, y in samples])
    return float(model.predict([x])[0])


def forecasts(bars, rules, outcomes, experienced):
    """Use only labels whose exit bar is already closed."""
    end = len(bars)-1
    x = features(bars, end)
    signals = dict.fromkeys(EXTRA)
    if x is None:
        return signals, None, {}, 0
    samples, near = [], []
    for i in range(max(24, end+1-rules.train_hours), end):
        row = features(bars, i)
        if row is None or bars[i+1].ts-bars[i].ts != HOUR:
            continue
        distance = sum((a-b)**2 for a,b in zip(row, x))
        ret = bars[i+1].close/bars[i].close - 1
        if i+HORIZON <= end and bars[i+HORIZON].ts-bars[i].ts == HORIZON*HOUR:
            move = math.log(bars[i+HORIZON].close/bars[i].close)
            samples.append((row, move))
            outcome = outcomes.get(bars[i].ts)
            if outcome:
                near.append((distance, i, ret, outcome["returns"]))
                continue
        near.append((distance, i, ret, None))
    neighbors = nsmallest(40, near)
    drift = mean(v[2] for v in neighbors) if neighbors else None
    # L learns directly from historical long/short returns after both fills.
    labeled = nsmallest(30, (v for v in near if v[3] is not None))
    net = {}
    if len(labeled) >= 12:
        for side in ("long", "short"):
            net[side] = mean(v[3][side] for v in labeled)
        side = max(net, key=net.get) if rules.allow_short else "long"
        if net[side] > 0:
            signals["net"] = net[side] * (1 if side == "long" else -1)
    for key in EXTRA[:4]:
        signals[key] = predict(experienced, x)
    fast = math.log(bars[-1].close/bars[-5].close)
    slow = math.log(bars[-1].close/bars[-25].close)
    if fast * slow > 0:
        signals["trend"] = fast
    baseline = mean(b.close for b in bars[-24:])
    deviation = math.log(bars[-1].close / baseline)
    if deviation * x[1] < 0:
        signals["reversal"] = -deviation
    try:
        signals["catboost"] = cat_signal(samples, x)
        if signals["catboost"] is not None and not math.isfinite(signals["catboost"]):
            signals["catboost"] = None
    except Exception as error:  # Isolate a missing or failed native CatBoost runtime.
        print(f"CatBoost unavailable: {type(error).__name__}")
    return signals, drift, net, len(samples)


def exit_value(side, quote, rules):
    # Signed liquidation proceeds per unit. Entry costs are already sunk.
    return quote.sell(rules) if side > 0 else -quote.buy(rules)


def extended_decision(key, wallet, signal, drift, quote, rules, ts):
    """Learn a correction to the hourly hold forecast from completed comparisons."""
    pending = wallet.pop("pending_exit", None)
    learned = wallet.setdefault("exit_stats", {"count": 0, "bias": 0.0, "correct": 0})
    feedback = None
    if pending and ts - pending["ts"] == HOUR:
        actual = (exit_value(pending["side"], quote, rules) - pending["now"]) / abs(pending["now"])
        learned["count"] += 1
        learned["correct"] += int((actual > 0) == pending["held"])
        rate = 1 / min(24, learned["count"])
        learned["bias"] += rate * (actual - pending["forecast"] - learned["bias"])
        feedback = {"hold_advantage": actual, "held": pending["held"]}
    settings = replace(rules, allocation=min(rules.active_allocation, rules.allocation))
    entry = wallet["entry"]
    side = 1 if wallet["qty"] > 0 else -1
    reason, score = None, None
    if entry:
        age = (ts-entry["ts"]) // HOUR
        pnl = equity(wallet, quote, rules) - wallet["cash"] - entry["cost"]
        if key == "adaptive_exit" and pnl <= -0.02 * entry["cost"]:
            reason = "лимит 2% суммы позиции"
        elif LIMITS[key] is not None and age >= LIMITS[key]:
            reason = "предел удержания"
        elif signal is not None and signal * side < 0:
            reason = "смена направления"
        if drift is not None:
            raw = drift * side
            score = raw + learned["bias"] * learned["count"] / (learned["count"] + 20)
            if not reason and score < -0.001:
                reason = "модель ожидает ухудшения при удержании"
    threshold = 0 if key == "net" else rules.active_threshold
    direction = 0
    if not entry and signal and abs(signal) >= threshold:
        direction = 1 if signal > 0 else -1
    result = decide(wallet, 0 if reason else None, quote, settings, ts, probe_direction=direction)
    if entry and score is not None:
        now = exit_value(side, quote, rules)
        wallet["pending_exit"] = dict(ts=ts, side=side, now=now,
                                      forecast=raw, held=bool(wallet["qty"]))
    if not wallet["halted"]:
        result["reason"] = reason or ("удержание" if entry else "вход" if result["trade"] else "ожидание")
    result.update(signal=signal, hold_score=score, feedback=feedback, entry_threshold=threshold,
                  allocation=settings.allocation, max_hours=LIMITS[key])
    return result


def extended_tick(trial, bars, quote, rules, outcomes):
    ts = bars[-1].ts
    extra = trial.setdefault("extended", {"start": ts, "observed": 0,
        "accounts": {key: account(rules.initial_usd) for key in EXTRA}})
    if extra.get("last_ts", -1) >= ts:
        return {}
    signals, drift, net, samples = forecasts(bars, rules, outcomes, trial["models"]["experience"])
    results = {}
    extra["last"] = {}
    for key, wallet in extra["accounts"].items():
        decision = extended_decision(key, wallet, signals[key], drift, quote, rules, ts)
        if key == "net":
            decision["net_returns"] = net
        if key == "catboost":
            decision["samples"] = samples
            decision["available"] = signals[key] is not None
            if not decision["available"]:
                extra["cat_missed"] = extra.get("cat_missed", 0) + 1
        results[key] = decision
        extra["last"][key] = decision["equity"]
    extra["last_ts"] = ts
    extra["observed"] += int(drift is not None)
    return results
