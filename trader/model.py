import math
from datetime import datetime, timezone
from statistics import mean

from .market import HOUR


HORIZON = 4
MIN_EXAMPLES = 300


def features(bars, i):
    if i < 24 or bars[i].ts - bars[i - 24].ts != 24 * HOUR:
        return None
    price = bars[i].close
    moves = [math.log(price / bars[i - n].close) / math.sqrt(n) / 0.01 for n in (1, 3, 12, 24)]
    vol = mean(abs(math.log(bars[j].close / bars[j - 1].close)) for j in range(i - 11, i + 1))
    volume = mean(bar.volume for bar in bars[i - 24:i])
    relative_volume = math.log1p(bars[i].volume) - math.log1p(volume)
    return [1.0, *(max(-4.0, min(4.0, v)) for v in (*moves, vol / 0.01, relative_volume))]


def regime_features(x):
    """Interactions of short momentum with daily trend and recent volatility."""
    if x is None:
        return None
    daily, volatility = x[4], x[5]
    trend = 1 if daily > 0.5 else -1 if daily < -0.5 else 0
    turbulent = int(volatility >= 1.0)
    return x + [trend, turbulent, trend * x[1], turbulent * x[2], abs(trend) * x[2]]


def fit(bars, hours, losses=(), outcomes=None, *, equal=False, adaptive=False):
    outcomes = outcomes or {}
    used = lab_used = 0
    examples = []
    valid_times = set()
    loss_times = set(losses)
    for i in range(max(24, len(bars) - hours), len(bars) - HORIZON):
        end = bars[i + HORIZON]
        x = features(bars, i)
        if x is None or end.ts - bars[i].ts != HORIZON * HOUR:
            continue
        if adaptive:
            x = regime_features(x)
        valid_times.add(bars[i].ts)
        y = math.log(end.close / bars[i].close)
        weight = 2 if bars[i].ts in loss_times else 1
        outcome = outcomes.get(bars[i].ts)
        if outcome:
            used += 1
            # One label per market instant, even if several accounts copied a trade.
            # Forecast gross movement so decide() applies the cost threshold once.
            y = outcome["move"] if outcome["best"] != "wait" else 0.0
            weight += 1 + int(outcome["missed"])
            if outcome["lab"]:
                lab_used += 1
                # Bound emphasis on costly mistakes. Opposite probes and their
                # adaptive copy must never count as three independent labels.
                worst = min(t["return"] for t in outcome["lab"].values())
                weight += 0.5 + min(1.0, max(0.0, -worst) / 0.03)
        if equal:
            weight = 1
        examples.append((x, max(-0.15, min(y, 0.15)), weight))
    if len(examples) < MIN_EXAMPLES:
        return None
    n = len(examples[0][0])
    total = sum(w for _, _, w in examples)
    # Ridge regression with a fixed, bounded feature scale. The intercept is unpenalized.
    gram = [[0.0] * n for _ in range(n)]
    target = [0.0] * n
    for x, y, weight in examples:
        for j in range(n):
            target[j] += weight * x[j] * y / total
            for k in range(n):
                gram[j][k] += weight * x[j] * x[k] / total
    for j in range(1, n):
        gram[j][j] += 0.18
    coef = [0.0] * n
    for _ in range(30):
        for j in range(n):
            coef[j] = (target[j] - sum(gram[j][k] * coef[k] for k in range(n) if k != j)) / gram[j][j]
    return {
        "trained_through": bars[-1].ts,
        "examples": len(examples),
        "loss_examples": len(loss_times & valid_times),
        "outcomes": used, "lab_examples": lab_used,
        "adaptive": adaptive, "equal": equal,
        "coef": coef,
    }


def predict(model, x):
    if model is None or x is None:
        return None
    if model.get("adaptive"):
        x = regime_features(x)
    return sum(a * b for a, b in zip(model["coef"], x, strict=True))


def model_date(model):
    if model is None:
        return "ожидание"
    return datetime.fromtimestamp(model["trained_through"], timezone.utc).strftime("%d.%m %H:%M UTC")
