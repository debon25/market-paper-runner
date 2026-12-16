import math
from dataclasses import dataclass, replace

from .market import HOUR
from .model import HORIZON, MIN_EXAMPLES, features, fit, predict


@dataclass(frozen=True)
class Rules:
    initial_usd: float
    allocation: float
    fee: float
    extra_slippage: float
    max_drawdown: float
    train_hours: int
    trial_hours: int
    trial_min_coverage: float
    trial_min_closes: int
    min_advantage: float
    report_hour: int
    active_threshold: float
    active_allocation: float
    auto_promote: bool
    allow_short: bool = False

    def __post_init__(self):
        finite = (self.initial_usd, self.allocation, self.fee, self.extra_slippage,
                  self.max_drawdown, self.trial_min_coverage, self.min_advantage)
        if not all(math.isfinite(x) for x in finite):
            raise ValueError("Лимиты должны быть конечными числами")
        if (self.initial_usd <= 0 or not 0 < self.allocation <= 1
                or not 0 <= self.fee < 0.1 or not 0 <= self.extra_slippage < 0.1
                or not 0 < self.max_drawdown <= 0.5
                or not 0 < self.trial_min_coverage <= 1 or self.min_advantage < 0):
            raise ValueError("Проверь денежные лимиты и пороги")
        for value in (self.train_hours, self.trial_hours, self.trial_min_closes):
            if type(value) is not int or value < 1:
                raise ValueError("Интервалы и количество сделок должны быть целыми положительными числами")
        if type(self.report_hour) is not int or not 0 <= self.report_hour < 24:
            raise ValueError("Неверный час отчёта")
        if not 0 < self.active_threshold < 1 or not 0 < self.active_allocation <= 1:
            raise ValueError("Проверь порог входа и долю основного счёта")
        if self.train_hours < MIN_EXAMPLES + HORIZON or not all(type(flag) is bool for flag in (self.auto_promote, self.allow_short)):
            raise ValueError("Проверь окно обучения и переключатель смены модели")


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float
    received_at: int

    def sell(self, rules):
        return self.bid * (1 - rules.extra_slippage) * (1 - rules.fee)

    def buy(self, rules):
        return self.ask * (1 + rules.extra_slippage) * (1 + rules.fee)


def account(initial):
    return {"cash": initial, "qty": 0.0, "entry": None, "peak": initial, "drawdown": 0.0,
            "halted": False, "closes": 0}


def equity(wallet, quote, rules):
    if wallet["qty"] < 0:
        return wallet["cash"] + wallet["entry"]["short_credit"] + wallet["qty"] * quote.buy(rules)
    return wallet["cash"] + wallet["qty"] * quote.sell(rules)


def decide(wallet, forecast, quote, rules, ts, *, probe_direction=None):
    value = equity(wallet, quote, rules)
    wallet["peak"] = max(value, wallet["peak"])
    wallet["drawdown"] = max(wallet["drawdown"], 1 - value / wallet["peak"])
    was_halted = wallet["halted"]
    wallet["halted"] |= wallet["drawdown"] >= rules.max_drawdown
    cost = math.log(quote.buy(rules) / quote.sell(rules))
    direction = 0
    if forecast is not None and abs(forecast) > cost:
        direction = 1 if forecast > 0 else -1
    if probe_direction is not None:
        direction = probe_direction
    result = {"signal": forecast, "cost": cost, "action": "skip", "trade": None,
              "reason": "лимит просадки" if wallet["halted"] else "порог сигнала",
              "new_halt": wallet["halted"] and not was_halted}
    qty = wallet["qty"]
    if qty:
        side = "long" if qty > 0 else "short"
        turns_against = forecast is not None and forecast * qty <= 0
        if wallet["halted"] or turns_against:
            action = "sell" if qty > 0 else "buy"
            fill = fill_price(quote, rules, action)
            fee = abs(qty) * fill * rules.fee
            result.update(action=action, trade={
                "qty": abs(qty), "fill": fill, "fee": fee, "side": side,
                "entry_ts": wallet["entry"]["ts"], "pnl": value - wallet["cash"] - wallet["entry"]["cost"],
            })
            wallet.update(cash=value, qty=0.0, entry=None, closes=wallet["closes"] + 1)
        else:
            result["reason"] = "позиция остаётся открытой"
    elif not wallet["halted"] and (direction == 1 or (rules.allow_short and direction == -1)):
        side = "long" if direction > 0 else "short"
        action = "buy" if side == "long" else "sell"
        fill = fill_price(quote, rules, action)
        budget = wallet["cash"] * rules.allocation
        qty = budget / (fill * (1 + rules.fee))
        fee = qty * fill * rules.fee
        entry = {"ts": ts, "cost": budget}
        if side == "short":
            # Keep collateral and sale proceeds locked until the BTC is bought back.
            entry["short_credit"] = budget + qty * fill - fee
            qty = -qty
        opened = {**wallet, "cash": wallet["cash"] - budget, "qty": qty, "entry": entry}
        if equity(opened, quote, rules) <= wallet["peak"] * (1 - rules.max_drawdown):
            result["reason"] = "издержки входа превысят лимит просадки"
        else:
            result.update(action=action, trade={"qty": abs(qty), "fill": fill, "fee": fee, "side": side})
            wallet.update(opened)
    elif direction < 0 and not rules.allow_short and not wallet["halted"]:
        result["reason"] = "сделки на падение отключены"
    elif forecast is None and not wallet["halted"]:
        result["reason"] = "нет сигнала на непрерывных данных"
    if result["trade"] and not wallet["halted"]:
        result["reason"] = "смена направления прогноза" if qty else "прогноз покрывает расходы"
    value = equity(wallet, quote, rules)
    wallet["drawdown"] = max(wallet["drawdown"], 1 - value / wallet["peak"])
    result.update(equity=value, drawdown=wallet["drawdown"], halted=wallet["halted"])
    return result


def fill_price(quote, rules, action):
    if action == "buy":
        return quote.ask * (1 + rules.extra_slippage)
    return quote.bid * (1 - rules.extra_slippage)


def trial_choice(trial, ts, rules):
    elapsed = (ts - trial["start"]) // HOUR + 1
    if elapsed < rules.trial_hours:
        return None, None
    if trial["observed"] / elapsed < rules.trial_min_coverage:
        return None, "недостаточно наблюдений"
    comparison = max(rules.initial_usd, trial["last"]["control"])
    required = comparison + rules.initial_usd * rules.min_advantage
    candidates = [
        key for key in ("market", "experience")
        if key in trial["accounts"] and trial["last"][key] >= required
        and not trial["accounts"][key]["halted"]
        and trial["accounts"][key]["drawdown"] < rules.max_drawdown
        and trial["accounts"][key]["closes"] >= rules.trial_min_closes
    ]
    if not candidates:
        return None, "кандидаты не прошли условия"
    return max(candidates, key=trial["last"].get), "кандидат прошёл условия"


def active_decision(wallet, signal, quote, rules, ts):
    """Shared execution policy for the main and comparison paper accounts."""
    settings = replace(rules, allocation=min(rules.active_allocation, rules.allocation))
    entry = wallet["entry"]
    expired = entry is not None and ts - entry["ts"] >= HORIZON * HOUR
    direction = 0
    if signal is not None and abs(signal) >= rules.active_threshold:
        direction = 1 if signal > 0 else -1
    result = decide(wallet, 0 if expired else signal, quote, settings, ts,
                    probe_direction=direction)
    result.update(signal=signal, entry_threshold=rules.active_threshold,
                  allocation=settings.allocation)
    if result["trade"] and not result["halted"]:
        if expired:
            result["reason"] = "истекли четыре часовые свечи"
        elif not entry:
            result["reason"] = "учебный вход по прогнозу"
    return result


def tick(state, bars, quote, rules, losses, outcomes=None):
    ts = bars[-1].ts
    if "active" not in state:
        state.update(active=account(rules.initial_usd), start=ts,
                     hold_qty=rules.initial_usd / quote.buy(rules), trial=None, model=None)
    x = features(bars, len(bars) - 1)
    if state["model"] is None:
        state["model"] = fit(bars, rules.train_hours)
    model = state["model"]
    main = active_decision(state["active"], predict(model, x), quote, rules, ts)
    decisions, note = compare_models(state, bars, quote, rules, losses, outcomes)
    return {"active": main, **decisions}, note


ARMS = ("control", "market", "experience", "balanced", "daily", "risk", "adaptive")


def risk_decision(wallet, signal, quote, rules, ts):
    entry = wallet["entry"]
    reason = None
    if entry:
        pnl = equity(wallet, quote, rules) - wallet["cash"] - entry["cost"]
        if pnl <= -0.02 * entry["cost"]:
            reason = "потеря от 2% суммы сделки"
        elif ts - entry["ts"] >= HORIZON * HOUR:
            reason = "истекли четыре часовые свечи"
    elif ts < wallet.get("resume_at", 0):
        reason = "пауза после убытка"
    result = active_decision(wallet, 0 if reason else signal, quote, rules, ts)
    result["signal"] = signal
    if reason and not wallet["halted"]:
        result["reason"] = reason
    if result["trade"] and result["trade"].get("pnl", 0) < 0:
        wallet["resume_at"] = ts + HORIZON * HOUR
    return result


def compare_models(state, bars, quote, rules, losses, outcomes):
    ts = bars[-1].ts
    x = features(bars, len(bars) - 1)
    trial = state.get("trial")
    policy_id = ["active-v1", rules.active_threshold, min(rules.allocation, rules.active_allocation), HORIZON]
    if trial and (set(trial["accounts"]) != set(ARMS) or trial.get("policy") != policy_id):
        state["previous_trial"] = trial
        trial = state["trial"] = None
    market = fit(bars, rules.train_hours)
    if market and state.get("model"):
        experienced = fit(bars, rules.train_hours, losses, outcomes)
        daily = trial["models"]["daily"] if trial else None
        if not daily or ts - daily["trained_through"] >= 24 * HOUR:
            daily = experienced
        if trial is None:
            trial = state["trial"] = {
                "start": ts, "observed": 0, "started_at": quote.received_at, "policy": policy_id,
                "accounts": {key: account(rules.initial_usd) for key in ARMS},
            }
        trial["models"] = {
            "control": state["model"], "market": market, "experience": experienced,
            "balanced": fit(bars, rules.train_hours, outcomes=outcomes, equal=True),
            "daily": daily, "risk": experienced,
            "adaptive": fit(bars, rules.train_hours, losses, outcomes, adaptive=True),
        }
    decisions = {}
    note = None
    if trial is not None:
        trial["observed"] += int(x is not None and market is not None)
        trial["last"] = {}
        for key, wallet in trial["accounts"].items():
            policy = risk_decision if key == "risk" else active_decision
            decision = policy(wallet, predict(trial["models"][key], x), quote, rules, ts)
            decisions[key] = decision
            trial["last"][key] = decision["equity"]
        winner, note = trial_choice(trial, ts, rules)
        if note:
            state["last_trial_end"] = ts
            state["last_trial"] = {**trial, "winner": winner, "note": note,
                                   "promoted": bool(winner and rules.auto_promote and not state["active"]["halted"])}
            if state["last_trial"]["promoted"]:
                state["model"] = trial["models"][winner]
            state["trial"] = None
    return decisions, note
