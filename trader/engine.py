import math
from dataclasses import dataclass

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
    report_minutes: int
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
        for value in (self.train_hours, self.trial_hours, self.trial_min_closes, self.report_minutes):
            if type(value) is not int or value < 1:
                raise ValueError("Интервалы и количество сделок должны быть целыми положительными числами")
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


def tick(state, bars, quote, rules, losses, outcomes=None):
    ts = bars[-1].ts
    if "active" not in state:
        state.update(active=account(rules.initial_usd), start=ts,
                     hold_qty=rules.initial_usd / quote.buy(rules), trial=None, model=None)
    x = features(bars, len(bars) - 1)
    if state["model"] is None:
        state["model"] = fit(bars, rules.train_hours)
    model = state["model"]
    main = decide(state["active"], predict(model, x), quote, rules, ts)
    decisions = {"active": main}
    note = None
    # Freeze the incumbent. Evaluate two policies that retrain every hour
    # on exactly the data available before each new forecast.
    if state["trial"] and not state["trial"].get("rolling"):
        state["trial"] = None
    if model and outcomes:
        market_model = fit(bars, rules.train_hours)
        experienced = fit(bars, rules.train_hours, losses, outcomes)
        if market_model and experienced and experienced["outcomes"]:
            models = {"control": model, "market": market_model, "experience": experienced}
            if state["trial"] is None:
                state["trial"] = {"start": ts, "observed": 0, "rolling": True,
                                  "accounts": {key: account(rules.initial_usd) for key in models}}
            state["trial"]["models"] = models
    trial = state["trial"]
    if trial is not None:
        trial["observed"] += int(x is not None and trial["models"]["market"]["trained_through"] == ts)
        trial["last"] = {}
        for key, wallet in trial["accounts"].items():
            decision = decide(wallet, predict(trial["models"][key], x), quote, rules, ts)
            decisions[key] = decision
            trial["last"][key] = decision["equity"]
        winner, note = trial_choice(trial, ts, rules)
        if note:
            state["last_trial_end"] = ts
            state["last_trial"] = {"start": trial["start"], "observed": trial["observed"],
                                   "last": trial["last"], "winner": winner, "note": note,
                                   "promoted": bool(winner and rules.auto_promote and not state["active"]["halted"])}
            if winner and rules.auto_promote and not state["active"]["halted"]:
                state["model"] = trial["models"][winner]
                note += f", со следующей свечи активна версия «{winner}»"
            state["trial"] = None
    return decisions, note
