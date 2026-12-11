import math
from dataclasses import dataclass

from .market import HOUR
from .model import features, fit, predict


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
        if self.train_hours < 300 or type(self.auto_promote) is not bool:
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
    return wallet["cash"] + wallet["qty"] * quote.sell(rules)


def decide(wallet, forecast, quote, rules, ts):
    value = equity(wallet, quote, rules)
    wallet["peak"] = max(value, wallet["peak"])
    wallet["drawdown"] = max(wallet["drawdown"], 1 - value / wallet["peak"])
    was_halted = wallet["halted"]
    wallet["halted"] |= wallet["drawdown"] >= rules.max_drawdown
    cost = math.log(quote.buy(rules) / quote.sell(rules))
    result = {"signal": forecast, "cost": cost, "action": "skip", "trade": None,
              "reason": "лимит просадки" if wallet["halted"] else "порог сигнала",
              "new_halt": wallet["halted"] and not was_halted}
    if wallet["qty"] and (wallet["halted"] or (forecast is not None and forecast <= 0)):
        qty = wallet["qty"]
        gross = qty * quote.bid * (1 - rules.extra_slippage)
        fee = gross * rules.fee
        credit = gross - fee
        result.update(action="sell", trade={"qty": qty, "fill": gross / qty, "fee": fee,
                                            "entry_ts": wallet["entry"]["ts"],
                                            "pnl": credit - wallet["entry"]["cost"]})
        wallet.update(cash=wallet["cash"] + credit, qty=0.0, entry=None, closes=wallet["closes"] + 1)
    elif not wallet["qty"] and not wallet["halted"] and forecast is not None and forecast > cost:
        budget = wallet["cash"] * rules.allocation
        qty = budget / quote.buy(rules)
        if wallet["cash"] - budget + qty * quote.sell(rules) <= wallet["peak"] * (1 - rules.max_drawdown):
            result["reason"] = "издержки входа превысят лимит просадки"
        else:
            fill = quote.ask * (1 + rules.extra_slippage)
            result.update(action="buy", trade={"qty": qty, "fill": fill, "fee": qty * fill * rules.fee})
            wallet.update(cash=wallet["cash"] - budget, qty=qty, entry={"ts": ts, "cost": budget})
    elif forecast is None and not wallet["halted"]:
        result["reason"] = "нет сигнала на непрерывных данных"
    value = equity(wallet, quote, rules)
    wallet["drawdown"] = max(wallet["drawdown"], 1 - value / wallet["peak"])
    result.update(equity=value, drawdown=wallet["drawdown"], halted=wallet["halted"])
    return result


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


def tick(state, bars, quote, rules, losses):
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
    if model and state["trial"] is None and ts - state.get("last_trial_end", model["trained_through"]) >= 24 * HOUR:
        market_model = fit(bars, rules.train_hours)
        experienced = fit(bars, rules.train_hours, losses) if losses else None
        if market_model:
            models = {"control": model, "market": market_model}
            if experienced and experienced["loss_examples"]:
                models["experience"] = experienced
            state["trial"] = {"start": ts, "observed": 0, "models": models,
                              "accounts": {key: account(rules.initial_usd) for key in models}}
    trial = state["trial"]
    if trial is not None:
        trial["observed"] += x is not None
        trial["last"] = {}
        for key, wallet in trial["accounts"].items():
            decision = decide(wallet, predict(trial["models"][key], x), quote, rules, ts)
            decisions[key] = decision
            trial["last"][key] = decision["equity"]
        winner, note = trial_choice(trial, ts, rules)
        if note:
            state["last_trial_end"] = ts
            state["last_trial"] = {"start": trial["start"], "observed": trial["observed"],
                                   "last": trial["last"], "winner": winner, "note": note}
            if winner and rules.auto_promote and not state["active"]["halted"]:
                state["model"] = trial["models"][winner]
                note += f", со следующей свечи активна версия «{winner}»"
            state["trial"] = None
    return decisions, note
