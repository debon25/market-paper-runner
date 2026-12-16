"""Score decisions only after the exit quote arrives. No simulated orders here."""
import json
import math

from .engine import Quote
from .market import HOUR
from .model import HORIZON


def settle(db, ts, quote, rules, experiments):
    start = ts - HORIZON * HOUR
    rows = {r["arm"]: r for r in db.execute(
        "SELECT * FROM decisions WHERE ts=? AND arm IN ('active', 'control', 'experience', 'market')",
        (start,))}
    if "active" not in rows:
        return
    row = rows["active"]
    entry = Quote(row["bid"], row["ask"], row["quote_time"])
    active = json.loads(row["body"])
    # Avoid mixing different trading costs and stale or late quotes.
    if any(active["rules"].get(k) != getattr(rules, k)
           for k in ("fee", "extra_slippage", "allow_short")):
        return
    elapsed = quote.received_at - entry.received_at
    if abs(elapsed - HORIZON * HOUR) > 15 * 60:
        return
    returns = {"wait": 0.0, "long": quote.sell(rules) / entry.buy(rules) - 1,
               "short": (entry.sell(rules) - quote.buy(rules)) /
                        (entry.bid * (1 - rules.extra_slippage) * (1 + rules.fee))}
    best = max(returns if rules.allow_short else ("wait", "long"), key=returns.get)
    waited = (active["action"] == "skip" and active["reason"] == "порог сигнала"
              and not active["halted"])
    move = math.log((quote.bid + quote.ask) / (entry.bid + entry.ask))
    errors = {}
    for key, record in rows.items():
        signal = json.loads(record["body"])["signal"]
        if signal is not None and record["quote_time"] == entry.received_at:
            errors[key] = abs(signal - move)
    lab = {}
    for key, decision in experiments.items():
        trade = decision["trade"]
        if trade and trade.get("entry_ts") == start and "pnl" in trade:
            lab[key] = {"side": trade["side"], "pnl": trade["pnl"], "return": trade["return"]}
    result = dict(returns=returns, best=best, move=move, waited=waited,
                  missed=waited and best != "wait", errors=errors, lab=lab,
                  exit_time=quote.received_at, bid=quote.bid, ask=quote.ask, seconds=elapsed)
    db.execute("INSERT INTO outcomes VALUES (?, ?, ?)", (start, ts, json.dumps(result)))


def learning_window(db, state, ts, rules):
    data = {r["ts"]: json.loads(r["body"]) for r in db.execute(
        "SELECT * FROM outcomes WHERE ts>=? AND end_ts<=? ORDER BY ts",
        (ts - (rules.train_hours-1)*HOUR, ts))}
    # Compare identical four-bar holding periods starting one hour earlier/later.
    timing = {"earlier": 0, "same": 0, "later": 0}
    for t, item in data.items():
        if not item["lab"] or t-HOUR not in data or t+HOUR not in data:
            continue
        for side in {trade["side"] for trade in item["lab"].values()}:
            choices = {"same": item["returns"][side], "earlier": data[t-HOUR]["returns"][side],
                       "later": data[t+HOUR]["returns"][side]}
            timing[max(choices, key=choices.get)] += 1
    state["learning"] = {
        "hours": len(data), "waited": sum(o["waited"] for o in data.values()),
        "missed": sum(o["missed"] for o in data.values()),
        "lab": sum(len(o["lab"]) for o in data.values()), "timing": timing,
    }
    return data


def comparison(data, start):
    pairs = [o["errors"] for t, o in data.items() if t >= start
             and "control" in o["errors"] and "experience" in o["errors"]]
    return {"count": len(pairs), **{
        key: sum(p[key] for p in pairs) / len(pairs) if pairs else None
        for key in ("control", "experience")}}
