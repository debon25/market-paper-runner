"""One daily summary of the three active paper accounts."""
import json
from datetime import datetime, timedelta, timezone

from .market import HOUR


MINSK = timezone(timedelta(hours=3))


def local_time(ts):
    return datetime.fromtimestamp(ts, MINSK).strftime("%d.%m %H:%M")


def queue_report(db, state, rules, quote, ts):
    end = ts + HOUR
    if datetime.fromtimestamp(end, MINSK).hour != rules.report_hour:
        return False
    if state.get("last_periodic_slot", -1) >= end:
        return False
    start = ts - 24 * HOUR
    rows = {t: json.loads(body) for t, body in db.execute(
        "SELECT ts, body FROM decisions WHERE arm='active' AND ts BETWEEN ? AND ?", (start, ts))}
    balance = rows[ts]["equity"]
    trades = {"buy": 0.0, "sell": 0.0}
    closed = 0
    for t, d in rows.items():
        trade = d["trade"]
        if t > start and trade:
            trades[d["action"]] += trade["qty"]
            closed += int("pnl" in trade)
    wallet = state["active"]
    stats = dict(asset=state["asset"], balance=balance, closed=closed,
                 pnl=balance - rows[start]["equity"] if start in rows else None,
                 missing=25-len(rows), position=wallet["qty"], halted=wallet["halted"], **trades)
    db.execute("INSERT INTO outbox VALUES (?, ?)", (end, json.dumps(stats)))
    state["last_periodic_slot"] = end
    return True


def money(value):
    return f"${value:,.2f}".replace(",", " ").replace(".", ",")


def digest(end, sections, partial=False):
    data = [json.loads(body) for body in sections]
    def volumes(side):
        parts = []
        for row in data:
            if row[side]:
                qty = f"{row[side]:.8f}".rstrip("0").rstrip(".").replace(".", ",")
                parts.append(f"{qty} {row['asset']}")
        return " · ".join(parts) or "нет"

    balance = sum(row["balance"] for row in data)
    pnl = "нет начального баланса"
    if all(row["pnl"] is not None for row in data):
        change = sum(row["pnl"] for row in data)
        pnl = ("+" if change >= 0 else "−") + money(abs(change))
    lines = ["📊 Сутки · виртуальные счета", "",
             "Куплено · " + volumes("buy"), "Продано · " + volumes("sell"),
             f"Закрыто сделок · {sum(row['closed'] for row in data)}", "",
             f"💰 Баланс · {money(balance)}", f"Итог с расходами · {pnl}"]
    positions = [row["asset"] + (" на рост" if row["position"] > 0 else " на падение")
                 for row in data if row["position"]]
    if positions:
        lines.append("Открыто · " + ", ".join(positions))
    for row in data:
        if row["halted"]:
            lines.append(f"⛔ {row['asset']} · достигнут лимит потерь")
    if partial or any(row["missing"] for row in data):
        lines.append("⚠️ Неполные данные · " + ", ".join(row["asset"] for row in data))
    lines.extend(["", f"🕒 {local_time(end)} · Минск"])
    return "\n".join(lines)
