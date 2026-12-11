"""Minsk calendar summaries from recorded hourly valuations."""
import json
import re
from datetime import datetime, timedelta, timezone

from .engine import ARMS
from .market import HOUR


MINSK = timezone(timedelta(hours=3))
NAMES = ("A Контроль", "B Рынок", "C С опытом", "D Равный вес",
         "E Раз в сутки", "F Лимит потерь", "G Режим рынка")


def local_time(ts):
    return datetime.fromtimestamp(ts, MINSK).strftime("%d.%m %H:%M")


def periods(end):
    hour = datetime.fromtimestamp(end, MINSK).hour
    return [h for h in (3, 6, 12, 24) if hour % h == 0]


def percent(value):
    return f"{value:+.2%}".replace(".", ",") if abs(value) >= 0.00005 else "0%"


def money(value):
    return f"${value:,.2f}".replace(",", " ").replace(".", ",")


def section(db, state, end, quote):
    windows = periods(end)
    ts = end - HOUR
    start = ts - windows[-1] * HOUR
    data = {}
    for stamp, arm, body in db.execute(
            "SELECT ts,arm,body FROM decisions WHERE ts BETWEEN ? AND ?", (start, ts)):
        data.setdefault(arm, {})[stamp] = json.loads(body)
    trial = state.get("trial") or state.get("last_trial")
    accounts = trial["accounts"] if trial else {}
    active = data["active"][ts]
    lines = [f"💰 {state['asset']}/USD · цена {money((quote.bid + quote.ask)/2)}",
             f"Основной счёт · {money(active['equity'])}"]
    def change(arm, h):
        earlier = ts - h * HOUR
        if arm in ARMS and (not trial or earlier < trial["start"]):
            return "—"
        history = data.get(arm, {})
        if earlier not in history or ts not in history or history[earlier]["equity"] <= 0:
            return "—"
        return percent(history[ts]["equity"] / history[earlier]["equity"] - 1)

    def closed(arm, since):
        return [v["trade"]["pnl"] for t, v in data.get(arm, {}).items()
                if t > since and "pnl" in (v.get("trade") or {})]

    for h in windows:
        pnl = closed("active", ts - h * HOUR)
        lines.append(f"{h} ч · {change('active', h)} · закрыто {len(pnl)}")
    if state["active"]["halted"]:
        lines.append("⛔ Основной счёт остановлен")
    elif state["active"]["qty"]:
        lines.append("🟢 Открыта на рост" if state["active"]["qty"] > 0 else "🔴 Открыта на падение")
    else:
        lines.append("⏳ Основной счёт без позиции")
    available = max(start, state.get("start", start))
    missing = (ts-available)//HOUR - sum(t > available for t in data["active"])
    if missing:
        lines.append(f"⚠️ Часов без наблюдений · {missing}")
    lines += ["", "📊 " + " / ".join(f"{h} ч" for h in windows) + " · закрыто"]
    for key, name in zip(ARMS, NAMES, strict=True):
        changes = " / ".join(change(key, h) for h in windows)
        wallet = accounts.get(key, {})
        qty = wallet.get("qty", 0)
        flag = " ⛔" if wallet.get("halted") else " 🟢" if qty > 0 else " 🔴" if qty < 0 else ""
        lines.append(f"{name} · {changes} · {len(closed(key, start))}{flag}")
    if trial:
        lines.append(f"Проверка моделей · {trial['observed']} из {state.get('rules', {}).get('trial_hours', 336)} ч")
        if accounts:
            delta = (trial["last"]["experience"] - trial["last"]["control"]) / state["rules"]["initial_usd"]
            if abs(delta) < .00005:
                lines.append("С начала проверки A и C идут вровень.")
            else:
                lines.append(f"С начала проверки C {'впереди' if delta>0 else 'позади'} A на {abs(delta)*100:.2f} п. п.")
    if state.get("last_trial_end", -1) > start and state.get("last_trial"):
        last = state["last_trial"]
        lines.append("Включена модель " + NAMES[ARMS.index(last["winner"])]
                     if last.get("promoted") else "Проверка завершена, основную модель сохранили.")
    lab = [v for k in data if k.startswith("lab_") for v in closed(k, start)]
    opened = sum(bool(w["qty"]) for w in state.get("lab", {}).get("wallets", {}).values())
    lines += ["", f"🧪 Учебные · открыто сейчас {opened}, закрыто {len(lab)}"]
    if lab:
        lines.append(f"В плюс {sum(v>0 for v in lab)} · в минус {sum(v<0 for v in lab)}")
    if "lab" in state:
        for arm, name in (("lab_trend","По тренду"),("lab_reverse","Против тренда"),("lab_learn","С опытом")):
            results = closed(arm, start)
            total = f" · {sum(results):+.2f} $" if results else ""
            lines.append(f"{name} · {change(arm, windows[-1])} · закрыто {len(results)}{total}")
    scored = [json.loads(row[0]) for row in db.execute(
        "SELECT body FROM outcomes WHERE end_ts>? AND end_ts<=?", (start, ts))]
    lines.append(f"🧠 Проверено решений · {len(scored)}")
    waited = sum(o["waited"] for o in scored)
    if waited:
        lines.append(f"При ожидании упущено входов · {sum(o['missed'] for o in scored)} из {waited}")
    paired = [o["errors"] for o in scored if "control" in o["errors"] and "experience" in o["errors"]]
    if paired:
        a, c = [sum(e[k] for e in paired)/len(paired) for k in ("control", "experience")]
        lines.append(f"Ошибка прогноза · A {a:.2%} / C {c:.2%}")
    return re.sub(r"(?<=\d)\.(?=\d)", ",", "\n".join(lines))


def digest(end, sections):
    hours = periods(end)
    title = "Сутки" if hours[-1] == 24 else f"{hours[-1]} ч"
    lines = [f"📋 {title} · виртуальная торговля",
             f"Сделки и обучение за {hours[-1]} ч. В процентах учтены расходы и открытые позиции.",
             "🟢 на рост · 🔴 на падение · — нет полной базы для сравнения"]
    return ("\n".join(lines) + "\n\n" + "\n\n".join(sections)
            + f"\n\n🕒 {local_time(end-hours[-1]*HOUR)} – {local_time(end)} · Минск")


def queue_report(db, state, rules, quote, ts):
    end = ts + HOUR
    if end % (rules.report_minutes * 60) or not periods(end):
        return False
    if state.get("last_periodic_slot", -1) >= end:
        return False
    message = section(db, state, end, quote)
    db.execute("INSERT INTO outbox VALUES (?, ?)", (end, message))
    state["last_periodic_slot"] = end
    return True
