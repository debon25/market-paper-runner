import argparse
import json
import os
import re
import sqlite3
import time
from dataclasses import asdict, replace
from datetime import date, datetime, time as utc_time, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .engine import ARMS, Quote, Rules, account, compare_models, decide, equity, tick
from .experiments import NAMES, experiment_tick
from .learning import comparison, learning_window, settle
from .market import HOUR, PAIRS, Bar, live_market, read_csv
from .model import features, fit, predict


ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "control": "A · Контроль", "market": "B · По рынку", "experience": "C · С опытом",
    "balanced": "D · Равные веса", "daily": "E · Раз в сутки",
    "risk": "F · Ограничение потерь", "adaptive": "G · Режим рынка",
}


def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS bars (
            ts INTEGER PRIMARY KEY, open REAL, close REAL, volume REAL
        );
        CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT);
        CREATE TABLE IF NOT EXISTS decisions (
            ts INTEGER NOT NULL, arm TEXT NOT NULL, quote_time INTEGER NOT NULL,
            bid REAL NOT NULL, ask REAL NOT NULL, body TEXT NOT NULL,
            PRIMARY KEY(ts, arm)
        );
        CREATE TABLE IF NOT EXISTS outcomes (
            ts INTEGER PRIMARY KEY, end_ts INTEGER NOT NULL, body TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS outbox (ts INTEGER PRIMARY KEY, body TEXT NOT NULL);
    """)
    return db


def save_bars(db, bars):
    db.executemany("INSERT OR REPLACE INTO bars VALUES (?, ?, ?, ?)",
                   ((b.ts, b.open, b.close, b.volume) for b in bars))


def journal(db, ts, arm, quote, decision, model, rules):
    body = {**decision, "model": model, "rules": asdict(rules)}
    db.execute("INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?)",
               (ts, arm, quote.received_at, quote.bid, quote.ask, json.dumps(body)))


def money(value):
    return f"${value:,.2f}".replace(",", " ").replace(".", ",")


def position(wallet):
    if wallet["halted"]:
        return "⛔ остановлен"
    if not wallet["qty"]:
        return "⏳ ждёт"
    return "🟢 на рост" if wallet["qty"] > 0 else "🔴 на падение"


def training_report(state, rules, quote):
    stats = state.get("learning", {})
    lines = ["", "🧠 Обучение основной модели"]
    if stats.get("hours"):
        lines.append(f"Проверено решений · {stats['hours']} × 3 варианта")
        if stats["waited"]:
            lines.append(f"При ожидании можно было заработать в {stats['missed']} из {stats['waited']} случаев.")
        lines.append(f"Разобрано учебных сделок · {stats['lab']}")
        timing = stats["timing"]
        if sum(timing.values()):
            lines.append(f"Лучший вход · раньше {timing['earlier']} / вовремя {timing['same']} / позже {timing['later']}")
        acc = stats.get("accuracy", {})
        if acc.get("count"):
            lines.append(f"Средняя ошибка прогноза за {acc['count']} сравнений")
            lines.append(f"A {acc['control']:.2%} · C {acc['experience']:.2%}")
    else:
        lines.append("Жду первые результаты за четыре часа.")
    last = state.get("last_trial")
    trial = state.get("trial") or last
    if not trial or "accounts" not in trial:
        return lines + ["Для сравнения пока не хватает данных."]
    lines += ["", f"📊 7 моделей · {trial['observed']} из {rules.trial_hours} ч",
              f"Старт у каждой · {money(rules.initial_usd)}",
              "Доходность с расходами · закрыто сделок"]
    returns = {}
    for key in ARMS:
        wallet = trial["accounts"][key]
        value = equity(wallet, quote, rules) if state.get("trial") else trial["last"][key]
        returns[key] = value / rules.initial_usd - 1
        status = " ⛔" if wallet["halted"] else " 🟢" if wallet["qty"] > 0 else " 🔴" if wallet["qty"] < 0 else ""
        lines.append(f"{LABELS[key]} · {returns[key]:+.2%} · {wallet['closes']}{status}")
    if any(w["qty"] for w in trial["accounts"].values()):
        lines.append("🟢 открыта на рост · 🔴 на падение")
    diff = returns["experience"] - returns["control"]
    if abs(diff) < 0.00005:
        lines.append("У A и C пока одинаковый результат.")
    else:
        lines.append(f"C {'впереди' if diff > 0 else 'позади'} A на {abs(diff)*100:.2f} п. п.")
    if last:
        if state.get("trial") and "experience" in last["last"]:
            gap = (last["last"]["experience"] - last["last"]["control"]) / rules.initial_usd
            lines.append(f"В прошлом сравнении C относительно A · {gap*100:+.2f} п. п.")
        if last.get("promoted"):
            lines.append(f"✅ Включена версия «{LABELS[last['winner']]}».")
        else:
            lines.append("После прошлой проверки основную модель сохранили.")
    else:
        lines.append("Итоги подведём после проверки.")
    return lines


def report(state, main, quote, rules, missed, note):
    asset = state.get("asset", "BTC")
    title = {"BTC": "Биткоин", "ETH": "Эфир", "SOL": "Солана"}[asset]
    active = state["active"]
    value = equity(active, quote, rules)
    net = value / rules.initial_usd - 1
    passive = state["hold_qty"] * quote.sell(rules) / rules.initial_usd - 1
    lines = [
        f"{title} · {asset}/USD · симуляция",
        f"Цена сейчас ≈ {money((quote.bid + quote.ask) / 2)}",
        "",
        f"💼 Основной счёт · {money(value)} ({net:+.2%})",
        "⛔ Входы остановлены" if active["halted"] else (
            f"Сделка {position(active)}" if active["qty"] else "⏳ Бот ждёт подходящего момента"
        ),
    ]
    trade = main.get("trade")
    if trade:
        side = "на рост" if trade["side"] == "long" else "на падение"
        event = "Закрыта" if "pnl" in trade else "Открыта"
        lines.extend([f"{event} сделка {side} по {money(trade['fill'])}",
                      f"{trade['qty']:.6f} {asset} · комиссия ${trade['fee']:.2f}"])
        if "pnl" in trade:
            lines.append(f"Итог сделки с расходами {trade['pnl']:+.2f} $")
    if active["halted"]:
        lines.append("Достигнут лимит потерь. Новых входов не будет.")
    elif active["qty"]:
        entry = active["entry"]
        pnl = value - active["cash"] - entry["cost"]
        lines.append(f"Если закрыть сейчас, итог {pnl:+.2f} $")
    elif not trade:
        reason = main.get("reason")
        if reason == "порог сигнала":
            lines.append("Прогноз слишком слабый, чтобы покрыть расходы.")
        elif reason == "нет сигнала на непрерывных данных":
            lines.append("Для прогноза пока не хватает данных.")
        elif reason:
            lines.append(reason.capitalize() + ".")
    lines.extend([f"Закрыто сделок · {active['closes']}",
                  f"Самое большое падение счёта от пика · {active['drawdown']:.2%}",
                  f"Если бы просто держали {asset} · {passive:+.2%}"])
    if missed:
        lines.extend(["", f"⚠️ Пропущено часов · {missed}. Сделок задним числом нет."])
    lab = state.get("lab")
    if lab:
        lines.extend(["", "🧪 Эксперименты · отдельные счета"])
        for key, wallet in lab["wallets"].items():
            result = equity(wallet, quote, rules) / rules.initial_usd - 1
            lines.append(f"{NAMES[key]} · {position(wallet)} · {result:+.2%}")
        count = min(map(len, lab["scores"].values()))
        if lab["wallets"]["learn"]["halted"]:
            lines.append("Обучаемый счёт достиг лимита потерь.")
        elif count < 3 and not any(lab["wallets"][key]["halted"] for key in lab["scores"]):
            lines.append(f"До первого выбора осталось сравнений · {3 - count}")
        elif "choice" in lab:
            selected = NAMES.get(lab["choice"], "пропустить вход")
            lines.append(f"Последний выбор · {selected.lower()}")
        lines.append("Проценты учитывают расходы и открытые сделки.")
    lines.extend(training_report(state, rules, quote))
    if note and not state.get("last_trial"):
        lines.append(note.capitalize() + ".")
    lines = [re.sub(r"(?<=\d)\.(?=\d)", ",", line) for line in lines]
    lines.append("")
    if state["model"]:
        trained = state["model"]["trained_through"] + HOUR
        lines.append(f"Данные модели до {local_time(trained)}")
    lines.append(f"🕒 Сводка за {local_time(quote.received_at)} · Минск")
    return "\n".join(lines)


def local_time(ts):
    return datetime.fromtimestamp(ts, timezone(timedelta(hours=3))).strftime("%d.%m %H:%M")


def queue_report(db, state, rules, quote, main, missed=0, note=None):
    interval = rules.report_minutes * 60
    slot = quote.received_at // interval * interval
    previous_slot = state.get("last_periodic_slot")
    due = previous_slot is None or slot > previous_slot
    if not (state.get("report_version") != 4 or due or missed or note or main["trade"] or main.get("new_halt")):
        return False
    state["report_version"] = 4
    message = report(state, main, quote, rules, missed, note)
    db.execute("INSERT INTO outbox VALUES (?, ?)", (quote.received_at, message))
    if due:
        state["last_periodic_slot"] = slot
    print(message)
    return True


def save_state(db, state):
    db.execute("INSERT OR REPLACE INTO state VALUES (1, ?)", (json.dumps(state),))


def record_experiments(db, state, history, quote, rules):
    experiments, settings = experiment_tick(state, history, quote, rules)
    for key, decision in experiments.items():
        journal(db, history[-1].ts, "lab_" + key, quote, decision, None, settings)
    return experiments


def recent_losses(db, ts, rules):
    losses = []
    for row in db.execute("SELECT body FROM decisions WHERE arm='active' AND ts >= ?",
                          (ts - rules.train_hours * HOUR,)):
        decision = json.loads(row["body"])
        trade = decision["trade"]
        if trade and trade.get("pnl", 0) < 0:
            losses.append(trade["entry_ts"])
    return losses


def run_tick(db, rules, bars, quote, asset="BTC"):
    ts = bars[-1].ts
    db.execute("BEGIN IMMEDIATE")
    with db:
        row = db.execute("SELECT body FROM state WHERE id=1").fetchone()
        state = json.loads(row["body"]) if row else {}
        if row and state.get("asset", "BTC") != asset:
            raise ValueError("Этот журнал принадлежит другой паре")
        state["asset"] = asset
        previous = state.get("last_ts")
        if row and state["rules"]["initial_usd"] != rules.initial_usd:
            raise ValueError("Для другого стартового капитала нужен отдельный файл состояния")
        if previous is not None and ts <= previous:
            launch = ts == previous and "lab" not in state
            if launch:
                record_experiments(db, state, bars, quote, rules)
            note = "запущены виртуальные эксперименты" if launch else None
            # Upgrade an existing journal without replaying the main or lab orders.
            if (ts == previous and state.get("report_version") != 4 and not state.get("trial")
                    and not db.execute("SELECT 1 FROM decisions WHERE ts=? AND arm='control'",
                                       (ts,)).fetchone()):
                outcomes = learning_window(db, state, ts, rules)
                decisions, note = compare_models(state, bars, quote, rules, recent_losses(db, ts, rules), outcomes)
                trial = state["trial"] or state.get("last_trial")
                for arm, decision in decisions.items():
                    journal(db, ts, arm, quote, decision, trial["models"][arm], rules)
            last = db.execute("SELECT body FROM decisions WHERE ts=? AND arm='active'", (previous,)).fetchone()
            previous_decision = json.loads(last["body"]) if last else {}
            reason = previous_decision.get("reason") if not previous_decision.get("trade") else None
            if queue_report(db, state, rules, quote, {"trade": None, "reason": reason}, note=note):
                save_state(db, state)
            print("Эта свеча уже обработана.")
            return
        current_rules = asdict(rules)
        if row and any(state["rules"].get(key) != value
                       for key, value in current_rules.items() if key != "report_minutes"):
            state["trial"] = None
            state["last_trial_end"] = ts - HOUR * 24
        save_bars(db, bars)
        history = [Bar(*row) for row in db.execute("SELECT * FROM bars WHERE ts BETWEEN ? AND ? ORDER BY ts",
                                                  (ts - (rules.train_hours + 30) * HOUR, ts))]
        losses = recent_losses(db, ts, rules)
        old_model = state.get("model")
        experiments = record_experiments(db, state, history, quote, rules)
        settle(db, ts, quote, rules, experiments)
        outcomes = learning_window(db, state, ts, rules)
        decisions, note = tick(state, history, quote, rules, losses, outcomes)
        trial = state["trial"] or (state.get("last_trial") if note else None) or {}
        models = trial.get("models", {})
        if trial:
            state["learning"]["accuracy"] = comparison(outcomes, trial["start"])
            state["learning"]["used"] = models["experience"]["outcomes"]
        for arm, decision in decisions.items():
            used = (old_model or state["model"]) if arm == "active" else models.get(arm)
            journal(db, ts, arm, quote, decision, used, rules)
        main = decisions["active"]
        skipped = max(0, (ts - previous) // HOUR - 1) if previous is not None else 0
        if not queue_report(db, state, rules, quote, main, skipped, note):
            print(f"Свеча {ts}: {main['action']}, портфель ${main['equity']:.2f}.")
        state.update(last_ts=ts, rules=current_rules)
        save_state(db, state)


def notify(db):
    token = os.environ.get("TG_TOKEN", "").strip()
    chat_id = os.environ.get("TG_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("Telegram ещё не настроен. Отчёты сохранены в журнале.")
        return
    if not all(char.isascii() and (char.isalnum() or char in ":_-") for char in token):
        raise ValueError("Недопустимый формат TG_TOKEN")
    # Limit how much old reporting can be sent in a run after an outage.
    pending = db.execute("SELECT ts, body FROM outbox ORDER BY ts LIMIT 3").fetchall()
    for row in pending:
        request = Request(f"https://api.telegram.org/bot{token}/sendMessage",
                          data=urlencode({"chat_id": chat_id, "text": row["body"]}).encode())
        try:
            with urlopen(request, timeout=8) as response:
                if not json.load(response)["ok"]:
                    raise RuntimeError("Telegram отклонил сообщение")
        except HTTPError as error:
            raise RuntimeError(f"Telegram вернул HTTP {error.code}. Отчёт оставлен в очереди.") from None
        except (URLError, TimeoutError, ValueError, KeyError, RuntimeError):
            raise RuntimeError("Не удалось подтвердить доставку Telegram. Отчёт оставлен в очереди.") from None
        with db:
            db.execute("DELETE FROM outbox WHERE ts=?", (row["ts"],))
        print(f"Telegram подтвердил отчёт {row['ts']}.")


def backtest(bars, rules, start=None, end=None, asset="BTC"):
    bars = sorted({bar.ts: bar for bar in bars}.values(), key=lambda bar: bar.ts)
    if len(bars) < 450:
        raise ValueError("Для проверки нужно минимум 450 часовых свечей")
    split = sum(bar.ts < start for bar in bars) if start is not None else len(bars) * 7 // 10
    stop = sum(bar.ts < end for bar in bars) if end is not None else len(bars)
    if split >= stop:
        raise ValueError("Нет свечей в выбранном периоде")
    frozen = fit(bars[:split], rules.train_hours)
    if frozen is None:
        raise ValueError("Тренировочный период содержит слишком мало непрерывной истории")
    active = frozen
    arms = {(rolling, short): account(rules.initial_usd)
            for rolling in (False, True) for short in (False, True)}
    settings = {short: replace(rules, allow_short=short) for short in (False, True)}
    closes = {key: {"long": 0, "short": 0} for key in arms}
    first = None
    count = 0
    for i in range(split, stop):
        future, known = bars[i], bars[i - 1]
        if future.ts - known.ts != HOUR:
            continue
        if (i - split) % 24 == 0:
            active = fit(bars[:i], rules.train_hours) or active
        x = features(bars, i - 1)
        quote = Quote(future.open, future.open, future.ts)
        if first is None:
            first = quote
        signals = {False: predict(frozen, x), True: predict(active, x)}
        for (rolling, short), wallet in arms.items():
            action = decide(wallet, signals[rolling], quote, settings[short], known.ts)
            trade = action["trade"]
            if trade and "pnl" in trade:
                closes[rolling, short][trade["side"]] += 1
        count += 1
    if not count:
        raise ValueError("Недостаточно непрерывных свечей для проверки")
    latest = bars[stop - 1]
    quote = Quote(latest.close, latest.close, latest.ts + HOUR)
    print(f"Историческая симуляция по ценам спота, {count} часов. "
          f"Комиссия {rules.fee:.2%} и проскальзывание {rules.extra_slippage:.2%} за сторону.")
    for (rolling, short), wallet in arms.items():
        label = "Переобучение раз в сутки" if rolling else "Фиксированная модель"
        mode = "лонг и шорт" if short else "только лонг"
        value = equity(wallet, quote, rules)
        result = value / rules.initial_usd - 1
        drawdown = max(wallet["drawdown"], 1 - value / wallet["peak"])
        sides = closes[rolling, short]
        print(f"{label}, {mode}: {result:+.2%}, закрыто лонгов {sides['long']}, "
              f"шортов {sides['short']}, просадка {drawdown:.2%}.")
    passive = quote.sell(rules) / first.buy(rules) - 1
    print(f"Купить {asset} и держать: {passive:+.2%}. Остаться в USD: 0.00%.")


def main():
    parser = argparse.ArgumentParser(description="Симуляция автономной торговли к USD")
    parser.add_argument("--asset", choices=PAIRS, default="BTC")
    parser.add_argument("--db", type=Path, default=ROOT / "runtime" / "paper.sqlite3")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tick", help="Принять решение по живому рынку")
    commands.add_parser("notify", help="Отправить сохранённые отчёты")
    commands.add_parser("status", help="Последняя запись основного портфеля")
    importer = commands.add_parser("import-history", help="Загрузить часовой CSV Kraken в журнал")
    importer.add_argument("csv", type=Path)
    history = commands.add_parser("backtest", help="Проверить фиксированную и переобучаемую модели")
    history.add_argument("--csv", type=Path)
    history.add_argument("--from-date", type=date.fromisoformat, help="Начало проверки, YYYY-MM-DD (UTC)")
    history.add_argument("--until-date", type=date.fromisoformat, help="Конец проверки, дата не включается")
    args = parser.parse_args()
    if args.asset != "BTC":
        args.db = args.db.with_name(f"{args.db.stem}-{args.asset}{args.db.suffix}")
    rules = Rules(**json.loads(args.config.read_text(encoding="utf-8")))
    if args.command == "backtest":
        dates = [int(datetime.combine(day, utc_time.min, tzinfo=timezone.utc).timestamp()) if day else None
                 for day in (args.from_date, args.until_date)]
        backtest(read_csv(args.csv) if args.csv else live_market(args.asset)[0], rules, *dates, asset=args.asset)
        return
    db = connect(args.db)
    try:
        if args.command == "tick":
            bars, bid, ask, now = live_market(args.asset)
            run_tick(db, rules, bars, Quote(bid, ask, now), args.asset)
        elif args.command == "notify":
            notify(db)
        elif args.command == "import-history":
            now = int(time.time())
            bars = [bar for bar in read_csv(args.csv) if bar.ts + HOUR <= now]
            with db:
                save_bars(db, bars)
            print(f"Свечей прочитано: {len(bars)}.")
        else:
            row = db.execute("SELECT * FROM decisions WHERE arm='active' ORDER BY ts DESC LIMIT 1").fetchone()
            print(json.dumps({**dict(row), "body": json.loads(row["body"])} if row else {},
                             ensure_ascii=False, indent=2))
    finally:
        db.close()


if __name__ == "__main__":
    main()
