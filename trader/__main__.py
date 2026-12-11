import argparse
import json
import os
import sqlite3
import time
from dataclasses import asdict, replace
from datetime import date, datetime, time as utc_time, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .engine import Quote, Rules, account, decide, equity, tick
from .experiments import NAMES, experiment_tick
from .market import HOUR, PAIRS, Bar, live_market, read_csv
from .model import features, fit, model_date, predict


ROOT = Path(__file__).resolve().parents[1]
LABELS = {"active": "основная", "control": "текущая", "market": "свежий рынок",
          "experience": "рынок + свои сделки"}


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


def report(state, main, quote, rules, missed, note):
    asset = state.get("asset", "BTC")
    active = state["active"]
    value = equity(active, quote, rules)
    net = 100 * (value / rules.initial_usd - 1)
    passive = 100 * (state["hold_qty"] * quote.sell(rules) / rules.initial_usd - 1)
    stamp = datetime.fromtimestamp(quote.received_at, timezone.utc).strftime("%d.%m %H:%M UTC")
    lines = [
        f"{asset}/USD · виртуальный счёт · {stamp}",
        f"Портфель: ${value:,.2f} ({net:+.2f}%). Держать {asset}: {passive:+.2f}%.",
        f"Макс. просадка: {100 * active['drawdown']:.2f}%. Закрыто сделок: {active['closes']}.",
        f"Активная модель, данные до {model_date(state['model'])}.",
    ]
    qty = active["qty"]
    if qty:
        lines.append(f"Открыта позиция: {'лонг' if qty > 0 else 'шорт'}, {abs(qty):.6f} {asset}.")
    if main["trade"]:
        trade = main["trade"]
        event = "Закрытие" if "pnl" in trade else "Открытие"
        side = "лонга" if trade["side"] == "long" else "шорта"
        lines.append(f"{event} {side}: {trade['qty']:.6f} {asset} по ${trade['fill']:,.2f}, комиссия ${trade['fee']:.2f}.")
        if "pnl" in trade:
            lines.append(f"Итог этой сделки после комиссий: ${trade['pnl']:+.2f}.")
    elif main.get("action") == "skip":
        lines.append(f"Решение на последней свече: пропустить ({main['reason']}).")
    else:
        lines.append("Новой свечи пока нет. Портфель оценён по текущей цене.")
    if active["halted"]:
        lines.append("Новые входы остановлены лимитом просадки.")
    if missed:
        lines.append(f"Пропущено запусков по свечам: {missed}. Прошлые заявки не имитировались.")
    trial = state["trial"] or (state.get("last_trial") if note else None)
    if trial:
        outcomes = ", ".join(f"{LABELS[key]} {100 * (value / rules.initial_usd - 1):+.2f}%"
                             for key, value in trial["last"].items())
        lines.append(f"Сравнение моделей, наблюдений {trial['observed']}/{rules.trial_hours}: {outcomes}.")
    if note:
        lines.append(note.capitalize() + ".")
    if "lab" in state:
        lines.append("Отдельные эксперименты")
        for key, wallet in state["lab"]["wallets"].items():
            net = equity(wallet, quote, rules) / rules.initial_usd - 1
            position = "ждёт"
            if wallet["qty"]:
                position = "лонг" if wallet["qty"] > 0 else "шорт"
            if wallet["halted"]:
                position = "остановлен"
            lines.append(f"{NAMES[key]} · {position} · {net:+.2%} · закрыто {wallet['closes']}")
        lab = state["lab"]
        if "choice" in lab:
            selected = NAMES.get(lab["choice"], "пропуск")
            count = min(map(len, lab["scores"].values()))
            lines.append(f"Последний выбор: {selected}. Сравнение по {count} сделкам каждого правила из 12.")
    return "\n".join(lines)


def queue_report(db, state, rules, quote, main, missed=0, note=None):
    interval = rules.report_minutes * 60
    slot = quote.received_at // interval * interval
    previous_slot = state.get("last_periodic_slot")
    due = previous_slot is None or slot > previous_slot
    if not (due or missed or note or main["trade"] or main.get("new_halt")):
        return False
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
            if queue_report(db, state, rules, quote, {"trade": None}, note=note):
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
        losses = []
        for row in db.execute("SELECT body FROM decisions WHERE arm='active' AND ts >= ?",
                              (ts - rules.train_hours * HOUR,)):
            decision = json.loads(row["body"])
            trade = decision["trade"]
            if trade and trade.get("pnl", 0) < 0:
                losses.append(trade["entry_ts"])
        existing_trial = state.get("trial")
        old_model = state.get("model")
        decisions, note = tick(state, history, quote, rules, losses)
        record_experiments(db, state, history, quote, rules)
        models = (existing_trial or state["trial"] or {}).get("models", {})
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
