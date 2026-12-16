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

from .engine import Quote, Rules, account, compare_models, decide, equity, tick
from .experiments import experiment_tick
from .extended import extended_tick
from .learning import comparison, learning_window, settle
from .market import HOUR, PAIRS, Bar, live_market, read_csv
from .model import features, fit, predict
from .reports import digest, local_time, queue_report


ROOT = Path(__file__).resolve().parents[1]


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


def save_state(db, state):
    db.execute("INSERT OR REPLACE INTO state VALUES (1, ?)", (json.dumps(state),))


def record_experiments(db, state, history, quote, rules):
    experiments, settings = experiment_tick(state, history, quote, rules)
    for key, decision in experiments.items():
        journal(db, history[-1].ts, "lab_" + key, quote, decision, None, settings)
    return experiments


def record_extended(db, trial, history, quote, rules, outcomes):
    decisions = extended_tick(trial, history, quote, rules, outcomes)
    for key, decision in decisions.items():
        journal(db, history[-1].ts, key, quote, decision, None, rules)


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
            if (ts == previous and state.get("report_version") not in (4, 5) and not state.get("trial")
                    and not db.execute("SELECT 1 FROM decisions WHERE ts=? AND arm='control'",
                                       (ts,)).fetchone()):
                outcomes = learning_window(db, state, ts, rules)
                decisions, note = compare_models(state, bars, quote, rules, recent_losses(db, ts, rules), outcomes)
                trial = state["trial"] or state.get("last_trial")
                for arm, decision in decisions.items():
                    journal(db, ts, arm, quote, decision, trial["models"][arm], rules)
            trial = state.get("trial")
            added = ts == previous and trial and "extended" not in trial
            if added:
                outcomes = learning_window(db, state, ts, rules)
                record_extended(db, trial, bars, quote, rules, outcomes)
            if launch or added or state.get("report_version") != 5:
                state["report_version"] = 5
                save_state(db, state)
            print("Эта свеча уже обработана.")
            return
        current_rules = asdict(rules)
        if row and any(state["rules"].get(key) != value
                       for key, value in current_rules.items() if key not in ("report_hour", "active_threshold", "active_allocation")):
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
            record_extended(db, trial, history, quote, rules, outcomes)
            state["learning"]["accuracy"] = comparison(outcomes, trial["start"])
            state["learning"]["used"] = models["experience"]["outcomes"]
        for arm, decision in decisions.items():
            used = (old_model or state["model"]) if arm == "active" else models.get(arm)
            journal(db, ts, arm, quote, decision, used, rules)
        main = decisions["active"]
        state["rules"] = current_rules
        queue_report(db, state, rules, quote, ts)
        print(f"Свеча {ts}: {main['action']}, портфель ${main['equity']:.2f}.")
        state.update(last_ts=ts, report_version=5)
        save_state(db, state)


def notify(db, others=()):
    token = os.environ.get("TG_TOKEN", "").strip()
    chat_id = os.environ.get("TG_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("Telegram ещё не настроен. Отчёты сохранены в журнале.")
        return
    if not all(char.isascii() and (char.isalnum() or char in ":_-") for char in token):
        raise ValueError("Недопустимый формат TG_TOKEN")
    journals = (db, *others)
    pending = {}
    for journal_db in journals:
        for row in journal_db.execute("SELECT ts, body FROM outbox ORDER BY ts LIMIT 3"):
            pending.setdefault(row["ts"], []).append((journal_db, row["body"]))
    for end in sorted(pending)[:3]:
        batch = pending[end]
        if len(batch) < len(journals) and time.time() < end + 15 * 60:
            break
        parts = [body for _, body in batch]
        message = digest(end, parts, partial=len(batch) < len(journals))
        request = Request(f"https://api.telegram.org/bot{token}/sendMessage",
                          data=urlencode({"chat_id": chat_id, "text": message}).encode())
        try:
            with urlopen(request, timeout=8) as response:
                if not json.load(response)["ok"]:
                    raise RuntimeError("Telegram отклонил сообщение")
        except HTTPError as error:
            raise RuntimeError(f"Telegram вернул HTTP {error.code}. Отчёт оставлен в очереди.") from None
        except (URLError, TimeoutError, ValueError, KeyError, RuntimeError):
            raise RuntimeError("Не удалось подтвердить доставку Telegram. Отчёт оставлен в очереди.") from None
        for journal_db in journals:
            with journal_db:
                journal_db.execute("DELETE FROM outbox WHERE ts=?", (end,))
                # After partial delivery, a delayed asset must not generate a second digest.
                if len(batch) < len(journals):
                    row = journal_db.execute("SELECT body FROM state WHERE id=1").fetchone()
                    if row:
                        state = json.loads(row["body"])
                        state["last_periodic_slot"] = max(end, state.get("last_periodic_slot", -1))
                        save_state(journal_db, state)
        print(f"Telegram подтвердил отчёт {end}.")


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
    delivery = commands.add_parser("notify", help="Отправить сохранённые отчёты")
    delivery.add_argument("--all", action="store_true", help="Объединить BTC, ETH и SOL")
    commands.add_parser("status", help="Последняя запись основного портфеля")
    importer = commands.add_parser("import-history", help="Загрузить часовой CSV Kraken в журнал")
    importer.add_argument("csv", type=Path)
    history = commands.add_parser("backtest", help="Проверить фиксированную и переобучаемую модели")
    history.add_argument("--csv", type=Path)
    history.add_argument("--from-date", type=date.fromisoformat, help="Начало проверки, YYYY-MM-DD (UTC)")
    history.add_argument("--until-date", type=date.fromisoformat, help="Конец проверки, дата не включается")
    args = parser.parse_args()
    if args.command == "notify" and args.all and args.asset != "BTC":
        parser.error("Общая сводка использует основной путь BTC")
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
            others = []
            try:
                if args.all:
                    for asset in PAIRS:
                        if asset != "BTC":
                            path = args.db.with_name(f"{args.db.stem}-{asset}{args.db.suffix}")
                            if not path.is_file():
                                raise RuntimeError(f"Нет журнала {asset}")
                            others.append(connect(path))
                notify(db, others)
            finally:
                for other in others:
                    other.close()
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
